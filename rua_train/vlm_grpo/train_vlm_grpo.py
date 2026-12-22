"""Stage 3 Interactive GRPO / RURL Post-Training for Qwen3-VL-2B LoRA on RTX 4090.

Starts from the LoRA SFT checkpoint, samples G candidate JSON decisions per multimodal
scenario (2 RGB images + telemetry), evaluates exact MuJoCo physical task rewards, computes
group-relative advantages A_i = (R_i - mean(R)) / (std(R) + eps), and updates LoRA weights
with clipped token-level policy gradient + KL penalty to the frozen SFT reference.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from rua_bench.baselines import paired_bootstrap_diff, summarize_rows
from .prompts import parse_vlm_json
from .train_vlm_sft import evaluate_vlm, load_img, load_jsonl, make_messages


def compute_sequence_logp(
    model, prompt_len: int, full_inputs: Dict[str, torch.Tensor]
) -> torch.Tensor:
    """Return sum of log-probabilities over completion tokens [prompt_len:]."""
    out = model(**full_inputs)
    logits = out.logits[:, prompt_len - 1 : -1, :]  # predict tokens prompt_len..end
    targets = full_inputs["input_ids"][:, prompt_len:]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    token_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return token_lp.sum(dim=-1)  # [1]


def score_stage1_completion(text: str, rec: Dict[str, Any]) -> Tuple[float, bool]:
    parsed, ok = parse_vlm_json(text, stage=1)
    if not ok or parsed is None:
        return -0.75, False
    reobs = parsed["reobserve"]
    if not reobs:
        act = parsed["action"]
        rew = float(rec["counterfactuals"][f"reobs0_{act}"]["reward"])
    else:
        # When choosing to reobserve in Stage 1, evaluate reward assuming optimal Stage 2
        # execution (plus small bonus if predicted action matches Stage 2) to provide clean
        # credit assignment for the active reobservation decision.
        act2 = rec["optimal"]["best_action_after_reobs"]
        rew = float(rec["counterfactuals"][f"reobs1_{act2}"]["reward"])
    return rew, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--sft-ckpt", type=Path, default=Path("rua_train/vlm_grpo/outputs/lora_sft"))
    ap.add_argument("--from-base", action="store_true", help="Zero-SFT Pure GRPO directly from base VLM")
    ap.add_argument("--run-name", default="lora_sft_grpo")
    ap.add_argument("--data-dir", type=Path, default=Path("rua_bench/data"))
    ap.add_argument("--out-dir", type=Path, default=Path("rua_train/vlm_grpo/outputs"))
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    train_recs = load_jsonl(args.data_dir / "train.jsonl")
    dev_recs = load_jsonl(args.data_dir / "dev.jsonl")
    test_recs = load_jsonl(args.data_dir / "test.jsonl")

    processor = AutoProcessor.from_pretrained(args.model_id if args.from_base else args.sft_ckpt)
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )
    if args.from_base:
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base, lora_cfg)
    else:
        model = PeftModel.from_pretrained(base, args.sft_ckpt, is_trainable=True)
    # Snapshot initial LoRA weights on CPU to measure parameter movement & act as KL reference
    init_lora = {
        k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad
    }

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01
    )

    t0 = time.time()
    step_logs = []
    nonzero_groups = 0
    total_rollouts = 0
    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
    eos_id = processor.tokenizer.eos_token_id
    perm = torch.randperm(len(train_recs)).tolist()

    for step in range(1, args.steps + 1):
        rec = train_recs[perm[(step - 1) % len(train_recs)]]
        ib = load_img(args.data_dir, rec["images"]["before"])
        inow = load_img(args.data_dir, rec["images"]["obs1"])
        msgs = make_messages(1, rec["scenario"]["goal"], rec["obs1_features"], ib, inow)

        prompt_inputs = processor.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(model.device)
        prompt_len = prompt_inputs["input_ids"].shape[1]

        # 1. Sample G completions stochastically
        model.eval()
        with torch.no_grad():
            gen = model.generate(
                **prompt_inputs,
                max_new_tokens=48,
                do_sample=True,
                temperature=args.temperature,
                top_p=0.98,
                num_return_sequences=args.group_size,
                pad_token_id=pad_id,
            )

        completions_ids = []
        texts = []
        for g in range(args.group_size):
            raw_c = gen[g, prompt_len:]
            # Trim after first EOS/pad token
            if eos_id is not None:
                eos_pos = (raw_c == eos_id).nonzero(as_tuple=False)
                if eos_pos.numel() > 0:
                    raw_c = raw_c[: int(eos_pos[0].item()) + 1]
            completions_ids.append(raw_c)
            texts.append(processor.tokenizer.decode(raw_c, skip_special_tokens=True).strip())

        rewards_list = []
        valid_count = 0
        for txt in texts:
            rew, ok = score_stage1_completion(txt, rec)
            rewards_list.append(rew)
            valid_count += int(ok)
        total_rollouts += args.group_size

        rewards_t = torch.tensor(rewards_list, dtype=torch.float32, device=model.device)
        r_mean = float(rewards_t.mean().item())
        r_std = float(rewards_t.std(unbiased=False).item())

        if r_std < 1e-4:
            step_logs.append(
                {
                    "step": step,
                    "scenario_id": rec["scenario"]["scenario_id"],
                    "mean_reward": round(r_mean, 4),
                    "std_reward": round(r_std, 4),
                    "updated": False,
                    "valid_json": valid_count,
                }
            )
            continue

        nonzero_groups += 1
        advs = (rewards_t - rewards_t.mean()) / (r_std + 1e-5)

        # Build per-completion full input tensors (properly extending Qwen3-VL mm_token_type_ids!)
        full_batches = []
        for g in range(args.group_size):
            comp = completions_ids[g]
            if comp.numel() == 0:
                continue
            full_ids = torch.cat([prompt_inputs["input_ids"][0], comp], dim=0).unsqueeze(0)
            fb = {
                k: v
                for k, v in prompt_inputs.items()
                if k not in ("input_ids", "attention_mask", "mm_token_type_ids")
            }
            fb["input_ids"] = full_ids
            fb["attention_mask"] = torch.ones_like(full_ids)
            if "mm_token_type_ids" in prompt_inputs:
                pad_mm = torch.zeros(
                    (1, comp.shape[0]),
                    dtype=prompt_inputs["mm_token_type_ids"].dtype,
                    device=prompt_inputs["mm_token_type_ids"].device,
                )
                fb["mm_token_type_ids"] = torch.cat([prompt_inputs["mm_token_type_ids"], pad_mm], dim=1)
            full_batches.append((g, fb))

        # Compute frozen SFT reference log-probs (adapter disabled -> wait: we want SFT ref, not base!)
        # Swap in init_lora briefly under no_grad for exact SFT reference log-probs
        with torch.no_grad():
            old_logps = []
            for g, fb in full_batches:
                old_logps.append(compute_sequence_logp(model, prompt_len, fb).detach())

            # Save current weights, load init_lora to get exact SFT ref log-probs, then restore
            cur_lora = {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}
            for k, p in model.named_parameters():
                if p.requires_grad:
                    p.data.copy_(init_lora[k])
            ref_logps = [compute_sequence_logp(model, prompt_len, fb).detach() for _, fb in full_batches]
            for k, p in model.named_parameters():
                if p.requires_grad:
                    p.data.copy_(cur_lora[k])

        # 2. GRPO policy gradient update
        model.train()
        opt.zero_grad()
        total_loss_val = 0.0
        total_kl_val = 0.0
        for idx_b, (g, fb) in enumerate(full_batches):
            new_lp = compute_sequence_logp(model, prompt_len, fb)
            old_lp = old_logps[idx_b]
            ref_lp = ref_logps[idx_b]
            n_tok = max(1, fb["input_ids"].shape[1] - prompt_len)

            ratio = torch.exp((new_lp - old_lp) / n_tok)
            adv_g = advs[g]
            surr1 = ratio * adv_g
            surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_g
            pg_loss = -torch.min(surr1, surr2)

            log_r = (ref_lp - new_lp) / n_tok
            kl = torch.exp(log_r) - log_r - 1.0
            loss = (pg_loss + args.kl_beta * kl) / len(full_batches)
            loss.backward()
            total_loss_val += float(loss.item())
            total_kl_val += float(kl.item()) / len(full_batches)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()

        step_logs.append(
            {
                "step": step,
                "scenario_id": rec["scenario"]["scenario_id"],
                "mean_reward": round(r_mean, 4),
                "std_reward": round(r_std, 4),
                "kl": round(total_kl_val, 5),
                "grad_norm": round(grad_norm, 5),
                "updated": True,
                "valid_json": valid_count,
            }
        )
        if step % 10 == 0 or step == args.steps:
            elapsed = time.time() - t0
            print(
                f"[GRPO] step {step}/{args.steps} r_mean={r_mean:.3f} r_std={r_std:.3f} "
                f"nonzero_groups={nonzero_groups}/{step} grad={grad_norm:.4f} elapsed={elapsed:.1f}s",
                flush=True,
            )

    param_delta = math.sqrt(
        sum(
            float(((p.detach() - init_lora[k]).float() ** 2).sum().item())
            for k, p in model.named_parameters()
            if p.requires_grad
        )
    )
    elapsed_total = time.time() - t0
    peak_vram = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    grpo_ckpt = args.out_dir / args.run_name
    model.save_pretrained(grpo_ckpt)
    processor.save_pretrained(grpo_ckpt)

    grpo_dev, _ = evaluate_vlm(model, processor, dev_recs, args.data_dir, f"{args.run_name}_dev")
    grpo_test, grpo_trows = evaluate_vlm(model, processor, test_recs, args.data_dir, args.run_name)
    (args.out_dir / f"{args.run_name}_test_rows.json").write_text(json.dumps(grpo_trows, indent=2, ensure_ascii=False))

    # Paired comparison vs SFT and Extra-SFT if present
    paired = {}
    sft_rows_path = args.out_dir / "sft_test_rows.json"
    if sft_rows_path.exists():
        sft_trows = json.loads(sft_rows_path.read_text())
        paired["grpo_vs_sft_reward"] = paired_bootstrap_diff(grpo_trows, sft_trows, "reward")
        paired["grpo_vs_sft_success"] = paired_bootstrap_diff(grpo_trows, sft_trows, "success")
    extra_rows_path = args.out_dir / "sft_extra_test_rows.json"
    if extra_rows_path.exists():
        extra_trows = json.loads(extra_rows_path.read_text())
        paired["grpo_vs_sft_extra_reward"] = paired_bootstrap_diff(grpo_trows, extra_trows, "reward")

    report = {
        "model_id": args.model_id,
        "sft_ckpt": str(args.sft_ckpt),
        "grpo_diag": {
            "steps": args.steps,
            "group_size": args.group_size,
            "total_rollouts": total_rollouts,
            "nonzero_variance_groups": nonzero_groups,
            "nonzero_variance_frac": round(nonzero_groups / max(1, args.steps), 4),
            "param_delta_l2": round(param_delta, 6),
            "peak_vram_mib": peak_vram,
            "train_elapsed_s": round(elapsed_total, 2),
            "rollouts_per_hour": round(total_rollouts / max(1e-3, elapsed_total) * 3600.0, 1),
        },
        "vlm_lora_sft_grpo_dev": grpo_dev,
        "vlm_lora_sft_grpo_test": grpo_test,
        "paired_bootstrap": paired,
        "step_logs": step_logs,
    }
    (args.out_dir / f"{args.run_name}_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "step_logs"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
