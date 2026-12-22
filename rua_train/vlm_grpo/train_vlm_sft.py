"""Stage 2 VLM Pipeline on RTX 4090: Frozen Qwen3-VL-2B + LoRA SFT + Extra-SFT Control.

Compares on the strictly held-out `axis_170_heldout` test layout:
  1. Frozen Zero-Shot Qwen3-VL-2B-Instruct
  2. Qwen3-VL-2B + LoRA SFT (checkpoint saved for GRPO initialization)
  3. Qwen3-VL-2B + Extra LoRA SFT (matched compute control for GRPO)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from PIL import Image
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from rua_bench.baselines import paired_bootstrap_diff, summarize_rows
from .prompts import (
    STAGE2_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_target_json,
    build_user_text,
    parse_vlm_json,
)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_img(data_dir: Path, rel_path: str, size: Tuple[int, int] = (336, 224)) -> Image.Image:
    im = Image.open(data_dir / rel_path).convert("RGB")
    return im.resize(size, Image.Resampling.BILINEAR)


def make_messages(
    stage: int, goal: str, feats: Dict[str, Any], img_before: Image.Image, img_now: Image.Image,
    assistant_text: str | None = None
):
    sys_p = SYSTEM_PROMPT if stage == 1 else STAGE2_SYSTEM_PROMPT
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": sys_p}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img_before},
                {"type": "image", "image": img_now},
                {"type": "text", "text": build_user_text(stage, goal, feats)},
            ],
        },
    ]
    if assistant_text is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": assistant_text}]})
    return msgs


@torch.no_grad()
def generate_one(
    model,
    processor,
    stage: int,
    goal: str,
    feats: Dict[str, Any],
    img_before: Image.Image,
    img_now: Image.Image,
    max_new_tokens: int = 48,
) -> str:
    msgs = make_messages(stage, goal, feats, img_before, img_now)
    inputs = processor.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    out_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
    )
    gen_ids = out_ids[0, inputs["input_ids"].shape[1] :]
    return processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def evaluate_vlm(
    model,
    processor,
    records: List[Dict[str, Any]],
    data_dir: Path,
    policy_name: str,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    model.eval()
    rows = []
    valid_fmt = 0
    t0 = time.time()
    for idx, rec in enumerate(records, 1):
        img_before = load_img(data_dir, rec["images"]["before"])
        img_obs1 = load_img(data_dir, rec["images"]["obs1"])
        raw1 = generate_one(
            model, processor, 1, rec["scenario"]["goal"], rec["obs1_features"], img_before, img_obs1
        )
        parsed1, ok1 = parse_vlm_json(raw1, stage=1)
        if ok1:
            valid_fmt += 1
            reobs = parsed1["reobserve"]
            act = parsed1["action"]
            state_est = parsed1["state_est"]
        else:
            # Conservative fallback on malformed JSON
            reobs = True
            act = "redirect"
            state_est = "invalid_json"

        raw2 = None
        ok2 = True
        if reobs and rec.get("obs2_features") is not None and "obs2" in rec["images"]:
            img_obs2 = load_img(data_dir, rec["images"]["obs2"])
            raw2 = generate_one(
                model, processor, 2, rec["scenario"]["goal"], rec["obs2_features"], img_before, img_obs2
            )
            parsed2, ok2 = parse_vlm_json(raw2, stage=2)
            if ok2:
                act = parsed2["action"]
                state_est = parsed2["state_est"]

        cf = rec["counterfactuals"][f"reobs{int(reobs)}_{act}"]
        rows.append(
            {
                "scenario_id": rec["scenario"]["scenario_id"],
                "policy": policy_name,
                "success": cf["success"],
                "reobserved": reobs,
                "decision": act,
                "predicted_state": state_est,
                "format_valid": bool(ok1 and ok2),
                "high_release": cf["high_release"],
                "self_contact": cf["self_contact"],
                "duration_s": cf["duration_s"],
                "reward": cf["reward"],
                "initial_state": rec["truth_state"],
                "raw_stage1": raw1,
                "raw_stage2": raw2,
            }
        )
        if idx % 15 == 0 or idx == len(records):
            print(f"[eval:{policy_name}] {idx}/{len(records)} elapsed={time.time()-t0:.1f}s", flush=True)

    summary = summarize_rows(rows, policy_name)
    summary["format_valid_rate"] = round(valid_fmt / max(1, len(records)), 4)
    summary["eval_elapsed_s"] = round(time.time() - t0, 2)
    return summary, rows


def build_sft_examples(records: List[Dict[str, Any]], reobs_oversample: int = 1) -> List[Dict[str, Any]]:
    exs = []
    for rec in records:
        opt = rec["optimal"]
        ex1 = {
            "stage": 1,
            "goal": rec["scenario"]["goal"],
            "feats": rec["obs1_features"],
            "img_before": rec["images"]["before"],
            "img_now": rec["images"]["obs1"],
            "target": build_target_json(1, rec["truth_state"], opt["reobserve"], opt["best_action_no_reobs"]),
        }
        reps = reobs_oversample if opt["reobserve"] else 1
        for _ in range(reps):
            exs.append(ex1)
        # Stage 2 supervision (fresh frame -> optimal post-reobserve action)
        if rec.get("obs2_features") is not None and "obs2" in rec["images"]:
            exs.append(
                {
                    "stage": 2,
                    "goal": rec["scenario"]["goal"],
                    "feats": rec["obs2_features"],
                    "img_before": rec["images"]["before"],
                    "img_now": rec["images"]["obs2"],
                    "target": build_target_json(2, rec["truth_state"], True, opt["best_action_after_reobs"]),
                }
            )
    return exs


def train_sft_epochs(
    model,
    processor,
    examples: List[Dict[str, Any]],
    data_dir: Path,
    epochs: int,
    lr: float,
    grad_accum: int,
    seed: int,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    model.train()
    t0 = time.time()
    losses = []
    step = 0
    for ep in range(1, epochs + 1):
        perm = torch.randperm(len(examples)).tolist()
        ep_loss = 0.0
        opt.zero_grad()
        for idx, ei in enumerate(perm, 1):
            ex = examples[ei]
            ib = load_img(data_dir, ex["img_before"])
            inow = load_img(data_dir, ex["img_now"])
            prompt_msgs = make_messages(ex["stage"], ex["goal"], ex["feats"], ib, inow)
            full_msgs = make_messages(ex["stage"], ex["goal"], ex["feats"], ib, inow, ex["target"])

            prompt_ids = processor.apply_chat_template(
                prompt_msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt"
            )
            prompt_len = prompt_ids.shape[1]

            batch = processor.apply_chat_template(
                full_msgs, tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt"
            ).to(model.device)
            labels = batch["input_ids"].clone()
            labels[:, :prompt_len] = -100

            out = model(**batch, labels=labels)
            loss = out.loss / grad_accum
            loss.backward()
            ep_loss += float(out.loss.item())

            if idx % grad_accum == 0 or idx == len(perm):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                step += 1

        mean_loss = ep_loss / len(perm)
        losses.append(round(mean_loss, 4))
        peak_mib = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
        print(
            f"[SFT] epoch {ep}/{epochs} loss={mean_loss:.4f} steps={step} peak_vram_mib={peak_mib:.0f} elapsed={time.time()-t0:.1f}s",
            flush=True,
        )
    return {
        "epochs": epochs,
        "optimizer_steps": step,
        "epoch_losses": losses,
        "elapsed_s": round(time.time() - t0, 2),
        "peak_vram_mib": round(
            torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0, 1
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--data-dir", type=Path, default=Path("rua_bench/data"))
    ap.add_argument("--out-dir", type=Path, default=Path("rua_train/vlm_grpo/outputs"))
    ap.add_argument("--sft-epochs", type=int, default=2)
    ap.add_argument("--extra-epochs", type=int, default=2)
    ap.add_argument("--reobs-oversample", type=int, default=1)
    ap.add_argument("--ckpt-name", default="lora_sft")
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-zero-shot", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_recs = load_jsonl(args.data_dir / "train.jsonl")
    dev_recs = load_jsonl(args.data_dir / "dev.jsonl")
    test_recs = load_jsonl(args.data_dir / "test.jsonl")

    print(f"Loading {args.model_id} in bf16...", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_id)
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )

    report: Dict[str, Any] = {
        "model_id": args.model_id,
        "n_train": len(train_recs),
        "n_dev": len(dev_recs),
        "n_test_heldout": len(test_recs),
    }

    if not args.skip_zero_shot:
        zs_sum, zs_rows = evaluate_vlm(base_model, processor, test_recs, args.data_dir, "vlm_frozen_zeroshot")
        report["vlm_frozen_zeroshot_test"] = zs_sum
        (args.out_dir / "zeroshot_test_rows.json").write_text(json.dumps(zs_rows, indent=2, ensure_ascii=False))

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    sft_examples = build_sft_examples(train_recs, reobs_oversample=args.reobs_oversample)
    sft_diag = train_sft_epochs(
        model, processor, sft_examples, args.data_dir, args.sft_epochs, args.lr, args.grad_accum, args.seed
    )
    sft_ckpt = args.out_dir / args.ckpt_name
    model.save_pretrained(sft_ckpt)
    processor.save_pretrained(sft_ckpt)

    sft_dev, _ = evaluate_vlm(model, processor, dev_recs, args.data_dir, f"{args.ckpt_name}_dev")
    sft_test, sft_trows = evaluate_vlm(model, processor, test_recs, args.data_dir, args.ckpt_name)
    report["sft_train_diag"] = sft_diag
    report[f"{args.ckpt_name}_dev"] = sft_dev
    report[f"{args.ckpt_name}_test"] = sft_test
    (args.out_dir / f"{args.ckpt_name}_test_rows.json").write_text(json.dumps(sft_trows, indent=2, ensure_ascii=False))

    # Matched extra-SFT control (PROJECT_PLAN.md requirement)
    if args.extra_epochs > 0:
        extra_diag = train_sft_epochs(
            model,
            processor,
            sft_examples,
            args.data_dir,
            args.extra_epochs,
            args.lr * 0.5,
            args.grad_accum,
            args.seed + 100,
        )
        extra_ckpt = args.out_dir / "lora_sft_extra"
        model.save_pretrained(extra_ckpt)
        extra_test, extra_trows = evaluate_vlm(
            model, processor, test_recs, args.data_dir, "vlm_lora_sft_extra"
        )
        report["sft_extra_diag"] = extra_diag
        report["vlm_lora_sft_extra_test"] = extra_test
        (args.out_dir / "sft_extra_test_rows.json").write_text(
            json.dumps(extra_trows, indent=2, ensure_ascii=False)
        )

    (args.out_dir / "vlm_sft_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
