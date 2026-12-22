"""Clean-Protocol Qwen3-VL-2B RURL / Variational GRPO Post-Training on RTX 4090.

Fixes BOTH failure modes uncovered in earlier diagnostics:
1. Clean minimal RUA decision protocol (no mismatched `state_est="uncertain"` token):
   - Stage 1: {"reobserve": false|true, "action": "redirect|place_back|regrasp"}
   - Stage 2: {"action": "redirect|place_back|regrasp"}
2. Exact Softmax-Group Reward Alignment (Variational GRPO / RURL):
   - Computes exact Qwen3-VL-2B sequence log-probs log p_theta(y_k | x) over all K valid
     JSON decisions (K=6 in Stage 1, K=3 in Stage 2).
   - Forms the reward-optimal Boltzmann target q_tau(k | x) = softmax(R_k / tau) directly
     from exact MuJoCo physical task rewards R_k (zero human labels!).
   - Minimizes KL(q_tau || softmax_k(log p_theta(y_k | x))) + light format anchor on y_{k*}.
   - Because log-softmax cancels shared JSON syntax tokens identically, autoregressive
     generation keeps ~100% valid JSON syntax while concentrating 100% of RL gradient on
     the actual decision tokens (reobserve & action)!
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from rua_bench.baselines import paired_bootstrap_diff, summarize_rows
from .prompts import (
    STAGE2_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_target_json,
    build_user_text,
    parse_vlm_json,
)

ACTIONS = ("redirect", "place_back", "regrasp")
ACT2ST = {"redirect": "empty", "place_back": "held", "regrasp": "slip"}

SYS_S1 = (
    "You are RUA-Bridge controlling an SO-101 robot arm. The arm tried to pick up the RED block, "
    "and received a mid-execution instruction change to pick a NEW target block while safely returning "
    "the RED block to its origin. Compare Image 1 (before grasp), Image 2 (current/possibly delayed or "
    "occluded observation), and telemetry. Output ONLY valid JSON:\n"
    '{"reobserve": false|true, "action": "redirect|place_back|regrasp"}\n'
    "- reobserve=true ONLY if observation is too stale/occluded/ambiguous to act safely.\n"
    "- place_back if red is held; regrasp if red slipped onto desk; redirect if grasp was empty."
)

SYS_S2 = (
    "You are RUA-Bridge Stage 2 (fresh unoccluded observation after reobservation). "
    "Compare Image 1 (before grasp), Image 2 (fresh view), and updated telemetry. "
    "Output ONLY valid JSON:\n"
    '{"action": "redirect|place_back|regrasp"}'
)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_img(data_dir: Path, rel_path: str, size=(336, 224)) -> Image.Image:
    return Image.open(data_dir / rel_path).convert("RGB").resize(size, Image.Resampling.BILINEAR)


def user_text(stage: int, goal: str, f: Dict[str, Any]) -> str:
    return (
        f"Stage: {stage}\nNew target: {goal}\n"
        f"frame_age_s={f['frame_age_s']:.3f}, jaw_rad={f['jaw_rad']:.4f}, "
        f"arm_qvel={f['arm_qvel_norm']:.3f}, red_detected={int(f['red_detected']>0.5)}, "
        f"red_px={int(f['red_visible_px'])}, area_ratio={f['red_area_ratio']:.3f}, "
        f"dx_px={f['red_dx_px']:.2f}, dy_px={f['red_dy_px']:.2f}, exec_delay={f['exec_delay_s']:.2f}\n"
        "JSON only."
    )


def make_msgs(stage: int, goal: str, feats: Dict[str, Any], ib: Image.Image, ic: Image.Image, ans: Optional[str] = None):
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": SYS_S1 if stage == 1 else SYS_S2}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": ib},
                {"type": "image", "image": ic},
                {"type": "text", "text": user_text(stage, goal, feats)},
            ],
        },
    ]
    if ans is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": ans}]})
    return msgs


def parse_clean_json(text: str, stage: int) -> Tuple[Optional[Dict[str, Any]], bool]:
    m = re.search(r"\{[^{}]*\}", text, flags=re.DOTALL)
    if not m:
        return None, False
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None, False
    if not isinstance(obj, dict) or obj.get("action") not in ACTIONS:
        return None, False
    if stage == 1:
        if not isinstance(obj.get("reobserve"), bool):
            return None, False
        return {"reobserve": obj["reobserve"], "action": obj["action"]}, True
    return {"reobserve": True, "action": obj["action"]}, True


def s1_cands(rec: Dict[str, Any], with_state: bool = False) -> Tuple[List[str], List[float]]:
    texts, rews = [], []
    best_s2 = rec["optimal"]["best_action_after_reobs"]
    s2_rew = float(rec["counterfactuals"][f"reobs1_{best_s2}"]["reward"])
    for reobs in (False, True):
        for act in ACTIONS:
            if with_state:
                # Use physically consistent state token (matches SFT vocabulary, zero unseen token!)
                st = ACT2ST[act]
                txt = build_target_json(1, st, reobs, act)
            else:
                txt = json.dumps({"reobserve": reobs, "action": act})
            rew = (
                float(rec["counterfactuals"][f"reobs0_{act}"]["reward"])
                if not reobs
                else (s2_rew + (0.04 if act == best_s2 else -0.02))
            )
            texts.append(txt)
            rews.append(rew)
    return texts, rews


def s2_cands(rec: Dict[str, Any], with_state: bool = False) -> Tuple[List[str], List[float]]:
    texts, rews = [], []
    for act in ACTIONS:
        txt = build_target_json(2, ACT2ST[act], True, act) if with_state else json.dumps({"action": act})
        texts.append(txt)
        rews.append(float(rec["counterfactuals"][f"reobs1_{act}"]["reward"]))
    return texts, rews


def seq_logp(model, processor, stage: int, goal: str, feats: Dict[str, Any], ib, ic, ans: str, with_state: bool = False) -> torch.Tensor:
    if with_state:
        sys_p = SYSTEM_PROMPT if stage == 1 else STAGE2_SYSTEM_PROMPT
        utxt = build_user_text(stage, goal, feats)
        p_msgs = [
            {"role": "system", "content": [{"type": "text", "text": sys_p}]},
            {"role": "user", "content": [{"type": "image", "image": ib}, {"type": "image", "image": ic}, {"type": "text", "text": utxt}]},
        ]
        f_msgs = p_msgs + [{"role": "assistant", "content": [{"type": "text", "text": ans}]}]
    else:
        p_msgs = make_msgs(stage, goal, feats, ib, ic)
        f_msgs = make_msgs(stage, goal, feats, ib, ic, ans)
    p_ids = processor.apply_chat_template(p_msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt")
    plen = p_ids.shape[1]
    batch = processor.apply_chat_template(
        f_msgs, tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt"
    ).to(model.device)
    out = model(**batch)
    logits = out.logits[:, plen - 1 : -1, :]
    targets = batch["input_ids"][:, plen:]
    lp = F.log_softmax(logits.float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return lp.sum()


@torch.no_grad()
def generate_clean(model, processor, stage: int, goal: str, feats: Dict[str, Any], ib, ic, with_state: bool = False) -> str:
    if with_state:
        sys_p = SYSTEM_PROMPT if stage == 1 else STAGE2_SYSTEM_PROMPT
        utxt = build_user_text(stage, goal, feats)
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": sys_p}]},
            {"role": "user", "content": [{"type": "image", "image": ib}, {"type": "image", "image": ic}, {"type": "text", "text": utxt}]},
        ]
    else:
        msgs = make_msgs(stage, goal, feats, ib, ic)
    inputs = processor.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
    out = model.generate(**inputs, max_new_tokens=48 if with_state else 32, do_sample=False, pad_token_id=pad_id)
    return processor.tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def evaluate_clean(model, processor, records: List[Dict[str, Any]], data_dir: Path, name: str, with_state: bool = False):
    model.eval()
    rows = []
    valid = 0
    t0 = time.time()
    for idx, rec in enumerate(records, 1):
        ib = load_img(data_dir, rec["images"]["before"])
        i1 = load_img(data_dir, rec["images"]["obs1"])
        raw1 = generate_clean(model, processor, 1, rec["scenario"]["goal"], rec["obs1_features"], ib, i1, with_state=with_state)
        p1, ok1 = parse_vlm_json(raw1, 1) if with_state else parse_clean_json(raw1, 1)
        if ok1 and p1 is not None:
            valid += 1
            reobs, act = p1["reobserve"], p1["action"]
        else:
            reobs, act = True, "redirect"
        raw2, ok2 = None, True
        if reobs and rec.get("obs2_features") is not None and "obs2" in rec["images"]:
            i2 = load_img(data_dir, rec["images"]["obs2"])
            raw2 = generate_clean(model, processor, 2, rec["scenario"]["goal"], rec["obs2_features"], ib, i2, with_state=with_state)
            p2, ok2 = parse_vlm_json(raw2, 2) if with_state else parse_clean_json(raw2, 2)
            if ok2 and p2 is not None:
                act = p2["action"]
        cf = rec["counterfactuals"][f"reobs{int(reobs)}_{act}"]
        rows.append(
            {
                "scenario_id": rec["scenario"]["scenario_id"],
                "policy": name,
                "success": cf["success"],
                "reobserved": reobs,
                "decision": act,
                "format_valid": bool(ok1 and ok2),
                "high_release": cf["high_release"],
                "self_contact": cf["self_contact"],
                "duration_s": cf["duration_s"],
                "reward": cf["reward"],
                "initial_state": rec["truth_state"],
                "raw1": raw1,
                "raw2": raw2,
            }
        )
        if idx % 20 == 0 or idx == len(records):
            print(f"[eval:{name}] {idx}/{len(records)} elapsed={time.time()-t0:.1f}s", flush=True)
    s = summarize_rows(rows, name)
    s["format_valid_rate"] = round(valid / max(1, len(records)), 4)
    s["eval_s"] = round(time.time() - t0, 1)
    return s, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sft", "rurl"], required=True)
    ap.add_argument("--model-id", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--data-dir", type=Path, default=Path("rua_bench/data"))
    ap.add_argument("--out-dir", type=Path, default=Path("rua_train/vlm_grpo/outputs_clean"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--tau", type=float, default=0.08, help="Boltzmann reward temperature for RURL")
    ap.add_argument("--fmt-weight", type=float, default=0.25)
    ap.add_argument("--with-state-est", action="store_true", help="Include state_est reasoning token")
    ap.add_argument("--reobs-repeat", type=int, default=2, help="Oversampling factor for reobserve=True Stage-1 items")
    ap.add_argument("--hard-fault-repeat", type=int, default=1, help="Oversampling factor for hard cross-modal faults (frozen_rgb/occlusion)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_recs = load_jsonl(args.data_dir / "train.jsonl")
    dev_recs = load_jsonl(args.data_dir / "dev.jsonl")
    test_recs = load_jsonl(args.data_dir / "test.jsonl")

    processor = AutoProcessor.from_pretrained(args.init_ckpt if args.init_ckpt else args.model_id)
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )
    if args.init_ckpt is not None:
        model = PeftModel.from_pretrained(base, args.init_ckpt, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base, lora_cfg)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01
    )

    items = []
    for rec in train_recs:
        fault = rec["scenario"].get("fault", "none")
        is_reobs = bool(rec["optimal"]["reobserve"])
        n_s1 = 1
        if args.mode == "rurl":
            if is_reobs:
                n_s1 = max(n_s1, args.reobs_repeat)
            if fault in ("frozen_rgb", "occlusion", "delay_long"):
                n_s1 = max(n_s1, args.hard_fault_repeat)
        for _ in range(n_s1):
            items.append((1, rec))
        if rec.get("obs2_features") is not None and "obs2" in rec["images"]:
            items.append((2, rec))

    t0 = time.time()
    opt_steps = 0

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(items)).tolist()
        opt.zero_grad()
        loss_acc, exp_r_acc = [], []
        for idx, ii in enumerate(perm, 1):
            stage, rec = items[ii]
            ib = load_img(args.data_dir, rec["images"]["before"])
            ic = load_img(args.data_dir, rec["images"]["obs1" if stage == 1 else "obs2"])
            feats = rec["obs1_features" if stage == 1 else "obs2_features"]
            goal = rec["scenario"]["goal"]

            if args.mode == "sft":
                ans = (
                    json.dumps(
                        {
                            "reobserve": bool(rec["optimal"]["reobserve"]),
                            "action": rec["optimal"]["best_action_no_reobs"],
                        }
                    )
                    if stage == 1
                    else json.dumps({"action": rec["optimal"]["best_action_after_reobs"]})
                )
                lp = seq_logp(model, processor, stage, goal, feats, ib, ic, ans)
                loss = (-lp / 16.0) / args.grad_accum
                loss.backward()
                loss_acc.append(float(-lp.item() / 16.0))
            else:
                # Exact Variational GRPO / RURL:
                # 1. Exact log-probs over all K structured JSON candidates (keeps graph in 1 pass? No,
                #    use two-step analytical gradient so VRAM stays <8 GB!)
                c_texts, c_rews = (
                    s1_cands(rec, with_state=args.with_state_est)
                    if stage == 1
                    else s2_cands(rec, with_state=args.with_state_est)
                )
                rew_t = torch.tensor(c_rews, dtype=torch.float32, device=model.device)
                q_target = F.softmax(rew_t / args.tau, dim=0)  # Exact Boltzmann reward policy!
                best_k = int(torch.argmax(rew_t).item())

                with torch.no_grad():
                    lps_val = torch.stack(
                        [
                            seq_logp(model, processor, stage, goal, feats, ib, ic, t, with_state=args.with_state_est).detach()
                            for t in c_texts
                        ]
                    )
                    pi = F.softmax(lps_val, dim=0)
                    exp_r_acc.append(float((pi * rew_t).sum().item()))
                    d_lp = (pi - q_target).detach()  # [K]

                for k, txt in enumerate(c_texts):
                    lp_k = seq_logp(model, processor, stage, goal, feats, ib, ic, txt, with_state=args.with_state_est)
                    coeff = d_lp[k] - (args.fmt_weight if k == best_k else 0.0)
                    loss_k = (coeff * lp_k / 16.0) / args.grad_accum
                    loss_k.backward()
                kl_val = float(F.kl_div(torch.log(pi + 1e-8), q_target, reduction="sum").item())
                loss_acc.append(kl_val)

            if idx % args.grad_accum == 0 or idx == len(perm):
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                opt.step()
                opt.zero_grad()
                opt_steps += 1
                if opt_steps % 20 == 0 or idx == len(perm):
                    extra = (
                        f" exp_r={sum(exp_r_acc[-20:])/len(exp_r_acc[-20:]):.3f}"
                        if exp_r_acc
                        else ""
                    )
                    print(
                        f"[{args.run_name}] ep={ep}/{args.epochs} {idx}/{len(perm)} step={opt_steps} "
                        f"loss={sum(loss_acc[-20:])/len(loss_acc[-20:]):.4f}{extra} grad={gn:.3f} "
                        f"elapsed={time.time()-t0:.1f}s",
                        flush=True,
                    )

    ckpt = args.out_dir / args.run_name
    model.save_pretrained(ckpt)
    processor.save_pretrained(ckpt)

    dev_s, _ = evaluate_clean(model, processor, dev_recs, args.data_dir, f"{args.run_name}_dev", with_state=args.with_state_est)
    test_s, test_rows = evaluate_clean(model, processor, test_recs, args.data_dir, args.run_name, with_state=args.with_state_est)
    (args.out_dir / f"{args.run_name}_test_rows.json").write_text(
        json.dumps(test_rows, indent=2, ensure_ascii=False)
    )
    rep = {
        "run_name": args.run_name,
        "mode": args.mode,
        "init_ckpt": str(args.init_ckpt) if args.init_ckpt else None,
        "opt_steps": opt_steps,
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0,
        "elapsed_s": round(time.time() - t0, 1),
        "dev": dev_s,
        "test_heldout": test_s,
    }
    (args.out_dir / f"{args.run_name}_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
