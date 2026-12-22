"""Stage 1 Learned Policy: PyTorch MLP Active-Reobservation & Recovery (SFT + GRPO).

Directly upgrades the hand-coded rule `if image_delay > 0.15: reobserve()` into:
  1. `mlp_sft`: Supervised neural policy predicting (reobserve, action) from obs features.
  2. `mlp_sft_extra`: Equal-step supervised control (isolates RL gain from extra training).
  3. `mlp_sft_grpo`: Group-Relative Policy Optimization (GRPO) using exact MuJoCo task rewards!

Evaluates all models on the strictly held-out `axis_170_heldout` test layout with Wilson 95% CI
and paired bootstrap significance tests against the hand-coded active rule.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rua_bench.baselines import paired_bootstrap_diff, summarize_rows

ACTIONS = ("redirect", "place_back", "regrasp")
ACT2IDX = {a: i for i, a in enumerate(ACTIONS)}
DATA_DIR = Path(__file__).resolve().parents[2] / "rua_bench" / "data"
OUT_DIR = Path(__file__).resolve().parent / "outputs"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


class ActivePolicyMLP(nn.Module):
    """Two-stage neural policy:
    - reobs_head(x1) -> 2 logits [skip_reobserve, do_reobserve]
    - act_head(x_active) -> 3 logits [redirect, place_back, regrasp]
    """

    def __init__(self, in_dim: int = 11, hidden: int = 64):
        super().__init__()
        self.reobs_net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 2),
        )
        self.act_net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, len(ACTIONS)),
        )

    def forward_reobs(self, x1: torch.Tensor) -> torch.Tensor:
        return self.reobs_net(x1)

    def forward_act(self, x: torch.Tensor) -> torch.Tensor:
        return self.act_net(x)


def fit_norm(records: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    vecs = [r["obs1_vec"] for r in records] + [
        r["obs2_vec"] for r in records if r.get("obs2_vec") is not None
    ]
    arr = np.asarray(vecs, dtype=np.float32)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    std = np.where(std < 1e-4, 1.0, std)
    return mean, std


def norm_vec(vec: List[float], mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (np.asarray(vec, dtype=np.float32) - mean) / std


def evaluate_model(
    model: ActivePolicyMLP,
    records: List[Dict[str, Any]],
    mean: np.ndarray,
    std: np.ndarray,
    policy_name: str,
    device: torch.device,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    model.eval()
    eval_rows = []
    with torch.no_grad():
        for rec in records:
            x1 = torch.tensor(norm_vec(rec["obs1_vec"], mean, std), device=device).unsqueeze(0)
            reobs = bool(model.forward_reobs(x1).argmax(dim=-1).item() == 1)
            obs_vec = rec["obs2_vec"] if (reobs and rec.get("obs2_vec") is not None) else rec["obs1_vec"]
            xa = torch.tensor(norm_vec(obs_vec, mean, std), device=device).unsqueeze(0)
            act_idx = int(model.forward_act(xa).argmax(dim=-1).item())
            act = ACTIONS[act_idx]

            cf = rec["counterfactuals"][f"reobs{int(reobs)}_{act}"]
            eval_rows.append(
                {
                    "scenario_id": rec["scenario"]["scenario_id"],
                    "policy": policy_name,
                    "success": cf["success"],
                    "reobserved": reobs,
                    "decision": act,
                    "high_release": cf["high_release"],
                    "self_contact": cf["self_contact"],
                    "duration_s": cf["duration_s"],
                    "reward": cf["reward"],
                    "initial_state": rec["truth_state"],
                }
            )
    return summarize_rows(eval_rows, policy_name), eval_rows


def train_sft(
    train_recs: List[Dict[str, Any]],
    mean: np.ndarray,
    std: np.ndarray,
    epochs: int,
    lr: float,
    seed: int,
    device: torch.device,
    init_model: ActivePolicyMLP | None = None,
) -> ActivePolicyMLP:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = copy.deepcopy(init_model) if init_model is not None else ActivePolicyMLP(len(mean)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)

    x1_list, y_reobs_list = [], []
    xa_list, y_act_list = [], []
    for rec in train_recs:
        x1 = norm_vec(rec["obs1_vec"], mean, std)
        x1_list.append(x1)
        y_reobs_list.append(1 if rec["optimal"]["reobserve"] else 0)

        # Action supervision on both Stage 1 (no reobs) and Stage 2 (after reobs)
        xa_list.append(x1)
        y_act_list.append(ACT2IDX[rec["optimal"]["best_action_no_reobs"]])
        if rec.get("obs2_vec") is not None:
            xa_list.append(norm_vec(rec["obs2_vec"], mean, std))
            y_act_list.append(ACT2IDX[rec["optimal"]["best_action_after_reobs"]])

    X1 = torch.tensor(np.asarray(x1_list), device=device)
    Y_reobs = torch.tensor(y_reobs_list, dtype=torch.long, device=device)
    XA = torch.tensor(np.asarray(xa_list), device=device)
    Y_act = torch.tensor(y_act_list, dtype=torch.long, device=device)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss_r = F.cross_entropy(model.forward_reobs(X1), Y_reobs)
        loss_a = F.cross_entropy(model.forward_act(XA), Y_act)
        loss = loss_r + loss_a
        loss.backward()
        opt.step()
    return model


def train_grpo(
    sft_model: ActivePolicyMLP,
    train_recs: List[Dict[str, Any]],
    mean: np.ndarray,
    std: np.ndarray,
    steps: int,
    group_size: int,
    lr: float,
    kl_beta: float,
    clip_eps: float,
    seed: int,
    device: torch.device,
) -> Tuple[ActivePolicyMLP, Dict[str, Any]]:
    """True Group-Relative Policy Optimization (GRPO) on exact MuJoCo physical rewards."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    ref_model = copy.deepcopy(sft_model).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    policy = copy.deepcopy(sft_model).to(device)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)

    # Pre-tensorize observations for fast rollout
    X1 = torch.tensor(
        np.asarray([norm_vec(r["obs1_vec"], mean, std) for r in train_recs]), device=device
    )
    X2 = torch.tensor(
        np.asarray(
            [
                norm_vec(r["obs2_vec"] if r.get("obs2_vec") is not None else r["obs1_vec"], mean, std)
                for r in train_recs
            ]
        ),
        device=device,
    )
    # Exact physical reward table [N, 2, 3] for (reobserve, action)
    R_table = torch.zeros((len(train_recs), 2, len(ACTIONS)), dtype=torch.float32, device=device)
    for i, rec in enumerate(train_recs):
        for r_idx in (0, 1):
            for a_idx, act in enumerate(ACTIONS):
                R_table[i, r_idx, a_idx] = float(
                    rec["counterfactuals"][f"reobs{r_idx}_{act}"]["reward"]
                )

    logs = []
    N = len(train_recs)

    for step in range(1, steps + 1):
        policy.eval()
        with torch.no_grad():
            r_logits_old = policy.forward_reobs(X1)  # [N, 2]
            r_probs_old = F.softmax(r_logits_old, dim=-1)
            a1_logits_old = policy.forward_act(X1)  # [N, 3]
            a2_logits_old = policy.forward_act(X2)  # [N, 3]

            # Sample G trajectories per scenario: joint policy p(r, a | s) = p(r | x1) * p(a | x_{r})
            # Slight exploration floor avoids zero-variance collapse
            r_dist_old = torch.distributions.Categorical(probs=0.92 * r_probs_old + 0.04)
            sampled_r = r_dist_old.sample((group_size,)).T  # [N, G]

            a_logits_sel = torch.where(
                sampled_r.unsqueeze(-1) == 1,
                a2_logits_old.unsqueeze(1).expand(-1, group_size, -1),
                a1_logits_old.unsqueeze(1).expand(-1, group_size, -1),
            )
            a_probs_old = F.softmax(a_logits_sel, dim=-1)
            a_dist_old = torch.distributions.Categorical(probs=0.92 * a_probs_old + 0.08 / 3.0)
            sampled_a = a_dist_old.sample()  # [N, G]

            # Exact physical reward lookup
            idx_n = torch.arange(N, device=device).unsqueeze(1).expand(N, group_size)
            rewards = R_table[idx_n, sampled_r, sampled_a]  # [N, G]

            r_mean = rewards.mean(dim=1, keepdim=True)
            r_std = rewards.std(dim=1, keepdim=True)
            nonzero_var = (r_std.squeeze(-1) > 1e-4).float().mean().item()
            adv = (rewards - r_mean) / (r_std + 1e-5)  # Group-relative advantage [N, G]

            # Old & reference log-probs
            lp_r_old = F.log_softmax(r_logits_old, dim=-1).gather(1, sampled_r)
            lp_a_old = F.log_softmax(a_logits_sel, dim=-1).gather(2, sampled_a.unsqueeze(-1)).squeeze(-1)
            old_logp = lp_r_old + lp_a_old

            ref_r = F.log_softmax(ref_model.forward_reobs(X1), dim=-1).gather(1, sampled_r)
            ref_a_logits = torch.where(
                sampled_r.unsqueeze(-1) == 1,
                ref_model.forward_act(X2).unsqueeze(1).expand(-1, group_size, -1),
                ref_model.forward_act(X1).unsqueeze(1).expand(-1, group_size, -1),
            )
            ref_a = F.log_softmax(ref_a_logits, dim=-1).gather(2, sampled_a.unsqueeze(-1)).squeeze(-1)
            ref_logp = ref_r + ref_a

        # GRPO clipped update + KL regularization
        policy.train()
        opt.zero_grad()
        r_logits_new = policy.forward_reobs(X1)
        a_logits_new = torch.where(
            sampled_r.unsqueeze(-1) == 1,
            policy.forward_act(X2).unsqueeze(1).expand(-1, group_size, -1),
            policy.forward_act(X1).unsqueeze(1).expand(-1, group_size, -1),
        )
        new_logp = (
            F.log_softmax(r_logits_new, dim=-1).gather(1, sampled_r)
            + F.log_softmax(a_logits_new, dim=-1).gather(2, sampled_a.unsqueeze(-1)).squeeze(-1)
        )

        ratio = torch.exp(new_logp - old_logp)
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
        pg_loss = -torch.min(surr1, surr2).mean()

        # Schulman k3 KL estimator: exp(ref - new) - (ref - new) - 1
        log_r = ref_logp - new_logp
        kl = (torch.exp(log_r) - log_r - 1.0).mean()

        loss = pg_loss + kl_beta * kl
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0).item())
        opt.step()

        if step in (1, steps // 2, steps) or step % 40 == 0:
            logs.append(
                {
                    "step": step,
                    "mean_reward": round(float(rewards.mean().item()), 4),
                    "mean_group_std": round(float(r_std.mean().item()), 4),
                    "nonzero_var_frac": round(float(nonzero_var), 4),
                    "kl": round(float(kl.item()), 5),
                    "grad_norm": round(grad_norm, 5),
                }
            )

    param_delta = math.sqrt(
        sum(
            float(((p - q) ** 2).sum().item())
            for p, q in zip(policy.parameters(), ref_model.parameters())
        )
    )
    diag = {"param_delta_l2": round(param_delta, 5), "steps": steps, "logs": logs}
    return policy, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    ap.add_argument("--sft-epochs", type=int, default=200)
    ap.add_argument("--grpo-steps", type=int, default=160)
    ap.add_argument("--group-size", type=int, default=8)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_recs = load_jsonl(args.data_dir / "train.jsonl")
    dev_recs = load_jsonl(args.data_dir / "dev.jsonl")
    test_recs = load_jsonl(args.data_dir / "test.jsonl")

    mean, std = fit_norm(train_recs)

    # Also build rule baseline test rows directly from test.jsonl for exact paired bootstrap
    rule_test_rows: Dict[str, List[Dict[str, Any]]] = {}
    for pname in ("rule_direct_switch", "rule_reuse", "rule_always_reobserve", "rule_handcoded_active"):
        rows = []
        for rec in test_recs:
            b = rec["baselines"][pname]
            cf = rec["counterfactuals"][f"reobs{int(b['reobserved'])}_{b['decision']}"]
            rows.append(
                {
                    "scenario_id": rec["scenario"]["scenario_id"],
                    "policy": pname,
                    "success": b["success"],
                    "reobserved": b["reobserved"],
                    "decision": b["decision"],
                    "high_release": cf["high_release"],
                    "self_contact": cf["self_contact"],
                    "duration_s": b["duration_s"],
                    "reward": b["reward"],
                    "initial_state": rec["truth_state"],
                }
            )
        rule_test_rows[pname] = rows

    per_seed = []
    agg_rows: Dict[str, List[Dict[str, Any]]] = {"mlp_sft": [], "mlp_sft_extra": [], "mlp_sft_grpo": []}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        sft = train_sft(train_recs, mean, std, args.sft_epochs, lr=3e-3, seed=seed, device=device)
        sft_extra = train_sft(
            train_recs, mean, std, args.sft_epochs, lr=1e-3, seed=seed + 100, device=device, init_model=sft
        )
        grpo, diag = train_grpo(
            sft,
            train_recs,
            mean,
            std,
            steps=args.grpo_steps,
            group_size=args.group_size,
            lr=1.5e-3,
            kl_beta=0.05,
            clip_eps=0.2,
            seed=seed,
            device=device,
        )

        sft_dev, _ = evaluate_model(sft, dev_recs, mean, std, "mlp_sft", device)
        grpo_dev, _ = evaluate_model(grpo, dev_recs, mean, std, "mlp_sft_grpo", device)

        sft_test, sft_trows = evaluate_model(sft, test_recs, mean, std, "mlp_sft", device)
        extra_test, extra_trows = evaluate_model(sft_extra, test_recs, mean, std, "mlp_sft_extra", device)
        grpo_test, grpo_trows = evaluate_model(grpo, test_recs, mean, std, "mlp_sft_grpo", device)

        agg_rows["mlp_sft"].append(sft_trows)
        agg_rows["mlp_sft_extra"].append(extra_trows)
        agg_rows["mlp_sft_grpo"].append(grpo_trows)

        if seed == args.seeds[0]:
            torch.save(
                {
                    "sft_state_dict": sft.state_dict(),
                    "grpo_state_dict": grpo.state_dict(),
                    "norm_mean": mean.tolist(),
                    "norm_std": std.tolist(),
                },
                OUT_DIR / "mlp_policy_seed11.pt",
            )

        per_seed.append(
            {
                "seed": seed,
                "dev": {"mlp_sft": sft_dev, "mlp_sft_grpo": grpo_dev},
                "test": {
                    "mlp_sft": sft_test,
                    "mlp_sft_extra": extra_test,
                    "mlp_sft_grpo": grpo_test,
                },
                "grpo_diag": diag,
                "paired_grpo_vs_handcoded_reward": paired_bootstrap_diff(
                    grpo_trows, rule_test_rows["rule_handcoded_active"], metric="reward"
                ),
                "paired_grpo_vs_handcoded_success": paired_bootstrap_diff(
                    grpo_trows, rule_test_rows["rule_handcoded_active"], metric="success"
                ),
                "paired_grpo_vs_sft_reward": paired_bootstrap_diff(
                    grpo_trows, sft_trows, metric="reward"
                ),
            }
        )

    # Multi-seed average summary on strictly held-out test set
    def multi_seed_summary(name: str, seed_row_lists: List[List[Dict[str, Any]]]) -> Dict[str, Any]:
        flat = [r for sub in seed_row_lists for r in sub]
        s = summarize_rows(flat, name)
        s["seeds"] = len(seed_row_lists)
        s["per_seed_success"] = [
            round(sum(r["success"] for r in sub) / len(sub), 4) for sub in seed_row_lists
        ]
        s["per_seed_reward"] = [
            round(float(np.mean([r["reward"] for r in sub])), 4) for sub in seed_row_lists
        ]
        return s

    report = {
        "device": str(device),
        "n_train": len(train_recs),
        "n_dev": len(dev_recs),
        "n_test_heldout_axis170": len(test_recs),
        "test_rule_baselines": [
            summarize_rows(rule_test_rows[k], k)
            for k in ("rule_direct_switch", "rule_reuse", "rule_always_reobserve", "rule_handcoded_active")
        ],
        "test_neural_models_multiseed": [
            multi_seed_summary(k, agg_rows[k]) for k in ("mlp_sft", "mlp_sft_extra", "mlp_sft_grpo")
        ],
        "per_seed": per_seed,
    }
    out_path = OUT_DIR / "mlp_sft_grpo_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report["test_rule_baselines"] + report["test_neural_models_multiseed"], indent=2))


if __name__ == "__main__":
    main()
