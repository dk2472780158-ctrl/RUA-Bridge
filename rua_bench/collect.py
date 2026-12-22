"""Collect paired trajectories, RGB observations, and rule baseline evaluations.

Supports parallel collection (`--workers N`) across CPU cores with headless EGL/CPU rendering.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mujoco as mj
import numpy as np
from PIL import Image

from .baselines import (
    AlwaysReobservePolicy,
    DirectSwitchNoRecoveryPolicy,
    HandcodedActivePolicy,
    ReusePolicy,
    paired_bootstrap_diff,
    summarize_rows,
)
from .env import PolicyDecision, RUAObservation, ScenarioSpec, build_layout, evaluate_policy
from .splits import build_splits


OUT_ROOT = Path(__file__).resolve().parent / "data"


def _save_jpg(arr: np.ndarray, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path, quality=88)
    return str(path.relative_to(OUT_ROOT))


def _fixed_policy(reobserve: bool, action: str):
    def fn(obs1: RUAObservation, obs2):
        return PolicyDecision(reobserve=reobserve, action=action)

    return fn


def _run_layout_chunk(
    args: Tuple[str, str, List[Dict[str, Any]], bool, bool]
) -> Tuple[Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]]]:
    split_name, layout_name, spec_dicts, save_images, run_counterfactuals = args
    policies = [
        DirectSwitchNoRecoveryPolicy(),
        ReusePolicy(),
        AlwaysReobservePolicy(),
        HandcodedActivePolicy(),
    ]
    baseline_rows: Dict[str, List[Dict[str, Any]]] = {p.name: [] for p in policies}
    dataset_records: List[Dict[str, Any]] = []

    b, _ = build_layout(layout_name)
    with mj.Renderer(b.m, 400, 600) as renderer:
        for sd in spec_dicts:
            spec = ScenarioSpec(
                scenario_id=sd["scenario_id"],
                split=sd["split"],
                layout=sd["layout"],
                goal=sd["goal"],
                case=sd["case"],
                offset_mm=(sd["offset_mm"][0], sd["offset_mm"][1]),
                fault=sd["fault"],
                exec_delay_s=sd["exec_delay_s"],
                slip_step=sd["slip_step"],
            )
            prefix_ref = None
            obs1_saved = None
            obs2_saved = None
            per_policy = {}

            for pol in policies:
                out = evaluate_policy(spec, pol, renderer=renderer, return_obs=True)
                res = out["result"]
                if out["prefix_qpos"] is not None:
                    if prefix_ref is None:
                        prefix_ref = out["prefix_qpos"]
                    else:
                        assert np.array_equal(prefix_ref, out["prefix_qpos"]), (
                            f"Paired prefix mismatch on {spec.scenario_id} / {pol.name}"
                        )
                if obs1_saved is None and out["obs1"] is not None:
                    obs1_saved = out["obs1"]
                if obs2_saved is None and out["obs2"] is not None:
                    obs2_saved = out["obs2"]
                res["policy"] = pol.name
                baseline_rows[pol.name].append(res)
                per_policy[pol.name] = res

            cf_table = {}
            if run_counterfactuals:
                for reobs in (False, True):
                    for act in ("redirect", "place_back", "regrasp"):
                        key = f"reobs{int(reobs)}_{act}"
                        r = evaluate_policy(
                            spec, _fixed_policy(reobs, act), renderer=renderer, return_obs=False
                        )
                        cf_table[key] = {
                            "success": bool(r.get("success")),
                            "reward": float(r.get("reward", 0.0)),
                            "high_release": bool(r.get("high_release", False)),
                            "self_contact": bool(r.get("self_contact", False)),
                            "duration_s": float(r.get("duration_s", 0.0)),
                            "initial_state": r.get("initial_state"),
                        }

            if cf_table:
                best_key = max(cf_table.keys(), key=lambda k: cf_table[k]["reward"])
                best_reobs = best_key.startswith("reobs1_")
                best_action = best_key.split("_", 1)[1]
                best_act_s1 = max(
                    ("redirect", "place_back", "regrasp"),
                    key=lambda a: cf_table[f"reobs0_{a}"]["reward"],
                )
                best_act_s2 = max(
                    ("redirect", "place_back", "regrasp"),
                    key=lambda a: cf_table[f"reobs1_{a}"]["reward"],
                )
            else:
                best_reobs, best_action, best_act_s1, best_act_s2 = (
                    False,
                    "redirect",
                    "redirect",
                    "redirect",
                )

            img_paths = {}
            if save_images and obs1_saved is not None:
                img_dir = OUT_ROOT / "images" / split_name / spec.scenario_id
                if obs1_saved.before_rgb is not None:
                    img_paths["before"] = _save_jpg(obs1_saved.before_rgb, img_dir / "before.jpg")
                if obs1_saved.obs_rgb is not None:
                    img_paths["obs1"] = _save_jpg(obs1_saved.obs_rgb, img_dir / "obs1.jpg")
                if obs2_saved is not None and obs2_saved.obs_rgb is not None:
                    img_paths["obs2"] = _save_jpg(obs2_saved.obs_rgb, img_dir / "obs2.jpg")

            rec = {
                "scenario": spec.to_dict(),
                "truth_state": per_policy["rule_always_reobserve"].get("initial_state"),
                "obs1_features": obs1_saved.feature_dict() if obs1_saved else None,
                "obs1_vec": obs1_saved.feature_vector() if obs1_saved else None,
                "obs2_features": obs2_saved.feature_dict() if obs2_saved else None,
                "obs2_vec": obs2_saved.feature_vector() if obs2_saved else None,
                "images": img_paths,
                "counterfactuals": cf_table,
                "optimal": {
                    "reobserve": best_reobs,
                    "action": best_action,
                    "best_action_no_reobs": best_act_s1,
                    "best_action_after_reobs": best_act_s2,
                    "best_reward": cf_table[f"reobs{int(best_reobs)}_{best_action}"]["reward"]
                    if cf_table
                    else None,
                },
                "baselines": {
                    k: {
                        "success": v.get("success"),
                        "reobserved": v.get("reobserved"),
                        "decision": v.get("decision"),
                        "reward": v.get("reward"),
                        "duration_s": v.get("duration_s"),
                    }
                    for k, v in per_policy.items()
                },
            }
            dataset_records.append(rec)

    return baseline_rows, dataset_records


def collect_split(
    split_name: str,
    save_images: bool = True,
    max_scenarios: int = 0,
    run_counterfactuals: bool = True,
    workers: int = 1,
) -> Dict[str, Any]:
    splits = build_splits()
    specs = splits[split_name]
    if max_scenarios > 0:
        specs = specs[:max_scenarios]

    by_layout: Dict[str, List[Dict[str, Any]]] = {}
    for s in specs:
        by_layout.setdefault(s.layout, []).append(s.to_dict())

    chunks = []
    chunk_size = max(1, (len(specs) + workers * 2 - 1) // max(1, workers * 2))
    for layout_name, sdicts in by_layout.items():
        for i in range(0, len(sdicts), chunk_size):
            chunks.append(
                (split_name, layout_name, sdicts[i : i + chunk_size], save_images, run_counterfactuals)
            )

    t0 = time.time()
    all_baseline_rows: Dict[str, List[Dict[str, Any]]] = {}
    all_records: List[Dict[str, Any]] = []

    if workers <= 1 or len(chunks) == 1:
        for idx, ch in enumerate(chunks, 1):
            b_rows, recs = _run_layout_chunk(ch)
            for k, v in b_rows.items():
                all_baseline_rows.setdefault(k, []).extend(v)
            all_records.extend(recs)
            print(
                f"[{split_name}] chunk {idx}/{len(chunks)} total={len(all_records)}/{len(specs)} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_layout_chunk, ch) for ch in chunks]
            for idx, fut in enumerate(as_completed(futs), 1):
                b_rows, recs = fut.result()
                for k, v in b_rows.items():
                    all_baseline_rows.setdefault(k, []).extend(v)
                all_records.extend(recs)
                print(
                    f"[{split_name}] chunk {idx}/{len(chunks)} total={len(all_records)}/{len(specs)} elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    # Restore deterministic scenario_id ordering
    all_records.sort(key=lambda r: r["scenario"]["scenario_id"])
    for k in all_baseline_rows:
        all_baseline_rows[k].sort(key=lambda r: r["scenario_id"])

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    jsonl_path = OUT_ROOT / f"{split_name}.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    policy_order = [
        "rule_direct_switch",
        "rule_reuse",
        "rule_always_reobserve",
        "rule_handcoded_active",
    ]
    summary = {
        "split": split_name,
        "n_scenarios": len(all_records),
        "elapsed_s": round(time.time() - t0, 2),
        "baselines": [
            summarize_rows(all_baseline_rows[k], k) for k in policy_order if k in all_baseline_rows
        ],
        "paired_diff_active_vs_always_reward": paired_bootstrap_diff(
            all_baseline_rows["rule_handcoded_active"],
            all_baseline_rows["rule_always_reobserve"],
            metric="reward",
        ),
        "paired_diff_active_vs_reuse_success": paired_bootstrap_diff(
            all_baseline_rows["rule_handcoded_active"],
            all_baseline_rows["rule_reuse"],
            metric="success",
        ),
    }
    if all_records and all_records[0]["counterfactuals"]:
        opt_rows = [
            {
                "scenario_id": r["scenario"]["scenario_id"],
                "success": r["counterfactuals"][
                    f"reobs{int(r['optimal']['reobserve'])}_{r['optimal']['action']}"
                ]["success"],
                "reobserved": r["optimal"]["reobserve"],
                "high_release": r["counterfactuals"][
                    f"reobs{int(r['optimal']['reobserve'])}_{r['optimal']['action']}"
                ]["high_release"],
                "self_contact": r["counterfactuals"][
                    f"reobs{int(r['optimal']['reobserve'])}_{r['optimal']['action']}"
                ]["self_contact"],
                "duration_s": r["counterfactuals"][
                    f"reobs{int(r['optimal']['reobserve'])}_{r['optimal']['action']}"
                ]["duration_s"],
                "reward": r["optimal"]["best_reward"],
                "initial_state": r["truth_state"],
            }
            for r in all_records
        ]
        summary["oracle_upperbound"] = summarize_rows(opt_rows, "oracle_upperbound")

    sum_path = OUT_ROOT / f"{split_name}_baseline_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--no-counterfactuals", action="store_true")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    for sp in args.splits:
        s = collect_split(
            sp,
            save_images=not args.no_images,
            max_scenarios=args.max,
            run_counterfactuals=not args.no_counterfactuals,
            workers=args.workers,
        )
        print(json.dumps(s, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
