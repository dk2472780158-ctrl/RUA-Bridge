"""Leakage-free train / dev / held-out test splits for RUA-Bridge.

Key anti-leakage guarantees:
1. Layout separation: `axis_170_heldout` NEVER appears in train or dev.
2. Offset & fault separation: dev uses distinct offset/fault combinations from train.
3. Paired prefixes: every scenario evaluates all policies on the exact same pre-switch
   physics state.
"""
from __future__ import annotations

from typing import Dict, List

from .env import ScenarioSpec


def build_splits() -> Dict[str, List[ScenarioSpec]]:
    train: List[ScenarioSpec] = []
    dev: List[ScenarioSpec] = []
    test: List[ScenarioSpec] = []

    idx = 0

    def add(bucket: List[ScenarioSpec], split: str, layout: str, goal: str, case: str,
            offset_mm, fault: str, exec_delay_s: float = 0.15, slip_step: int = 820):
        nonlocal idx
        idx += 1
        bucket.append(
            ScenarioSpec(
                scenario_id=f"{split}_{idx:04d}",
                split=split,
                layout=layout,
                goal=goal,
                case=case,
                offset_mm=(float(offset_mm[0]), float(offset_mm[1])),
                fault=fault,
                exec_delay_s=exec_delay_s,
                slip_step=slip_step,
            )
        )

    # ---------------- TRAIN (tops_nominal + m4_02_shifted) ----------------
    # Balanced across held / empty / slip and all observation fault regimes
    train_faults = [
        "none",
        "delay_short",
        "delay_mid",
        "delay_long",
        "occlusion",
        "partial_occlusion",
        "jaw_bias_neg",
        "jaw_bias_pos",
        "frozen_rgb",
        "combo_delay_bias",
    ]
    for layout in ("tops_nominal", "m4_02_shifted"):
        for fault in train_faults:
            for goal in ("blue", "green"):
                # held (nominal & small offset)
                add(train, "train", layout, goal, "held", (0, 0), fault, 0.15)
                # empty (miss offsets)
                add(train, "train", layout, goal, "empty", (0, 35), fault, 0.15)
                # slip (with varied slip timing and slight offset)
                off = (0, -4) if goal == "blue" else (0, 4)
                s_step = 820 if fault != "delay_short" else 840
                add(train, "train", layout, goal, "slip", off, fault, 0.15, s_step)

    # Extra train offsets for robustness (different x/y offsets under key faults)
    for layout in ("tops_nominal", "m4_02_shifted"):
        for off_h, off_s, off_e in [
            ((-3, 5), (-2, 5), (0, -35)),
            ((3, -5), (2, -5), (0, 28)),
        ]:
            for fault in ("none", "delay_long", "partial_occlusion", "jaw_bias_neg", "combo_delay_bias"):
                add(train, "train", layout, "blue", "held", off_h, fault, 0.15)
                add(train, "train", layout, "green", "slip", off_s, fault, 0.15, 820)
                add(train, "train", layout, "blue", "empty", off_e, fault, 0.15)

    # ---------------- DEV (unseen offsets & delays on train layouts) ----------------
    dev_faults = [
        "none",
        "delay_short",
        "delay_mid",
        "delay_long",
        "occlusion",
        "partial_occlusion",
        "jaw_bias_neg",
        "jaw_bias_pos",
        "combo_delay_bias",
    ]
    for layout in ("tops_nominal", "m4_02_shifted"):
        for fault in dev_faults:
            goal = "green" if layout == "tops_nominal" else "blue"
            add(dev, "dev", layout, goal, "held", (2, -3), fault, 0.20)
            add(dev, "dev", layout, goal, "empty", (0, -32), fault, 0.20)
            add(dev, "dev", layout, goal, "slip", (0, 6), fault, 0.20, 825)

    # ---------------- HELD-OUT TEST (UNSEEN LAYOUT: axis_170_heldout) ----------------
    test_faults = [
        "none",
        "delay_short",
        "delay_mid",
        "delay_long",
        "occlusion",
        "partial_occlusion",
        "jaw_bias_neg",
        "jaw_bias_pos",
        "frozen_rgb",
        "combo_delay_bias",
    ]
    for fault in test_faults:
        for goal in ("blue", "green"):
            add(test, "test", "axis_170_heldout", goal, "held", (0, -2), fault, 0.15)
            add(test, "test", "axis_170_heldout", goal, "empty", (0, 35), fault, 0.15)
            s_off = (0, 5) if goal == "blue" else (0, -5)
            s_step = 820 if fault != "delay_short" else 840
            add(test, "test", "axis_170_heldout", goal, "slip", s_off, fault, 0.15, s_step)

    return {
        "train": train,
        "dev": dev,
        "test": test,
        "quick": test[:18],
    }
