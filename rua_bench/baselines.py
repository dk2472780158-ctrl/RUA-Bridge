"""Rule baselines and statistical evaluation (Wilson CI + paired bootstrap)."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .env import PolicyDecision, RUAObservation


def _rule_action(obs: RUAObservation) -> Tuple[str, str]:
    """Exact rule action from so101/sim/slip.py."""
    put_back = (obs.jaw_rad > 0.37) or (not obs.red_detected) or (obs.red_dy_px > 10.0)
    regrasp = (obs.red_dx_px > 12.0) and (not put_back)
    if regrasp:
        return "regrasp", "slip"
    if put_back:
        return "place_back", "held"
    return "redirect", "empty"


class ReusePolicy:
    """Baseline 1: Never reobserve; act immediately on first (possibly stale/corrupted) obs."""

    name = "rule_reuse"

    def __call__(
        self, obs1: RUAObservation, obs2: Optional[RUAObservation]
    ) -> PolicyDecision:
        active = obs2 if obs2 is not None else obs1
        action, state = _rule_action(active)
        return PolicyDecision(reobserve=False, action=action, predicted_state=state)


class AlwaysReobservePolicy:
    """Baseline 2: Always pay reobservation cost, then apply fixed rule."""

    name = "rule_always_reobserve"

    def __call__(
        self, obs1: RUAObservation, obs2: Optional[RUAObservation]
    ) -> PolicyDecision:
        if obs2 is None:
            return PolicyDecision(reobserve=True, action="redirect", predicted_state="uncertain")
        action, state = _rule_action(obs2)
        return PolicyDecision(reobserve=True, action=action, predicted_state=state)


class HandcodedActivePolicy:
    """Baseline 3: Hand-coded active rule from so101/sim/slip.py (`frame_age > 0.15 or not detected`)."""

    name = "rule_handcoded_active"

    def __call__(
        self, obs1: RUAObservation, obs2: Optional[RUAObservation]
    ) -> PolicyDecision:
        if obs2 is None:
            need = (obs1.frame_age_s > 0.15) or (not obs1.red_detected)
            action, state = _rule_action(obs1)
            return PolicyDecision(reobserve=need, action=action, predicted_state=state)
        action, state = _rule_action(obs2)
        return PolicyDecision(reobserve=True, action=action, predicted_state=state)


class DirectSwitchNoRecoveryPolicy:
    """Baseline 0: Naive direct prompt switch — never handles old red block."""

    name = "rule_direct_switch"

    def __call__(
        self, obs1: RUAObservation, obs2: Optional[RUAObservation]
    ) -> PolicyDecision:
        return PolicyDecision(reobserve=False, action="redirect", predicted_state="empty")


def wilson_ci(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def paired_bootstrap_diff(
    rows_a: List[Dict[str, Any]],
    rows_b: List[Dict[str, Any]],
    metric: str = "reward",
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap CI for mean(A - B) aligned by scenario_id."""
    map_a = {r["scenario_id"]: float(r[metric]) for r in rows_a}
    map_b = {r["scenario_id"]: float(r[metric]) for r in rows_b}
    common = sorted(set(map_a) & set(map_b))
    if not common:
        return {"n": 0, "diff_mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    diffs = np.array([map_a[k] - map_b[k] for k in common], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": len(common),
        "diff_mean": round(float(diffs.mean()), 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
    }


def summarize_rows(rows: List[Dict[str, Any]], policy_name: str = "") -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"policy": policy_name, "n": 0}
    succ = sum(1 for r in rows if r.get("success"))
    reobs = sum(1 for r in rows if r.get("reobserved"))
    drops = sum(1 for r in rows if r.get("high_release"))
    self_hits = sum(1 for r in rows if r.get("self_contact"))
    slips = [r for r in rows if r.get("initial_state") == "slip"]
    slip_succ = sum(1 for r in slips if r.get("success"))
    lo, hi = wilson_ci(succ, n)
    return {
        "policy": policy_name,
        "n": n,
        "success_count": succ,
        "success_rate": round(succ / n, 4),
        "wilson_95ci": [lo, hi],
        "slip_recovery": f"{slip_succ}/{len(slips)}" if slips else "0/0",
        "reobserve_rate": round(reobs / n, 4),
        "high_drop_rate": round(drops / n, 4),
        "self_contact_rate": round(self_hits / n, 4),
        "mean_duration_s": round(float(np.mean([r.get("duration_s", 0.0) for r in rows])), 3),
        "mean_reward": round(float(np.mean([r.get("reward", 0.0) for r in rows])), 4),
    }
