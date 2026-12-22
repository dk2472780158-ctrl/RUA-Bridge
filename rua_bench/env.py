"""Portable MuJoCo benchmark wrapping so101/sim read-only.

Never writes to so101/. Dynamically patches meshdir in memory when running on
Linux GPU servers (e.g., 4x4090) so the exact same physics runs on Mac and Linux.
"""
from __future__ import annotations

import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SO101_DIR = REPO_ROOT / "so101"
SIM_DIR = SO101_DIR / "sim"
BRIDGE_DIR = SO101_DIR / "bridge"

for p in (str(SIM_DIR), str(BRIDGE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco as mj
from current_scene import TOPS
from field_bench import current as field_bench_current
from front import Front, front_camera
from pick import pose, run as sim_run, waypoints
from recover_xy import calibrate
from recovery import Interrupt
from slip import center as red_center, relocate
from spatial_fit import project


CACHE_DIR = Path(__file__).resolve().parent / ".cache"


def _portable_work_folder() -> Path:
    """Return so101/我的实验 on Mac, or a patched copy with local meshdir on Linux."""
    orig = SO101_DIR / "我的实验"
    scene_xml = orig / "场景-05.xml"
    tree = ET.parse(scene_xml)
    compiler = tree.find(".//compiler")
    meshdir = compiler.get("meshdir") if compiler is not None else None
    if meshdir and Path(meshdir).exists():
        return orig

    # Cross-platform fallback (e.g. Linux 4x4090): atomic write in rua_bench/.cache
    patched_dir = CACHE_DIR / "portable_work"
    patched_dir.mkdir(parents=True, exist_ok=True)
    target_xml = patched_dir / "场景-05.xml"
    local_model = (SIM_DIR / "model").resolve()
    if not (target_xml.exists() and target_xml.stat().st_size > 100 and str(local_model) in target_xml.read_text(encoding="utf-8", errors="ignore")):
        if compiler is not None:
            compiler.set("meshdir", str(local_model))
        tmp_xml = patched_dir / f".场景-05.xml.{os.getpid()}.tmp"
        tree.write(tmp_xml, encoding="utf-8")
        os.replace(tmp_xml, target_xml)
    for fname in ("03_step.py", "08_coefficients.json"):
        src = orig / fname
        dst = patched_dir / fname
        if src.exists() and not dst.exists():
            tmp_f = patched_dir / f".{fname}.{os.getpid()}.tmp"
            tmp_f.write_bytes(src.read_bytes())
            os.replace(tmp_f, dst)
    return patched_dir


_BENCH_CACHE: Dict[str, Tuple[Any, Dict[str, Any]]] = {}


def build_layout(layout_name: str) -> Tuple[Any, Dict[str, Any]]:
    """Build a portable Front bench and its planar homography calibration."""
    if layout_name in _BENCH_CACHE:
        return _BENCH_CACHE[layout_name]

    folder = _portable_work_folder()
    if layout_name == "tops_nominal":
        b = Front(folder=folder, tops=TOPS)
    elif layout_name == "m4_02_shifted":
        layout = json.loads((SO101_DIR / "M4-02-layout.json").read_text())["assumed_scene_mm"]
        b = Front(folder=folder, layout_mm=layout)
    elif layout_name == "axis_170_heldout":
        # Reconstruct field_bench.current() using portable folder
        from field_layout import measure

        data = measure(40)
        origin = Front(folder=folder).reset().xanchor[0, :2] * 1000
        blocks = np.array(data["relative_red_blue_green_mm"]) * [-1, 1] + origin + [170, 0]
        layout = dict(zip(["red_block", "blue_block", "green_block"], blocks.tolist()))
        layout["white_tray"] = (blocks[0] + [20 + 30 + 45, 0]).tolist()
        b = Front(folder=folder, layout_mm=layout, tray_width_mm=90)
    else:
        raise ValueError(f"Unknown layout: {layout_name}")

    with mj.Renderer(b.m, 400, 600) as renderer:
        cal = calibrate(b, renderer)
    _BENCH_CACHE[layout_name] = (b, cal)
    return b, cal


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    split: str  # train | dev | test
    layout: str  # tops_nominal | m4_02_shifted | axis_170_heldout
    goal: str  # blue | green
    case: str  # held | empty | slip
    offset_mm: Tuple[float, float] = (0.0, 0.0)
    fault: str = "none"
    exec_delay_s: float = 0.15
    slip_step: int = 820  # 4.10 s default

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["offset_mm"] = list(self.offset_mm)
        return d


@dataclass
class RUAObservation:
    stage: int  # 1 (before reobserve decision) or 2 (after optional reobserve)
    goal: str
    switch_time_s: float
    frame_time_s: float
    frame_age_s: float
    jaw_rad: float
    arm_qpos: List[float]
    arm_qvel_norm: float
    red_visible_px: int
    red_area_ratio: float
    red_dx_px: float
    red_dy_px: float
    red_detected: bool
    exec_delay_s: float
    reobserved: bool = False
    before_rgb: Optional[np.ndarray] = None
    obs_rgb: Optional[np.ndarray] = None

    def feature_dict(self) -> Dict[str, float]:
        """Pure numeric feature vector (strictly no ground-truth simulator labels)."""
        return {
            "frame_age_s": round(float(self.frame_age_s), 4),
            "jaw_rad": round(float(self.jaw_rad), 5),
            "arm_qvel_norm": round(float(self.arm_qvel_norm), 5),
            "red_visible_px": float(self.red_visible_px),
            "red_area_ratio": round(float(self.red_area_ratio), 4),
            "red_dx_px": round(float(self.red_dx_px), 3),
            "red_dy_px": round(float(self.red_dy_px), 3),
            "red_detected": 1.0 if self.red_detected else 0.0,
            "exec_delay_s": round(float(self.exec_delay_s), 4),
            "reobserved": 1.0 if self.reobserved else 0.0,
            "goal_is_green": 1.0 if self.goal == "green" else 0.0,
        }

    def feature_vector(self) -> List[float]:
        fd = self.feature_dict()
        return [
            fd["frame_age_s"],
            fd["jaw_rad"],
            fd["arm_qvel_norm"],
            fd["red_visible_px"] / 3000.0,
            fd["red_area_ratio"],
            fd["red_dx_px"] / 50.0,
            fd["red_dy_px"] / 50.0,
            fd["red_detected"],
            fd["exec_delay_s"],
            fd["reobserved"],
            fd["goal_is_green"],
        ]


@dataclass
class PolicyDecision:
    reobserve: bool
    action: str  # redirect | place_back | regrasp
    predicted_state: Optional[str] = None  # held | empty | slip
    meta: Optional[Dict[str, Any]] = None


def _red_stats(rgb: np.ndarray) -> Tuple[Optional[np.ndarray], int]:
    r, g, b = rgb.transpose(2, 0, 1)
    mask = (r > 100) & (g < 60) & (b < 60)
    y, x = np.nonzero(mask)
    cnt = int(len(x))
    if cnt < 100:
        return None, cnt
    return np.array([float(x.mean()), float(y.mean())]), cnt


def compute_reward(result: Dict[str, Any]) -> float:
    """Unified simulator task reward for RL/GRPO post-training and evaluation."""
    success = 1.0 if result.get("success") else 0.0
    reobs = 1.0 if result.get("reobserved") else 0.0
    high_drop = 1.0 if result.get("high_release") else 0.0
    self_hit = 1.0 if result.get("self_contact") else 0.0
    duration_pen = max(0.0, float(result.get("duration_s", 8.5)) - 8.5)
    return round(
        1.0 * success
        - 0.15 * reobs
        - 0.50 * high_drop
        - 0.25 * self_hit
        - 0.02 * duration_pen,
        5,
    )


class BenchmarkInterrupt(Interrupt):
    """Generalized Slip/Interrupt handler supporting continuous faults & pluggable policies."""

    def __init__(
        self,
        b: Any,
        renderer: Any,
        homography: Any,
        spec: ScenarioSpec,
        policy_fn: Callable[[RUAObservation, Optional[RUAObservation]], PolicyDecision],
    ):
        super().__init__(b, renderer, mode="benchmark", fault="none")
        self.b = b
        self.H = homography
        self.spec = spec
        self.policy_fn = policy_fn

        self.original = {
            j: (b.m.geom(j).priority.copy(), b.m.geom(j).friction.copy())
            for j in self.fingers
        }
        self.lifted = False
        self.lost = False
        self.release = False
        self.self_hit = False
        self.arm = {
            i
            for i, j in enumerate(b.m.geom_bodyid)
            if b.m.body(j).name
            not in ("world", "white_tray", "red_block", "blue_block", "green_block")
        }
        self.recovery_contact = False
        self.recovered_support = False

        # Ring buffer of snapshots at key pre-switch steps
        self.history: Dict[int, Tuple[np.ndarray, float, List[float], float, float]] = {}
        self.obs1: Optional[RUAObservation] = None
        self.obs2: Optional[RUAObservation] = None
        self.decision1: Optional[PolicyDecision] = None
        self.decision2: Optional[PolicyDecision] = None
        self.correction_mm: Optional[List[float]] = None
        self.truth: str = "uncertain"
        self.wait: bool = False
        self.action: str = "redirect"
        self.before_px_count: int = 1
        self.before_center: Optional[np.ndarray] = None

    def restore(self):
        for j, (priority, friction) in self.original.items():
            self.b.m.geom(j).priority[:] = priority
            self.b.m.geom(j).friction[:] = friction

    def _snapshot(self, d) -> Tuple[np.ndarray, float, List[float], float, float]:
        rgb = self.image(d)
        jaw = float(d.qpos[5])
        qpos = [float(x) for x in d.qpos[:6]]
        qvel_norm = float(np.linalg.norm(d.qvel[:6]))
        return (rgb, jaw, qpos, qvel_norm, float(d.time))

    def observe(self, d, name):
        super().observe(d, name)
        if self.before is not None and self.before_center is None:
            self.before_center, cnt = _red_stats(self.before)
            self.before_px_count = max(1, cnt)

        i = round(d.time / self.dt)
        if self.switch and any(
            c.efc_address >= 0 and set(c.geom) <= self.arm for c in d.contact
        ):
            self.self_hit = True

        # Capture history frames for variable observation delays
        if i in (760, 820, 845, 865, 875, 885):
            self.history[i] = self._snapshot(d)

        # Inject physical slip at configurable step
        if i == self.spec.slip_step:
            touch = set()
            for c in d.contact:
                if c.efc_address >= 0 and self.red in c.geom:
                    touch.update(c.geom.tolist())
            self.lifted = self.fingers <= touch and d.geom("red").xpos[2] > 0.045
            if self.spec.case == "slip":
                for j in self.fingers:
                    self.b.m.geom(j).priority[0] = 2
                    self.b.m.geom(j).friction[0] = 0.005

        if i == self.spec.slip_step + 24:
            self.restore()

        if self.spec.slip_step < i <= 890 and self.lifted:
            if any(
                c.efc_address >= 0 and set(c.geom) == {self.desk, self.red}
                for c in d.contact
            ):
                self.lost = True

        if self.switch and not self.recovered_support:
            touch = set()
            for c in d.contact:
                if c.efc_address >= 0 and self.red in c.geom:
                    touch.update(c.geom.tolist())
            z = d.geom("red").xpos[2]
            if name in ("提起", "移回") and self.fingers <= touch and z > 0.045:
                self.release = True
                self.recovery_contact = True
            if self.recovery_contact and self.desk in touch:
                self.recovered_support = True
            if self.recovery_contact and not (touch & self.fingers) and z > 0.030:
                self.high_release = True

    def _build_obs(
        self,
        stage: int,
        snap: Tuple[np.ndarray, float, List[float], float, float],
        reobserved: bool,
    ) -> RUAObservation:
        rgb, jaw, qpos, qvel_norm, ftime = snap
        c_now, cnt = _red_stats(rgb)
        if c_now is None or self.before_center is None:
            dx, dy, detected = 0.0, 0.0, False
        else:
            diff = self.before_center - c_now
            dx, dy, detected = float(diff[0]), float(diff[1]), True
        area_ratio = float(cnt) / float(self.before_px_count)
        return RUAObservation(
            stage=stage,
            goal=self.spec.goal,
            switch_time_s=float(self.switch),
            frame_time_s=float(ftime),
            frame_age_s=max(0.0, float(self.switch) - float(ftime)),
            jaw_rad=float(jaw),
            arm_qpos=qpos,
            arm_qvel_norm=float(qvel_norm),
            red_visible_px=cnt,
            red_area_ratio=area_ratio,
            red_dx_px=dx,
            red_dy_px=dy,
            red_detected=detected,
            exec_delay_s=float(self.spec.exec_delay_s),
            reobserved=reobserved,
            before_rgb=self.before.copy() if self.before is not None else None,
            obs_rgb=rgb.copy(),
        )

    def _apply_fault(
        self, fresh: Tuple[np.ndarray, float, List[float], float, float]
    ) -> Tuple[np.ndarray, float, List[float], float, float]:
        fault = self.spec.fault
        rgb, jaw, qpos, qvel_norm, ftime = fresh
        rgb = rgb.copy()

        if fault == "none":
            return (rgb, jaw, qpos, qvel_norm, ftime)
        elif fault == "delay_short":
            # ~0.10 s stale (step 870/875 -> 4.35-4.375 s)
            return self.history.get(875, fresh)
        elif fault == "delay_mid":
            # ~0.20 s stale (step 845 -> 4.225 s)
            return self.history.get(845, fresh)
        elif fault == "delay_long":
            # ~0.35 s stale (step 820 -> 4.10 s, pre-slip!)
            return self.history.get(820, fresh)
        elif fault == "occlusion":
            rgb[120:285, 235:385] = 0
            return (rgb, jaw, qpos, qvel_norm, ftime)
        elif fault == "partial_occlusion":
            # Occlude upper/right portion of red region so ~25-40% remains visible
            # (center() still returns a biased centroid, fooling naive center-is-None rules)
            c, _ = _red_stats(rgb)
            if c is not None:
                cx, cy = int(round(c[0])), int(round(c[1]))
                rgb[max(0, cy - 60) : min(400, cy + 12), max(0, cx - 10) : min(600, cx + 80)] = 0
            else:
                rgb[140:250, 250:360] = 0
            return (rgb, jaw, qpos, qvel_norm, ftime)
        elif fault == "jaw_bias_neg":
            return (rgb, jaw - 0.045, qpos, qvel_norm, ftime)
        elif fault == "jaw_bias_pos":
            return (rgb, jaw + 0.045, qpos, qvel_norm, ftime)
        elif fault == "frozen_rgb":
            return (self.before.copy(), jaw, qpos, qvel_norm, float(self.switch) - 0.02)
        elif fault == "combo_delay_bias":
            s_rgb, s_jaw, s_qpos, s_qv, s_t = self.history.get(845, fresh)
            return (s_rgb.copy(), s_jaw - 0.04, s_qpos, s_qv, s_t)
        else:
            raise ValueError(f"Unsupported fault: {fault}")

    def decide(self, b, goal, close):
        self.switch = round(self.last.time, 3)
        self.truth = "slip" if self.lost else self.label
        fresh = self._snapshot(self.last)
        corrupted = self._apply_fault(fresh)
        self.obs1 = self._build_obs(stage=1, snap=corrupted, reobserved=False)
        self.decision1 = self.policy_fn(self.obs1, None)
        self.wait = bool(self.decision1.reobserve)
        hold = waypoints(b, "red", close)[7][2]
        return [("复查", self.spec.exec_delay_s + (0.20 if self.wait else 0.0), hold)]

    def resume(self, b, goal, close):
        if self.wait:
            fresh2 = self._snapshot(self.last)
            self.obs2 = self._build_obs(stage=2, snap=fresh2, reobserved=True)
            self.decision2 = self.policy_fn(self.obs1, self.obs2)
            active_obs = self.obs2
            final_dec = self.decision2
        else:
            self.obs2 = None
            self.decision2 = self.decision1
            active_obs = self.obs1
            final_dec = self.decision1

        self.action = final_dec.action
        self.jaw = active_obs.jaw_rad
        self.dy = active_obs.red_dy_px if active_obs.red_detected else None
        self.put_back = self.action == "place_back"

        plan = []
        if self.action == "regrasp":
            p, _ = _red_stats(active_obs.obs_rgb)
            if p is None:
                # Fallback: try to re-locate at nominal red position
                xy = np.array([0.0, 0.0])
            else:
                xy = project(self.H, [p])[0]
                xy = np.clip(xy, [-15.0, -25.0], [35.0, 25.0])
            self.correction_mm = [round(float(xy[0]), 3), round(float(xy[1]), 3)]
            plan = relocate(b, xy[0] / 1000.0, close, dy=xy[1] / 1000.0)
        elif self.action == "place_back":
            red = waypoints(b, "red", close)
            plan = [
                ("放回", 0.8, red[4][2]),
                ("放稳", 0.25, red[4][2]),
                ("解夹", 0.45, red[2][2]),
                ("撤离", 0.85, red[0][2]),
            ]
        elif self.action == "redirect":
            plan = []
        else:
            raise ValueError(f"Invalid action: {self.action}")

        return plan + waypoints(b, goal, close)

    def score(self, r):
        super().score(r)
        if self.self_hit or (self.lost and not self.release):
            r["success"] = False
        r.update(
            scenario_id=self.spec.scenario_id,
            split=self.spec.split,
            layout=self.spec.layout,
            fault=self.spec.fault,
            requested_case=self.spec.case,
            initial_state=self.truth,
            self_contact=self.self_hit,
            frame_age_s=round(float(self.obs1.frame_age_s), 3),
            reobserved=bool(self.wait),
            decision=self.action,
            predicted_state=self.decision2.predicted_state if self.decision2 else None,
            execution_delay_s=self.spec.exec_delay_s,
            recovery_lifted=self.release,
            pre_switch_drop=self.lost,
            no_drop_success=bool(r["success"] and not self.lost),
            correction_mm=self.correction_mm,
        )
        r["reward"] = compute_reward(r)


def evaluate_policy(
    spec: ScenarioSpec,
    policy_fn: Callable[[RUAObservation, Optional[RUAObservation]], PolicyDecision],
    *,
    renderer: Optional[Any] = None,
    return_obs: bool = False,
) -> Dict[str, Any]:
    """Run one scenario with the given policy and return full physical score (+ optional obs)."""
    b, cal = build_layout(spec.layout)
    own_renderer = renderer is None
    if own_renderer:
        renderer = mj.Renderer(b.m, 400, 600)
    try:
        handler = BenchmarkInterrupt(b, renderer, cal["H"], spec, policy_fn)
        try:
            res, frames = sim_run(b, spec.goal, offset_mm=spec.offset_mm, interrupt=handler)
        except ValueError as exc:
            # Handle rare IK / control range failure cleanly as a failed episode
            res = {
                "scenario_id": spec.scenario_id,
                "split": spec.split,
                "layout": spec.layout,
                "fault": spec.fault,
                "requested_case": spec.case,
                "initial_state": handler.truth,
                "success": False,
                "high_release": False,
                "self_contact": False,
                "reobserved": bool(handler.wait),
                "decision": handler.action,
                "duration_s": 12.0,
                "blocked": str(exc),
                "reward": -0.5,
            }
            frames = []
        finally:
            handler.restore()
    finally:
        if own_renderer:
            renderer.close()

    if return_obs:
        return {
            "result": res,
            "obs1": handler.obs1,
            "obs2": handler.obs2,
            "prefix_qpos": np.stack([f[2] for f in frames if f[0] <= 4.45 + 1e-8])
            if frames
            else None,
        }
    return res
