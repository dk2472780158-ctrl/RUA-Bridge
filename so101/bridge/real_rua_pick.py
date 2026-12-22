"""Unified 3-Color SO-101 Real-Robot Pick & Mid-Execution RUA-Bridge Goal Switcher.

Supports:
  --mode pick --color red|blue|green
      Direct autonomous pick-and-place of any of the 3 blocks into the white tray.
  --mode rua-switch --goal blue|green [--policy-url http://127.0.0.1:18901]
      Full RUA-Bridge real-robot demo:
        1. Opens a persistent live camera stream from the Windows dual-camera bridge.
        2. Captures `before.jpg`, picks up RED block and lifts it to mid-air pause.
        3. Instantly grabs live `switch.jpg` + `jaw_ticks` (0ms camera wait!) and queries
           4090 Qwen3-VL-2B RUA server (`http://127.0.0.1:18901/decide`).
        4. Executes the VLM's JSON decision on real SO-101:
           - `place_back`: safely returns RED block to its origin, releases, then picks GOAL into white tray.
           - `redirect`: opens jaw and goes straight to pick GOAL into white tray.
"""
from __future__ import annotations

import argparse
import json
import select
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from joints import FIELD, connect
from real_red_pick import _pkt, _u16, _write_sram, clamp_pose, disable_all
from torque_status import status
import numpy as np
from PIL import Image

WP_FILE = FIELD / "real-waypoints.json"

# Calibrated 600x400 reference centroids from verified hands-free run (1797969488886094000)
REF_CENTROIDS = {
    "red":   (276.2, 219.3, -3.5),
    "blue":  (238.6, 138.3, -4.2),
    "green": (310.7, 359.2, -2.4),
}


def detect_block_centroids(jpg_path: Optional[Path]) -> Dict[str, Optional[Tuple[float, float]]]:
    if jpg_path is None or not Path(jpg_path).exists():
        return {}
    arr = np.asarray(Image.open(jpg_path).convert("RGB").resize((600, 400)))
    r, g, b = arr[:, :, 0].astype(int), arr[:, :, 1].astype(int), arr[:, :, 2].astype(int)
    masks = {
        "red":   (r > 130) & (r - g > 60) & (r - b > 60),
        "blue":  (b > 100) & (b - r > 45) & (b - g > 25),
        "green": (g > 90)  & (g - r > 30) & (g - b > 25),
    }
    out: Dict[str, Optional[Tuple[float, float]]] = {}
    for k, m in masks.items():
        ys, xs = np.nonzero(m)
        out[k] = (float(xs.mean()), float(ys.mean())) if len(xs) > 120 else None
    return out


def visual_adjust_wps(wps: Dict, before_jpg: Optional[Path]) -> Dict:
    """Closed-loop visual servoing: shift hover/at_block/lift to match live block pixel centroids."""
    import copy
    adj = copy.deepcopy(wps)
    cents = detect_block_centroids(before_jpg)
    for col, (rx, ry, ky) in REF_CENTROIDS.items():
        c = cents.get(col)
        if c is None:
            print(f"[vision] {col:5s}: NOT detected in before.jpg (using nominal pose)", flush=True)
            continue
        dx, dy = c[0] - rx, c[1] - ry
        # Track vertical (pan) cleanly; keep elbow height-coupled so gripper never lifts above blocks
        d_pan = int(max(-90, min(90, round(ky * 0.7 * dy))))
        d_elbow = int(max(-45, min(45, round(1.2 * dx))))
        d_shoulder = int(round(-0.45 * d_elbow))
        print(
            f"[vision] {col:5s}: live=({c[0]:.1f},{c[1]:.1f}) shift=({dx:+.1f},{dy:+.1f})px -> d_pan={d_pan:+d}, d_sh={d_shoulder:+d}, d_el={d_elbow:+d}",
            flush=True,
        )
        for key in ("hover", "at_block", "lift"):
            p = adj[col][key]
            adj[col][key] = [p[0] + d_pan, p[1] + d_shoulder, p[2] + d_elbow, p[3], p[4]]
    return adj


def load_wps() -> Dict:
    return json.loads(WP_FILE.read_text(encoding="utf-8"))


def read_pos_tolerant(port, sid: int) -> Tuple[int, int]:
    """Read 16-bit position from STS3215 with strict header+ID+checksum validation.

    Returns (ticks, status_byte). Does NOT crash mid-air on non-zero status flags
    like 0x20 (overload warning); logs and lets controller ease torque safely.
    """
    req = _pkt(sid, 2, bytes([56, 2]))
    for attempt in range(3):
        port.reset_input_buffer()
        port.write(req)
        buf = port.read(8)
        if len(buf) == 8 and buf[:4] == bytes([255, 255, sid, 4]) and (sum(buf[2:]) & 0xFF) == 255:
            err_flag = buf[4]
            val = int.from_bytes(buf[5:7], "little")
            return val, err_flag
        time.sleep(0.01)
    raise ValueError(f"Missing/corrupt response from ID {sid}: {buf.hex()}")


def read_all_ticks(port) -> List[int]:
    ticks = []
    for sid in range(1, 7):
        val, flag = read_pos_tolerant(port, sid)
        if flag != 0:
            print(f"  [warn] servo ID {sid} status flag=0x{flag:02x} (pos={val}); continuing safely", flush=True)
            if sid == 6 and (flag & 0x20):
                # Immediately ease gripper torque limit to clear strain
                try:
                    _write_sram(port, 6, 48, _u16(150))
                except Exception:
                    pass
        ticks.append(val)
    return ticks


def move_smooth_safe(
    port,
    target: List[int],
    duration_s: float = 2.2,
    hz: float = 25.0,
    label: str = "",
    stop_check: Optional[Callable[[], Optional[str]]] = None,
) -> List[int]:
    start = read_all_ticks(port)
    dest = clamp_pose(target)
    steps = max(1, int(round(duration_s * hz)))
    dt = duration_s / steps
    print(f"  -> [{label}] {start} => {dest} ({duration_s:.1f}s)", flush=True)
    for k in range(1, steps + 1):
        if stop_check is not None and stop_check() is not None:
            print(f"  [INTERRUPT] mid-trajectory stop during [{label}] at step {k}/{steps}!", flush=True)
            break
        t0 = time.monotonic()
        u = k / steps
        s = u * u * (3.0 - 2.0 * u)
        cmd = [int(round(a + (b - a) * s)) for a, b in zip(start, dest)]
        for idx, sid in enumerate(range(1, 7)):
            try:
                _write_sram(port, sid, 42, _u16(cmd[idx]))
            except IOError:
                pass
        rem = dt - (time.monotonic() - t0)
        if rem > 0:
            time.sleep(rem)
    time.sleep(0.25)
    arrived = read_all_ticks(port)
    err = [d - a for d, a in zip(dest, arrived)]
    print(f"     arrived={arrived} err={err}", flush=True)
    return arrived


class KeyboardInterruptWatcher:
    """Non-blocking background listener: press 'b' (blue) or 'g' (green) + Enter anytime."""

    def __init__(self):
        self.triggered_goal: Optional[str] = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        print("\n>>> [INTERACTIVE] Type 'b' (Blue) or 'g' (Green) + Enter at ANY time to trigger live RUA switch! <<<", flush=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set() and self.triggered_goal is None:
            r, _, _ = select.select([sys.stdin], [], [], 0.1)
            if r:
                line = sys.stdin.readline().strip().lower()
                if line.startswith("b"):
                    self.triggered_goal = "blue"
                elif line.startswith("g"):
                    self.triggered_goal = "green"

    def check(self) -> Optional[str]:
        return self.triggered_goal

    def stop(self):
        self._stop.set()


class LiveFixedCamera:
    """Background persistent Windows fixed-camera stream for zero-latency snapshots & demo recording."""

    def __init__(self, duration_s: int = 90, record: bool = True):
        self.duration_s = duration_s
        self.record = record
        self._lock = threading.Lock()
        self._latest_raw: Optional[bytes] = None
        self._latest_ts: float = 0.0
        self._t_start: float = 0.0
        self._phase: str = "INIT"
        self._decision_line: str = ""
        self._recorded: List[Tuple[float, bytes, str, str]] = []
        self._proc = None
        self._thread: Optional[threading.Thread] = None

    def set_hud(self, phase: str, decision_line: Optional[str] = None):
        with self._lock:
            self._phase = phase
            if decision_line is not None:
                self._decision_line = decision_line

    def start(self, wait_s: float = 4.5) -> bool:
        try:
            from preview import receive, start as cam_start

            self._t_start = time.monotonic()
            self._proc = cam_start(self.duration_s)

            def on_frame(role, ts, now, img, raw):
                if role == "fixed":
                    with self._lock:
                        self._latest_raw = raw
                        self._latest_ts = now
                        if self.record:
                            self._recorded.append((now - self._t_start, raw, self._phase, self._decision_line))

            def runner():
                try:
                    receive(self._proc, on_frame)
                except Exception:
                    pass

            self._thread = threading.Thread(target=runner, daemon=True)
            self._thread.start()
            t0 = time.monotonic()
            while time.monotonic() - t0 < wait_s:
                with self._lock:
                    if self._latest_raw is not None:
                        return True
                time.sleep(0.05)
        except Exception as exc:
            print(f"[warn] live camera start failed ({exc})", flush=True)
        return False

    def save_recording(self, out_dir: Path) -> Tuple[int, Path]:
        with self._lock:
            frames = list(self._recorded)
        fdir = out_dir / "frames"
        fdir.mkdir(parents=True, exist_ok=True)
        meta = []
        for idx, (t_rel, raw, phase, dec) in enumerate(frames):
            fname = f"{idx:04d}.jpg"
            (fdir / fname).write_bytes(raw)
            meta.append({"idx": idx, "t": round(t_rel, 3), "file": fname, "phase": phase, "decision": dec})
        meta_path = out_dir / "timeline.json"
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        return len(frames), meta_path

    def snapshot(self, out_path: Path) -> Tuple[Optional[Path], float]:
        with self._lock:
            raw = self._latest_raw
            ts = self._latest_ts
        if raw is not None:
            out_path.write_bytes(raw)
            return out_path, max(0.0, time.monotonic() - ts)
        cands = sorted((FIELD / "intent").glob("*/blue.jpg"), key=lambda p: p.stat().st_mtime)
        return (cands[-1] if cands else None), 1.0

    def stop(self):
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except Exception:
                pass


def pick_seq(wps: Dict, color: str, sc: float = 1.0, from_lifted: bool = False) -> List[Tuple[str, List[int], float]]:
    c = wps[color]
    j_open = wps["jaw_open"] if color == "red" else max(wps["jaw_open"], 2820)
    j_grasp = wps["jaw_grasp"]
    seq: List[Tuple[str, List[int], float]] = []
    if not from_lifted:
        seq.append(("ready_lift", wps["ready_lift"] + [j_open], 2.8 * sc))
    seq.extend([
        (f"hover_{color}", c["hover"] + [j_open], 2.2 * sc),
        (f"at_{color}_open", c["at_block"] + [j_open], 2.0 * sc),
        (f"at_{color}_grip", c["at_block"] + [j_grasp], 2.0 * sc),
        (f"lift_{color}", c["lift"] + [j_grasp], 1.5 * sc),
        (f"carry_{color}", c["carry_mid"] + [j_grasp], 1.5 * sc),
        (f"tray_{color}", c["above_tray"] + [j_grasp], 1.5 * sc),
        (f"release_{color}", c["above_tray"] + [j_open], 1.6 * sc),
        ("retreat", [c["above_tray"][0], 1650, 2520, 2650, wps["ready_lift"][4], j_open], 1.8 * sc),
    ])
    return seq


def enable_all_tolerant(port, speed: int = 520, arm_torque: int = 600, jaw_torque: int = 200) -> List[int]:
    """Read current ticks tolerantly, sync goal=current, set smooth limits, then enable."""
    cur = read_all_ticks(port)
    for idx, sid in enumerate(range(1, 7)):
        goal = clamp_pose(cur)[idx]
        t_lim = jaw_torque if sid == 6 else arm_torque
        _write_sram(port, sid, 41, bytes([18]))
        _write_sram(port, sid, 46, _u16(speed))
        _write_sram(port, sid, 48, _u16(t_lim))
        _write_sram(port, sid, 42, _u16(goal))
    for sid in range(1, 7):
        _write_sram(port, sid, 40, b"\x01")
    time.sleep(0.1)
    return read_all_ticks(port)


def place_back_red_seq(wps: Dict, sc: float = 1.0, hold_jaw: Optional[int] = None) -> List[Tuple[str, List[int], float]]:
    r = wps["red"]
    j_open = wps["jaw_open"]
    j_hold = hold_jaw if hold_jaw is not None else wps["jaw_grasp"]
    return [
        ("return_red_down", r["at_block"] + [j_hold], 1.3 * sc),
        ("release_red_origin", r["at_block"] + [j_open], 1.2 * sc),
        ("lift_clear_red", r["hover"] + [j_open], 1.2 * sc),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dry-run", "pick", "rua-switch", "rua-interactive"], default="dry-run")
    ap.add_argument("--color", choices=["red", "blue", "green"], default="blue")
    ap.add_argument("--goal", choices=["blue", "green"], default="blue")
    ap.add_argument("--policy-url", default="http://127.0.0.1:18901")
    ap.add_argument("--speed-scale", type=float, default=1.0)
    ap.add_argument("--simulate-stale", action="store_true", help="Inject stale Stage-1 obs to demo active reobserve -> Stage 2")
    args = ap.parse_args()

    wps = load_wps()
    j_open = wps["jaw_open"]
    j_grasp = wps["jaw_grasp"]
    sc = args.speed_scale

    if args.mode == "dry-run":
        with connect() as port:
            print("Connected SO-101 | live=", read_all_ticks(port), "torque=", [status(port, i) for i in range(1, 7)])
        for col in ("red", "blue", "green"):
            print(f"\n=== {col.upper()} WAYPOINTS ===")
            for name, tgt, dur in pick_seq(wps, col, sc):
                ok = clamp_pose(tgt) == tgt
                print(f"  {name:16s} {tgt}  in_limits={ok}")
        return

    cam: Optional[LiveFixedCamera] = None
    with connect() as port:
        port.timeout = 0.12
        log: Dict = {"mode": args.mode, "start_ticks": read_all_ticks(port), "steps": []}
        try:
            if args.mode == "pick":
                enable_all_tolerant(port, jaw_torque=200)
                seq = pick_seq(wps, args.color, sc) + [("park_safe", wps["park_safe"] + [2450], 2.8 * sc)]
                for label, target, dur in seq:
                    arrived = move_smooth_safe(port, target, duration_s=dur, label=label)
                    log["steps"].append({"label": label, "target": clamp_pose(target), "arrived": arrived})

            elif args.mode in ("rua-switch", "rua-interactive"):
                from rua_train.policy_client import query_policy

                snap_dir = FIELD / "rua-live" / str(time.time_ns())
                snap_dir.mkdir(parents=True, exist_ok=True)
                cam = LiveFixedCamera(duration_s=100, record=True)
                cam.set_hud("STAGE 1: PICK RED BLOCK")
                live_ok = cam.start(wait_s=6.0)
                print(f"[camera] persistent fixed stream live={live_ok}", flush=True)
                if not live_ok:
                    raise RuntimeError("Windows camera stream (192.168.0.195) unavailable — aborting safely before moving arm")
                before_jpg, before_age = cam.snapshot(snap_dir / "before.jpg")
                wps = visual_adjust_wps(wps, before_jpg)

                kb: Optional[KeyboardInterruptWatcher] = None
                if args.mode == "rua-interactive":
                    kb = KeyboardInterruptWatcher()
                    kb.start()

                enable_all_tolerant(port, jaw_torque=200)
                r = wps["red"]
                if args.mode == "rua-switch":
                    prefix = [
                        ("ready_lift", wps["ready_lift"] + [j_open], 2.6 * sc),
                        ("hover_red", r["hover"] + [j_open], 2.0 * sc),
                        ("at_red_open", r["at_block"] + [j_open], 1.8 * sc),
                        ("at_red_grip", r["at_block"] + [j_grasp], 2.0 * sc),
                        ("lift_red", r["lift"] + [j_grasp], 1.5 * sc),
                    ]
                else:
                    # Full Red pick-and-place trajectory, interruptible at ANY step via keyboard 'b'/'g'!
                    prefix = pick_seq(wps, "red", sc)

                interrupted_goal: Optional[str] = None
                for label, target, dur in prefix:
                    cam.set_hud(f"PICK RED | {label}")
                    arrived = move_smooth_safe(
                        port,
                        target,
                        duration_s=dur,
                        label=label,
                        stop_check=(kb.check if kb is not None else None),
                    )
                    log["steps"].append({"label": label, "target": clamp_pose(target), "arrived": arrived})
                    if kb is not None and kb.check() is not None:
                        interrupted_goal = kb.check()
                        break

                if kb is not None:
                    kb.stop()

                if args.mode == "rua-interactive" and interrupted_goal is None:
                    # User never interrupted — finish parking cleanly
                    arrived = move_smooth_safe(port, wps["park_safe"] + [2450], duration_s=2.8 * sc, label="park_safe")
                    log["steps"].append({"label": "park_safe", "target": clamp_pose(wps["park_safe"] + [2450]), "arrived": arrived})
                    n_rec, meta_path = cam.save_recording(snap_dir)
                    log["recorded_frames"] = n_rec
                    log["timeline_json"] = str(meta_path)
                else:
                    active_goal = interrupted_goal or args.goal
                    # Soft-hold gripper during VLM inference (low torque + tiny elastic offset -> zero overload!)
                    live_now = read_all_ticks(port)
                    jaw_ticks = live_now[5]
                    soft_hold = max(j_grasp, jaw_ticks - 8)
                    try:
                        _write_sram(port, 6, 48, _u16(150))
                        _write_sram(port, 6, 42, _u16(soft_hold))
                    except IOError:
                        pass

                    cam.set_hud(f"INTERRUPT -> SWITCH GOAL: {active_goal.upper()} | Querying 4090 Qwen3-VL-2B...")
                    time.sleep(0.25)
                    if args.simulate_stale:
                        switch_jpg = before_jpg
                        switch_age = 1.85
                    else:
                        switch_jpg, switch_age = cam.snapshot(snap_dir / "switch.jpg")
                    print(
                        f"\n=== [RUA STAGE-1 SWITCH -> {active_goal.upper()}] querying 4090 Qwen3-VL-2B "
                        f"(jaw_ticks={jaw_ticks}, soft_hold={soft_hold}, frame_age={switch_age:.3f}s) ===",
                        flush=True,
                    )
                    decision = query_policy(
                        before_jpg,
                        switch_jpg,
                        active_goal,
                        {"frame_age_s": round(switch_age, 3), "jaw_ticks": jaw_ticks},
                        stage=1,
                        url=args.policy_url,
                    )
                    print("VLM STAGE-1 DECISION:", json.dumps(decision, ensure_ascii=False), flush=True)
                    log["rua_decision_stage1"] = decision
                    log["rua_decision"] = decision
                    log["before_jpg"] = str(before_jpg)
                    log["switch_jpg"] = str(switch_jpg)

                    dec_hud = (
                        f"S1 4090 Qwen3-VL-2B ({decision.get('latency_ms', 0):.0f}ms): "
                        f"state={decision.get('state_est')} | reobs={decision.get('reobserve')} | action={decision.get('action')}"
                    )

                    # Active Re-observation Loop (Stage 1 -> Stage 2) when VLM requests reobserve=True!
                    if decision.get("reobserve", False):
                        cam.set_hud("ACTIVE REOBSERVE TRIGGERED -> Capturing fresh Stage-2 frame...", dec_hud)
                        print("=== [RUA ACTIVE REOBSERVE] holding steady 0.8s & capturing fresh Stage-2 frame ===", flush=True)
                        time.sleep(0.8)
                        reobs_jpg, reobs_age = cam.snapshot(snap_dir / "reobs.jpg")
                        live_s2 = read_all_ticks(port)
                        decision2 = query_policy(
                            before_jpg,
                            reobs_jpg,
                            active_goal,
                            {"frame_age_s": round(reobs_age, 3), "jaw_ticks": live_s2[5]},
                            stage=2,
                            url=args.policy_url,
                        )
                        print("VLM STAGE-2 DECISION:", json.dumps(decision2, ensure_ascii=False), flush=True)
                        log["rua_decision_stage2"] = decision2
                        log["rua_decision"] = decision2
                        log["reobs_jpg"] = str(reobs_jpg)
                        decision = decision2
                        dec_hud = (
                            f"S1->REOBS->S2 4090 Qwen3-VL-2B ({decision2.get('latency_ms', 0):.0f}ms): "
                            f"state={decision2.get('state_est')} | action={decision2.get('action')}"
                        )

                    cam.set_hud(f"EXECUTING: {str(decision.get('action')).upper()} -> {active_goal.upper()}", dec_hud)

                    # Restore normal grip torque before tail sequence
                    try:
                        _write_sram(port, 6, 48, _u16(200))
                    except IOError:
                        pass

                    action = decision.get("action", "place_back")
                    if not decision.get("format_valid", False):
                        action = "place_back"

                    tail: List[Tuple[str, List[int], float]] = []
                    if action in ("place_back", "regrasp"):
                        tail.extend(place_back_red_seq(wps, sc, hold_jaw=soft_hold))
                    else:
                        tail.append(("open_before_redirect", [live_now[0], min(1880, live_now[1]), live_now[2], live_now[3], live_now[4], j_open], 1.0 * sc))
                    tail.extend(pick_seq(wps, active_goal, sc, from_lifted=True))
                    tail.append(("park_safe", wps["park_safe"] + [2450], 2.8 * sc))

                    for label, target, dur in tail:
                        cam.set_hud(f"SWITCH -> {active_goal.upper()} | {label}", dec_hud)
                        arrived = move_smooth_safe(port, target, duration_s=dur, label=label)
                        log["steps"].append({"label": label, "target": clamp_pose(target), "arrived": arrived})

                    n_rec, meta_path = cam.save_recording(snap_dir)
                    log["recorded_frames"] = n_rec
                    log["timeline_json"] = str(meta_path)
                    print(f"[video] saved {n_rec} live frames -> {snap_dir / 'frames'}", flush=True)

        except KeyboardInterrupt:
            print("\n[ABORT] KeyboardInterrupt — disabling torque!", flush=True)
            log["aborted"] = True
        finally:
            if cam is not None:
                cam.stop()
            flags = disable_all(port)
            try:
                log["end_ticks"] = read_all_ticks(port)
            except Exception:
                log["end_ticks"] = []
            log["torque_after"] = flags
            print(f"Torque disabled: {flags}, final ticks={log['end_ticks']}", flush=True)

        out = FIELD / f"real-rua-{args.mode}-{time.time_ns()}.json"
        out.write_text(json.dumps(log, indent=2, ensure_ascii=False) + "\n")
        print(f"Saved log -> {out}", flush=True)


if __name__ == "__main__":
    main()
