"""Direct, smooth, safe STS3215 controller for SO-101 real red-block pick-and-place.

Uses the operator's own physically taught waypoints from `field/teach-red/1797965495681873000`.
Safety invariants:
  1. Never writes EEPROM (only SRAM: Torque Enable 40, Accel 41, Goal Pos 42, Goal Speed 46, Torque Limit 48).
  2. Before enabling torque, syncs Goal_Position = live Present_Position (zero startup jump).
  3. All targets clamped strictly inside measured hardware limits.
  4. Smooth 25 Hz linear interpolation with gentle speed & gripper torque limit.
  5. Always parks down gently before turning Torque Enable = 0 (or immediately disables on Ctrl+C).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

from joints import FIELD, connect, sample
from torque_status import status

# Measured physical servo limits from field/so101-calibration-v1.json (with small safety margin)
LIMITS = [
    (790, 3370),   # ID 1 shoulder_pan
    (770, 3120),   # ID 2 shoulder_lift
    (1010, 3200),  # ID 3 elbow_flex
    (855, 3170),   # ID 4 wrist_flex
    (240, 4010),   # ID 5 wrist_roll
    (2065, 3460),  # ID 6 gripper (closed ~2093, open ~3100)
]

# Gripper open / firm-grasp ticks for 40 mm red block (measured solid contact = 2314 ticks)
JAW_OPEN = 2940
JAW_GRASP = 2300  # ~14 ticks squeeze past 2314 contact: firm hold without overload (0x20)

# Physically verified waypoints from operator's own teach-red/1797965495681873000
WAYPOINTS: Dict[str, List[int]] = {
    "ready_lift":  [2094, 1520, 2720, 2505, 2178, JAW_OPEN],
    "hover_red":   [2092, 1850, 2435, 2822, 2178, JAW_OPEN],
    "at_red_open": [2092, 2035, 2394, 2826, 2179, JAW_OPEN],
    "at_red_grip": [2092, 2035, 2394, 2826, 2179, JAW_GRASP],
    "lift_red":    [2094, 1820, 2374, 2826, 2179, JAW_GRASP],
    "carry_mid":   [2080, 1980, 2186, 2826, 2179, JAW_GRASP],
    "above_tray":  [2045, 2160, 1966, 2826, 2178, JAW_GRASP],
    "release":     [2045, 2160, 1966, 2826, 2178, JAW_OPEN],
    "retreat":     [2050, 1650, 2520, 2650, 2178, JAW_OPEN],
    "park_safe":   [2094, 960, 3120, 2747, 2178, 2450],
}


def _pkt(sid: int, op: int, payload: bytes) -> bytes:
    body = bytes([sid, len(payload) + 2, op]) + payload
    return b"\xff\xff" + body + bytes([~sum(body) & 255])


def _write_sram(port, sid: int, addr: int, data: bytes) -> None:
    if sid not in range(1, 7) or (addr, len(data)) not in {(40, 1), (41, 1), (42, 2), (46, 2), (48, 2)}:
        raise ValueError(f"Disallowed write: sid={sid} addr={addr} len={len(data)}")
    req = _pkt(sid, 3, bytes([addr]) + data)
    port.reset_input_buffer()
    if port.write(req) != len(req):
        raise IOError(f"Short write to ID {sid}")
    reply = port.read(6)
    if len(reply) != 6 or reply[:4] != bytes([255, 255, sid, 2]) or sum(reply[2:]) % 256 != 255:
        raise IOError(f"Bad ack from ID {sid} addr={addr}: {reply.hex()}")


def _u16(val: int) -> bytes:
    return int(val).to_bytes(2, "little")


def clamp_pose(ticks: List[int]) -> List[int]:
    out = []
    for i, (v, (lo, hi)) in enumerate(zip(ticks, LIMITS)):
        out.append(max(lo, min(hi, int(round(v)))))
    return out


def disable_all(port) -> List[int]:
    for sid in range(1, 7):
        for _ in range(3):
            try:
                _write_sram(port, sid, 40, b"\x00")
                break
            except Exception:
                time.sleep(0.02)
    return [status(port, i) for i in range(1, 7)]


def enable_all_safely(port, speed: int = 480, arm_torque: int = 600, jaw_torque: int = 320) -> List[int]:
    """Read current ticks, sync goal=current, set smooth speed/torque limits, then enable."""
    cur = sample(port)["raw_ticks"]
    for idx, sid in enumerate(range(1, 7)):
        goal = clamp_pose(cur)[idx]
        t_lim = jaw_torque if sid == 6 else arm_torque
        _write_sram(port, sid, 41, bytes([15]))        # gentle acceleration
        _write_sram(port, sid, 46, _u16(speed))        # slow speed (~21 deg/s)
        _write_sram(port, sid, 48, _u16(t_lim))        # torque limit
        _write_sram(port, sid, 42, _u16(goal))         # goal = current (zero jump!)
    for sid in range(1, 7):
        _write_sram(port, sid, 40, b"\x01")
    time.sleep(0.1)
    return sample(port)["raw_ticks"]


def move_smooth(
    port,
    target: List[int],
    duration_s: float = 2.2,
    hz: float = 25.0,
    label: str = "",
) -> List[int]:
    start = sample(port)["raw_ticks"]
    dest = clamp_pose(target)
    steps = max(1, int(round(duration_s * hz)))
    dt = duration_s / steps
    print(f"  -> [{label}] {start} => {dest} ({duration_s:.1f}s)", flush=True)
    for k in range(1, steps + 1):
        t0 = time.monotonic()
        u = k / steps
        # Smooth cubic ease-in-out
        s = u * u * (3.0 - 2.0 * u)
        cmd = [int(round(a + (b - a) * s)) for a, b in zip(start, dest)]
        for idx, sid in enumerate(range(1, 7)):
            _write_sram(port, sid, 42, _u16(cmd[idx]))
        rem = dt - (time.monotonic() - t0)
        if rem > 0:
            time.sleep(rem)
    time.sleep(0.25)
    after = sample(port)["raw_ticks"]
    err = [b - a for a, b in zip(after, dest)]
    print(f"     arrived={after} err={err}", flush=True)
    return after


def run_sequence(port, seq: List[Tuple[str, List[int], float]], *, hold_end_s: float = 0.0) -> Dict:
    log = {"start_ticks": sample(port)["raw_ticks"], "steps": []}
    try:
        cur = enable_all_safely(port)
        log["enabled_ticks"] = cur
        for label, target, dur in seq:
            arrived = move_smooth(port, target, duration_s=dur, label=label)
            log["steps"].append({"label": label, "target": clamp_pose(target), "arrived": arrived})
        if hold_end_s > 0:
            time.sleep(hold_end_s)
    except KeyboardInterrupt:
        print("\n[ABORT] KeyboardInterrupt — disabling torque immediately!", flush=True)
        log["aborted"] = True
    finally:
        flags = disable_all(port)
        log["end_ticks"] = sample(port)["raw_ticks"]
        log["torque_after"] = flags
        print(f"Torque disabled: {flags}, final ticks={log['end_ticks']}", flush=True)
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["dry-run", "lift", "pick"], default="dry-run")
    ap.add_argument("--jaw-open", type=int, default=JAW_OPEN)
    ap.add_argument("--jaw-grasp", type=int, default=JAW_GRASP)
    ap.add_argument("--speed-scale", type=float, default=1.0, help=">1 slower, <1 faster")
    args = ap.parse_args()

    # Allow runtime jaw tuning
    wps = {k: list(v) for k, v in WAYPOINTS.items()}
    for k in ("ready_lift", "hover_red", "at_red_open", "release", "retreat"):
        wps[k][5] = args.jaw_open
    for k in ("at_red_grip", "lift_red", "carry_mid", "above_tray"):
        wps[k][5] = args.jaw_grasp

    with connect() as port:
        port.timeout = 0.12
        live = sample(port)["raw_ticks"]
        tq = [status(port, i) for i in range(1, 7)]
        print(f"Connected SO-101 | live={live} | torque_enable={tq}", flush=True)

        if args.step == "dry-run":
            print("\n=== DRY-RUN CHECK (NO MOTOR WRITES) ===")
            for k, v in wps.items():
                clamped = clamp_pose(v)
                ok = clamped == v
                print(f"  {k:12s}: {v}  in_limits={ok}")
            return

        sc = args.speed_scale
        if args.step == "lift":
            seq = [
                ("ready_lift", wps["ready_lift"], 2.5 * sc),
                ("jaw_test_close", wps["ready_lift"][:5] + [args.jaw_grasp], 1.2 * sc),
                ("jaw_test_open", wps["ready_lift"][:5] + [args.jaw_open], 1.2 * sc),
                ("park_safe", wps["park_safe"], 2.5 * sc),
            ]
        else:  # pick
            seq = [
                ("ready_lift", wps["ready_lift"], 3.0 * sc),
                ("hover_red", wps["hover_red"], 2.2 * sc),
                ("at_red_open", wps["at_red_open"], 2.0 * sc),
                ("at_red_grip", wps["at_red_grip"], 2.2 * sc),
                ("lift_red", wps["lift_red"], 1.5 * sc),
                ("carry_mid", wps["carry_mid"], 1.4 * sc),
                ("above_tray", wps["above_tray"], 1.5 * sc),
                ("release", wps["release"], 1.8 * sc),
                ("retreat", wps["retreat"], 2.0 * sc),
                ("park_safe", wps["park_safe"], 3.0 * sc),
            ]

        log = run_sequence(port, seq)
        out = FIELD / f"real-red-{args.step}-{time.time_ns()}.json"
        out.write_text(json.dumps(log, indent=2) + "\n")
        print(f"Saved run log -> {out}", flush=True)


if __name__ == "__main__":
    main()
