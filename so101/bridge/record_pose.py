"""Fast 0.3s passive pose recorder for SO-101 real waypoints (blue / green / red / tray).

Reads 10 samples while Torque Enable = 0, verifies all axes are in limits, and saves
the median pose to field/real-waypoints.json.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from joints import FIELD, connect, sample
from real_red_pick import JAW_GRASP, JAW_OPEN, WAYPOINTS, clamp_pose
from torque_status import status

WP_FILE = FIELD / "real-waypoints.json"


def load_store() -> dict:
    if WP_FILE.exists():
        return json.loads(WP_FILE.read_text(encoding="utf-8"))
    return {
        "jaw_open": JAW_OPEN,
        "jaw_grasp": JAW_GRASP,
        "red": {
            "at_block": WAYPOINTS["at_red_open"][:5],
            "hover": WAYPOINTS["hover_red"][:5],
            "lift": WAYPOINTS["lift_red"][:5],
        },
        "above_tray": WAYPOINTS["above_tray"][:5],
        "ready_lift": WAYPOINTS["ready_lift"][:5],
        "park_safe": WAYPOINTS["park_safe"][:5],
    }


def make_block_entry(at_ticks_5: list[int]) -> dict:
    # Candidate offsets only. These poses have not been physically verified.
    s1, s2, s3, s4, s5 = at_ticks_5
    hover = clamp_pose([s1, s2 - 190, s3 + 45, s4, s5, JAW_OPEN])[:5]
    lift = clamp_pose([s1, s2 - 220, s3 - 15, s4, s5, JAW_GRASP])[:5]
    return {"at_block": at_ticks_5, "hover": hover, "lift": lift}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", choices=["red", "blue", "green", "above_tray"], required=True)
    args = ap.parse_args()

    with connect() as port:
        tq = [status(port, i) for i in range(1, 7)]
        if tq != [0] * 6:
            raise RuntimeError(f"Expected Torque Enable all 0, got {tq}")
        samples = []
        for _ in range(42):
            if any(status(port,i) for i in range(1,7)):
                raise RuntimeError("使能变化，已停止")
            samples.append(sample(port)["raw_ticks"])
            samples = samples[-10:]
            if len(samples)==10 and all(max(col)-min(col)<=10 for col in list(zip(*samples))[:5]):
                break
            time.sleep(0.03)

    med = [int(round(statistics.median(col))) for col in zip(*samples)]
    if any(max(col)-min(col)>10 for col in list(zip(*samples))[:5]):
        raise ValueError("姿态未停稳，未保存")
    clamped = clamp_pose(med)
    if med != clamped:
        raise ValueError("读数超出控制器范围，未保存")
    store = load_store()
    if args.name == "above_tray":
        store["above_tray"] = clamped[:5]
    else:
        store[args.name] = make_block_entry(clamped[:5])
    if args.name in ("blue","green"):
        if max(abs(x-y) for x,y in zip(store["park_safe"],med[:5]))<100:
            raise ValueError("仍在停放位置，未保存")
        store[args.name]["derived_unverified"] = ["hover","lift"]
    tmp = WP_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(store, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(WP_FILE)
    print(f"Recorded [{args.name}] median={med} -> saved to {WP_FILE}")
    print(json.dumps(store[args.name], indent=2))


if __name__ == "__main__":
    main()
