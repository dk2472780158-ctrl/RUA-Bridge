"""One-shot millimeter-accurate waypoint snapper for SO-101 (torque stays OFF).

Usage:
  1. Place the unpowered gripper cleanly around the target block (deep down, centered).
  2. Run: python snap_block.py --color blue   (or green / red)
  Updates `at_block`, `hover` (straight above), and `lift` in real-waypoints.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from joints import FIELD, connect
from real_rua_pick import read_all_ticks

WP_FILE = FIELD / "real-waypoints.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--color", choices=["red", "blue", "green"], required=True)
    args = ap.parse_args()

    with connect() as port:
        ticks = read_all_ticks(port)
    arm5 = ticks[:5]
    # Pure vertical hover/lift straight above at_block (lower ID2 = lift up cleanly)
    hover = [arm5[0], max(1300, arm5[1] - 240), arm5[2] + 15, arm5[3], arm5[4]]
    lift = [arm5[0], max(1300, arm5[1] - 280), arm5[2] + 10, arm5[3], arm5[4]]

    wps = json.loads(WP_FILE.read_text(encoding="utf-8"))
    old = wps[args.color]["at_block"]
    wps[args.color]["at_block"] = arm5
    wps[args.color]["hover"] = hover
    wps[args.color]["lift"] = lift
    WP_FILE.write_text(json.dumps(wps, indent=2, ensure_ascii=False) + "\n")
    print(f"Updated {args.color.upper()} in {WP_FILE.name}:")
    print(f"  old at_block = {old}")
    print(f"  new at_block = {arm5}  (live jaw={ticks[5]})")
    print(f"  new hover    = {hover}")
    print(f"  new lift     = {lift}")


if __name__ == "__main__":
    main()
