"""Comfortable 120-second continuous passive trajectory recorder for Blue & Green blocks.

All 6 axes stay Torque Enable = 0. Move the SO-101 arm calmly by hand through:
  1. Blue block grasp pose (pause ~2s) -> lift -> white tray (pause ~2s)
  2. Green block grasp pose (pause ~2s) -> lift -> white tray (pause ~2s)
  3. Park back down.

Press Ctrl+C anytime to finish early — all frames and detected pauses are saved cleanly!
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from joints import FIELD, connect, sample
from torque_status import status


def detect_holds(rows: list[dict], min_hold_s: float = 1.0, max_spread: int = 12, min_gap_ticks: int = 40) -> list[dict]:
    """Find distinct stationary pauses (holds) in the recorded trajectory."""
    holds = []
    if not rows:
        return holds
    t0 = rows[0]["start_ms"]
    start = 0
    while start < len(rows):
        q0 = rows[start]["raw_ticks"]
        end = start
        while end + 1 < len(rows):
            qn = rows[end + 1]["raw_ticks"]
            if all(abs(a - b) <= max_spread for a, b in zip(q0[:5], qn[:5])):
                end += 1
            else:
                break
        dur_s = (rows[end]["start_ms"] - rows[start]["start_ms"]) / 1000.0
        if dur_s >= min_hold_s:
            med = [int(round(statistics.median(col))) for col in zip(*(r["raw_ticks"] for r in rows[start : end + 1]))]
            if not holds or max(abs(a - b) for a, b in zip(med[:5], holds[-1]["median_ticks"][:5])) >= min_gap_ticks:
                holds.append(
                    {
                        "hold_id": len(holds) + 1,
                        "start_s": round((rows[start]["start_ms"] - t0) / 1000.0, 2),
                        "end_s": round((rows[end]["start_ms"] - t0) / 1000.0, 2),
                        "duration_s": round(dur_s, 2),
                        "samples": end - start + 1,
                        "median_ticks": med,
                    }
                )
        start = end + 1
    return holds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=90.0, help="Recording duration (default 90s)")
    ap.add_argument("--hz", type=float, default=15.0)
    args = ap.parse_args()

    out_dir = FIELD / "teach-blue-green" / str(time.time_ns())
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "passive.jsonl"

    rows = []
    dt = 1.0 / args.hz
    with connect() as port, jsonl_path.open("w", encoding="utf-8") as f:
        tq = [status(port, i) for i in range(1, 7)]
        if tq != [0] * 6:
            raise RuntimeError(f"Expected Torque Enable all 0, got {tq}")
        print(f"=== 开始录制（共 {args.seconds:.0f} 秒，六轴已断力可自由手掰）===", flush=True)
        print("建议顺序：蓝块夹取位停2秒 -> 提起到白盒上停2秒 -> 绿块夹取位停2秒 -> 提起到白盒上停2秒 -> 放回停放位", flush=True)
        t_start = time.monotonic()
        last_print = -5.0
        try:
            while True:
                elapsed = time.monotonic() - t_start
                if elapsed >= args.seconds:
                    break
                s = sample(port)
                s["elapsed_s"] = round(elapsed, 3)
                rows.append(s)
                f.write(json.dumps(s) + "\n")
                if elapsed - last_print >= 5.0:
                    print(f"  t={elapsed:5.1f}s / {args.seconds:.0f}s  ticks={s['raw_ticks']}", flush=True)
                    last_print = elapsed
                rem = dt - ((time.monotonic() - t_start) - elapsed)
                if rem > 0:
                    time.sleep(rem)
        except KeyboardInterrupt:
            print("\n提前结束录制，正在保存...", flush=True)

    holds = detect_holds(rows)
    summary = {
        "out_dir": str(out_dir),
        "frames": len(rows),
        "duration_s": round(rows[-1]["elapsed_s"], 2) if rows else 0.0,
        "holds": holds,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"\n=== 录制完成！共 {len(rows)} 帧，检测到 {len(holds)} 个停顿点 ===", flush=True)
    for h in holds:
        print(f"  Hold #{h['hold_id']} ({h['start_s']}s-{h['end_s']}s, {h['duration_s']}s): {h['median_ticks']}", flush=True)
    print(f"Saved -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
