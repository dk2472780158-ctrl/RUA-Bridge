"""Unified RUA-Bridge Policy Client for BOTH MuJoCo sim and Codex's real SO-101 camera bridge.

Can be imported directly by `so101/bridge/intent_demo.py` or run from CLI on any saved real-camera
snapshot folder (`so101/field/intent/<ts>/`).

Example:
  python -m rua_train.policy_client --url http://127.0.0.1:18901 \
      --before so101/field/intent/<ts>/red.jpg \
      --current so101/field/intent/<ts>/blue.jpg \
      --goal blue --jaw-rad 0.35 --frame-age 0.06
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
from PIL import Image


def _to_jpg_b64(img: Union[Path, str, Image.Image, np.ndarray]) -> str:
    if isinstance(img, (str, Path)):
        im = Image.open(img).convert("RGB")
    elif isinstance(img, np.ndarray):
        im = Image.fromarray(img).convert("RGB")
    elif isinstance(img, Image.Image):
        im = img.convert("RGB")
    else:
        raise TypeError(f"Unsupported image type: {type(img)}")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_red_telemetry(before_img: Image.Image, cur_img: Image.Image) -> Dict[str, Any]:
    """Canonical 600x400 reference frame: dx = before_x - cur_x, dy = before_y - cur_y (+dy = upward)."""
    def red_mask(im: Image.Image):
        arr = np.asarray(im.convert("RGB").resize((600, 400), Image.Resampling.BILINEAR))
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        m = (r > 120) & (g < 75) & (b < 75)
        y, x = np.nonzero(m)
        if len(x) < 60:
            return None, int(len(x))
        return np.array([float(x.mean()), float(y.mean())]), int(len(x))

    c0, n0 = red_mask(before_img)
    c1, n1 = red_mask(cur_img)
    if c0 is None or c1 is None:
        return {
            "red_detected": c1 is not None,
            "red_visible_px": n1,
            "red_area_ratio": round(n1 / max(1, n0), 4),
            "red_dx_px": 0.0,
            "red_dy_px": 0.0,
        }
    diff = c0 - c1
    return {
        "red_detected": True,
        "red_visible_px": n1,
        "red_area_ratio": round(n1 / max(1, n0), 4),
        "red_dx_px": round(float(diff[0]), 2),
        "red_dy_px": round(float(diff[1]), 2),
    }


def query_policy(
    before_rgb: Union[Path, str, Image.Image, np.ndarray],
    current_rgb: Union[Path, str, Image.Image, np.ndarray],
    goal: str,
    telemetry: Optional[Dict[str, Any]] = None,
    *,
    stage: int = 1,
    url: str = "http://127.0.0.1:18901",
    timeout: float = 15.0,
) -> Dict[str, Any]:
    """Query the 4090 Qwen3-VL-2B RUA policy server and return strict JSON decision."""
    tel = dict(telemetry or {})
    if "red_visible_px" not in tel:
        ib = Image.open(before_rgb) if isinstance(before_rgb, (str, Path)) else (
            Image.fromarray(before_rgb) if isinstance(before_rgb, np.ndarray) else before_rgb
        )
        ic = Image.open(current_rgb) if isinstance(current_rgb, (str, Path)) else (
            Image.fromarray(current_rgb) if isinstance(current_rgb, np.ndarray) else current_rgb
        )
        tel.update(_extract_red_telemetry(ib, ic))

    payload = {
        "stage": stage,
        "goal": goal,
        "before_jpg_b64": _to_jpg_b64(before_rgb),
        "current_jpg_b64": _to_jpg_b64(current_rgb),
        "telemetry": tel,
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/decide",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18901")
    ap.add_argument("--before", type=Path, required=True)
    ap.add_argument("--current", type=Path, required=True)
    ap.add_argument("--goal", choices=["blue", "green"], default="blue")
    ap.add_argument("--jaw-rad", type=float, default=0.35)
    ap.add_argument("--frame-age", type=float, default=0.06)
    ap.add_argument("--stage", type=int, default=1)
    args = ap.parse_args()

    res = query_policy(
        args.before,
        args.current,
        args.goal,
        {"jaw_rad": args.jaw_rad, "frame_age_s": args.frame_age},
        stage=args.stage,
        url=args.url,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
