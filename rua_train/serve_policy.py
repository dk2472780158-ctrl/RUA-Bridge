"""Unified RUA-Bridge Policy HTTP Server (runs on 4090 serving Qwen3-VL-2B LoRA/GRPO).

Exposes POST /decide accepting:
  {
    "stage": 1 or 2,
    "goal": "blue" | "green",
    "before_jpg_b64": "...",
    "current_jpg_b64": "...",
    "telemetry": {
      "frame_age_s": float, "jaw_rad": float, "arm_qvel_norm": float,
      "red_detected": bool, "red_visible_px": int, "red_area_ratio": float,
      "red_dx_px": float, "red_dy_px": float, "exec_delay_s": float
    }
  }
Returns strict RUA decision JSON:
  {"state_est": "held|empty|slip|uncertain", "reobserve": bool, "action": "redirect|place_back|regrasp",
   "format_valid": bool, "latency_ms": float, "raw_text": str, "model": str}
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from .vlm_grpo.prompts import parse_vlm_json
from .vlm_grpo.train_vlm_sft import generate_one


def decode_b64_img(b64_str: str, size=(336, 224)) -> Image.Image:
    raw = base64.b64decode(b64_str)
    return Image.open(io.BytesIO(raw)).convert("RGB").resize(size, Image.Resampling.BILINEAR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument(
        "--adapter-dir",
        type=Path,
        default=Path("rua_train/vlm_grpo/outputs_clean/qwen3vl_statecot_rurl_v2_strong"),
    )
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18901)
    args = ap.parse_args()

    print(f"Loading base={args.model_id} adapter={args.adapter_dir}...", flush=True)
    processor = AutoProcessor.from_pretrained(args.adapter_dir if args.adapter_dir.exists() else args.model_id)
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )
    if args.adapter_dir.exists():
        model = PeftModel.from_pretrained(base, args.adapter_dir)
        model_label = f"{args.model_id}+{args.adapter_dir.name}"
    else:
        model = base
        model_label = f"{args.model_id}(frozen)"
    model.eval()
    print(f"RUA Policy Server ready on http://{args.host}:{args.port} ({model_label})", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ok", "model": model_label})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/decide":
                self._send(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            t0 = time.monotonic()
            stage = int(req.get("stage", 1))
            goal = str(req.get("goal", "blue"))
            tel = req.get("telemetry", {})
            jaw_rad = tel.get("jaw_rad")
            if jaw_rad is None and tel.get("jaw_ticks") is not None:
                # Calibrated Sim2Real linear map from measured real SO-101 gripper:
                #   empty closed air (~2328 ticks) -> 0.05 rad
                #   held 40mm cube   (~2415 ticks) -> 0.40 rad
                jaw_rad = max(0.0, min(0.85, 0.05 + (float(tel["jaw_ticks"]) - 2328.0) * (0.35 / 87.0)))
            if jaw_rad is None:
                self._send(
                    200,
                    {
                        "skipped": True,
                        "reason": "missing_jaw_state",
                        "format_valid": False,
                        "model": model_label,
                        "motion_allowed": False,
                    },
                )
                return
            feats = {
                "frame_age_s": float(tel.get("frame_age_s", 0.0)),
                "jaw_rad": float(jaw_rad),
                "arm_qvel_norm": float(tel.get("arm_qvel_norm", 0.0)),
                "red_detected": 1.0 if tel.get("red_detected", True) else 0.0,
                "red_visible_px": float(tel.get("red_visible_px", 1500)),
                "red_area_ratio": float(tel.get("red_area_ratio", 1.0)),
                "red_dx_px": float(tel.get("red_dx_px", 0.0)),
                "red_dy_px": float(tel.get("red_dy_px", 0.0)),
                "exec_delay_s": float(tel.get("exec_delay_s", 0.15)),
            }
            ib = decode_b64_img(req["before_jpg_b64"])
            ic = decode_b64_img(req["current_jpg_b64"])
            raw_txt = generate_one(model, processor, stage, goal, feats, ib, ic)
            parsed, ok = parse_vlm_json(raw_txt, stage=stage)
            if not ok or parsed is None:
                parsed = {"state_est": "uncertain", "reobserve": True, "action": "place_back"}
            self._send(
                200,
                {
                    **parsed,
                    "format_valid": ok,
                    "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    "raw_text": raw_txt,
                    "model": model_label,
                    "motion_allowed": False,  # Safety gate stays owned by Module 1 (Codex)
                },
            )

        def log_message(self, fmt, *a):
            pass

    HTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
