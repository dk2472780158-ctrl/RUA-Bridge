"""Multimodal prompt builder and strict JSON action parser for Qwen-VL RUA policies."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional, Tuple

SYSTEM_PROMPT = (
    "You are RUA-Bridge, an embodied robotic manipulation reasoning agent controlling an SO-101 arm. "
    "The robot originally attempted to pick up the RED block and lift it, and just received a mid-execution "
    "instruction change to switch to a NEW target block while safely returning the RED block to its start area.\n"
    "You are given two camera images: Image 1 (before grasp) and Image 2 (current/delayed observation), "
    "plus telemetry (frame_age_s, jaw_rad, red pixel stats). Never assume the command succeeded: the red block "
    "may be HELD in the gripper, EMPTY (missed grasp, still on desk), or SLIPPED onto the desk.\n"
    "Output ONLY one valid JSON object with keys:\n"
    '{"state_est": "held|empty|slip|uncertain", "reobserve": true|false, "action": "redirect|place_back|regrasp"}\n'
    "Rules:\n"
    "- Set reobserve=true ONLY if the observation is stale/occluded/ambiguous enough that acting now risks dropping or mis-grasping.\n"
    "- action='place_back' if red block is held in the gripper.\n"
    "- action='regrasp' if red block slipped after lift and moved away on the desk.\n"
    "- action='redirect' if grasp was empty and red block is untouched at its origin."
)

STAGE2_SYSTEM_PROMPT = (
    "You are RUA-Bridge Stage 2 (fresh unoccluded observation after reobservation). "
    "Given Image 1 (before grasp), Image 2 (fresh current view), and updated telemetry, "
    "output ONLY one valid JSON object:\n"
    '{"state_est": "held|empty|slip", "action": "redirect|place_back|regrasp"}'
)

VALID_ACTIONS = {"redirect", "place_back", "regrasp"}
VALID_STATES = {"held", "empty", "slip", "uncertain"}


def build_user_text(stage: int, goal: str, feats: Dict[str, Any]) -> str:
    return (
        f"Stage: {stage} ({'initial decision' if stage == 1 else 'fresh reobserved frame'})\n"
        f"New target block: {goal}\n"
        f"Telemetry:\n"
        f"- frame_age_s: {feats['frame_age_s']:.3f}\n"
        f"- jaw_rad: {feats['jaw_rad']:.4f}\n"
        f"- arm_qvel_norm: {feats['arm_qvel_norm']:.4f}\n"
        f"- red_detected: {bool(feats['red_detected'] > 0.5)}\n"
        f"- red_visible_px: {int(feats['red_visible_px'])}\n"
        f"- red_area_ratio: {feats['red_area_ratio']:.3f}\n"
        f"- red_dx_px: {feats['red_dx_px']:.2f}\n"
        f"- red_dy_px: {feats['red_dy_px']:.2f}\n"
        f"- exec_delay_s: {feats['exec_delay_s']:.2f}\n"
        f"Return JSON only."
    )


def build_target_json(stage: int, state_est: str, reobserve: bool, action: str) -> str:
    if stage == 1:
        return json.dumps(
            {"state_est": state_est, "reobserve": bool(reobserve), "action": action},
            ensure_ascii=False,
        )
    return json.dumps({"state_est": state_est, "action": action}, ensure_ascii=False)


def parse_vlm_json(text: str, stage: int = 1) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Extract and validate JSON response. Returns (parsed_dict_or_None, format_valid)."""
    m = re.search(r"\{[^{}]*\}", text, flags=re.DOTALL)
    if not m:
        return None, False
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None, False
    if not isinstance(obj, dict):
        return None, False

    action = obj.get("action")
    if action not in VALID_ACTIONS:
        return None, False

    state = obj.get("state_est", "uncertain")
    if state not in VALID_STATES:
        state = "uncertain"

    if stage == 1:
        reobs = obj.get("reobserve")
        if not isinstance(reobs, bool):
            return None, False
        return {"state_est": state, "reobserve": reobs, "action": action}, True

    return {"state_est": state, "reobserve": True, "action": action}, True
