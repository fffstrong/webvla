"""Shared unified 212-D state / 192-D action constants and Web-VLA prompt formatter."""
from __future__ import annotations

from typing import Sequence
import numpy as np

DEFAULT_ROBOT_ID = "single_arm_7dof_2camera"
DEFAULT_ACTION_EXPERT_ID = 2
NUM_ACTION_EXPERTS = 7
ACTION_SLOTS = np.asarray([102, 103, 104, 105, 106, 107, 108, 128])
STATE_SLOTS = np.asarray([102, 103, 104, 105, 106, 107, 108, 134])


def instruction_prompt(
    instruction: str,
    robot_id: str = DEFAULT_ROBOT_ID,
    fps: float = 15.0,
    camera_views: Sequence[str] | None = None,
) -> str:
    text = str(instruction or "").strip()
    if text.startswith("Robot: ") or text.startswith("Embodiment: "):
        return text
    views = list(camera_views) if camera_views else ["head", "wrist"]
    views_str = ", ".join(str(v).strip() for v in views)
    return f"Robot: {robot_id}. Instruction: {text}. FPS: {float(fps):.6g}. Camera views in image order: [{views_str}]."
