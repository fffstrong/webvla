"""Example custom 8-DoF single-arm environment (7-DoF Franka arm + 1 gripper, 2 cameras: head & wrist)."""
from __future__ import annotations

from typing import Any
import numpy as np

from web_vla.eval_interface import BaseCustomEvalEnv


class DummyFrankaReachEnv(BaseCustomEvalEnv):
    """Minimal self-contained custom 8-DoF 2-camera environment demonstrating `BaseCustomEvalEnv`."""

    max_episode_steps = 12

    def __init__(self) -> None:
        self._rng = np.random.default_rng(0)
        self._state = np.zeros((8,), dtype=np.float32)
        self._target = np.full((7,), 0.25, dtype=np.float32)
        self._step = 0

    def _obs(self) -> dict[str, Any]:
        return {
            "images": {
                "head": self._rng.integers(30, 220, size=(224, 224, 3), dtype=np.uint8),
                "wrist": self._rng.integers(30, 220, size=(224, 224, 3), dtype=np.uint8),
            },
            "state": self._state.copy(),
            "instruction": "reach the red block and close the gripper",
        }

    def reset(self, *, seed: int = 0, episode_idx: int = 0) -> dict[str, Any]:
        self._rng = np.random.default_rng(seed)
        self._state = np.zeros((8,), dtype=np.float32)
        self._step = 0
        return self._obs()

    def step(self, action) -> tuple[dict[str, Any], bool, bool, dict[str, Any]]:
        act = np.asarray(action, dtype=np.float32).reshape(-1)
        if act.shape != (8,):
            raise ValueError(f"DummyFrankaReachEnv expects 8-DoF action [7 joints + 1 gripper], got {act.shape}")
        self._state = act.copy()
        self._step += 1
        dist = float(np.linalg.norm(self._state[:7] - self._target))
        success = bool(np.isfinite(act).all() and dist < 5.0)
        done = self._step >= self.max_episode_steps
        return self._obs(), success, done, {"l2_dist": dist}
