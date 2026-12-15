"""Base interface (`BaseCustomEvalEnv`) for evaluating Web-VLA on custom tasks, simulators, or real robots."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseCustomEvalEnv(ABC):
    """Subclass this 3-method interface to evaluate a fine-tuned Web-VLA checkpoint on your own environment."""

    max_episode_steps: int = 200

    @abstractmethod
    def reset(self, *, seed: int = 0, episode_idx: int = 0) -> dict[str, Any]:
        """Reset environment for a new episode and return an observation dict:
        {
            "images": {"head": uint8_rgb, "wrist": uint8_rgb, ...} (or list of RGB arrays),
            "state": float32_array [state_dim],
            "instruction": "natural language task instruction",
        }
        """

    @abstractmethod
    def step(self, action) -> tuple[dict[str, Any], bool, bool, dict[str, Any]]:
        """Apply one physical action `[action_dim]` and return `(obs, success, done, info)`."""

    def close(self) -> None:
        """Optional cleanup hook."""
