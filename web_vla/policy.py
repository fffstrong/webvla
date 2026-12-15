"""High-level Python Deployment SDK (`WebVLAPolicy`) for downstream SFT'd Web-VLA checkpoints.

Aligned 1-to-1 with the Web-VLA foundation checkpoint:
  - Automatic Euler `xyz` -> `rotation6D` state encoding for EEF embodiments (`single_arm_eef`, `dual_arm_eef`).
  - Automatic chunk-relative (`action_mode='rel'`) decoding using current anchor `state` back to physical robot targets.
  - Continuous `mean / std` unnormalization across all active slots (`gripper_mode='continuous'` default).
  - Default robot `fov=[0.0, 0.0]`.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image
import torch

from starVLA.model.framework.base_framework import baseframework
from starVLA.utils.checkpoint_metadata import read_mode_config, resolve_checkpoint_run_dir
from web_vla.embodiment import EmbodimentSpec, PRESET_EMBODIMENTS, resolve_embodiment


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_rgb_uint8(img: Any, size_hw: tuple[int, int] = (224, 224)) -> Image.Image:
    if isinstance(img, Image.Image):
        pil = img.convert("RGB")
        if pil.size != (size_hw[1], size_hw[0]):
            pil = pil.resize((size_hw[1], size_hw[0]), Image.BILINEAR)
        return pil
    arr = np.asarray(img)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D RGB image, got shape {arr.shape}")
    if arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0.0, 255.0).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    if arr.shape[:2] != size_hw:
        arr = cv2.resize(arr, (size_hw[1], size_hw[0]), interpolation=cv2.INTER_AREA)
    return Image.fromarray(arr)


class WebVLAPolicy:
    """Self-contained Python inference & receding-horizon controller for any SFT'd Web-VLA checkpoint."""

    def __init__(
        self,
        vla_model: torch.nn.Module,
        embodiment: EmbodimentSpec,
        state_stats: dict[str, Any],
        action_stats: dict[str, Any],
        *,
        action_horizon: int,
        default_execute_horizon: int = 16,
        num_ddim_steps: int = 20,
        cfg_scale: float = 1.0,
        default_fov: Sequence[float] = (0.0, 0.0),
        seed: int = 44,
    ) -> None:
        self.vla = vla_model
        self.embodiment = embodiment
        self.state_stats = state_stats
        self.action_stats = action_stats
        self.action_horizon = int(action_horizon)
        self.default_execute_horizon = min(int(default_execute_horizon), self.action_horizon)
        self.num_ddim_steps = int(num_ddim_steps)
        self.cfg_scale = float(cfg_scale)
        self.default_fov = np.asarray(default_fov, dtype=np.float32)
        self.seed = int(seed)
        self._action_queue: deque[np.ndarray] = deque()
        _seed_all(self.seed)

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_path: Path | str,
        *,
        device: str = "cuda",
        dtype: str = "bf16",
        execute_horizon: int = 16,
        num_ddim_steps: int = 20,
        cfg_scale: float = 1.0,
        seed: int = 44,
    ) -> "WebVLAPolicy":
        ckpt = Path(checkpoint_path).expanduser().resolve()
        if not ckpt.is_file():
            raise FileNotFoundError(f"SFT checkpoint not found: {ckpt}")

        run_dir = resolve_checkpoint_run_dir(ckpt)
        vla_cfg, norm_stats = read_mode_config(ckpt)

        emb_json = run_dir / "embodiment_spec.json"
        if emb_json.is_file():
            spec = EmbodimentSpec.from_json(emb_json)
        elif "embodiment" in vla_cfg and isinstance(vla_cfg["embodiment"], dict):
            spec = resolve_embodiment(vla_cfg["embodiment"])
        else:
            spec = resolve_embodiment(PRESET_EMBODIMENTS["single_arm_7dof_joints"])

        stats_key = spec.name if spec.name in norm_stats else next(iter(norm_stats.keys()))
        block = norm_stats[stats_key]
        act_stats = block.get("abs", {}).get("action") if "abs" in block else block["action"]
        st_stats = block["state"]

        web_vla_block = vla_cfg.get("framework", {}).get("web_vla", {})
        default_fov = web_vla_block.get("default_fov", [0.0, 0.0])
        action_horizon = int(vla_cfg["framework"]["action_model"]["future_action_window_size"]) + 1
        _seed_all(seed)
        model = baseframework.from_pretrained(str(ckpt))
        dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        if dev.type == "cuda" and dtype.lower() in {"bf16", "bfloat16"}:
            model = model.to(device=dev, dtype=torch.bfloat16)
        elif dev.type == "cuda" and dtype.lower() in {"fp16", "float16"}:
            model = model.to(device=dev, dtype=torch.float16)
        else:
            model = model.to(device=dev, dtype=torch.float32)
        model.eval()

        return cls(
            vla_model=model,
            embodiment=spec,
            state_stats=st_stats,
            action_stats=act_stats,
            action_horizon=action_horizon,
            default_execute_horizon=execute_horizon,
            num_ddim_steps=num_ddim_steps,
            cfg_scale=cfg_scale,
            default_fov=default_fov,
            seed=seed,
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "embodiment": self.embodiment.to_dict(),
            "action_mode": self.embodiment.action_mode,
            "gripper_mode": self.embodiment.gripper_mode,
            "action_horizon": self.action_horizon,
            "default_execute_horizon": self.default_execute_horizon,
            "num_ddim_steps": self.num_ddim_steps,
            "cfg_scale": self.cfg_scale,
            "default_fov": self.default_fov.tolist(),
        }

    def reset(self) -> None:
        self._action_queue.clear()

    def _normalize_images(self, images: Mapping[str, Any] | Sequence[Any]) -> list[Image.Image]:
        if isinstance(images, Mapping):
            missing = [v for v in self.embodiment.camera_views if v not in images]
            if missing:
                raise KeyError(
                    f"Missing camera view(s) {missing} for embodiment '{self.embodiment.name}'; "
                    f"expected {self.embodiment.camera_views}, got {list(images.keys())}"
                )
            ordered = [images[v] for v in self.embodiment.camera_views]
        else:
            ordered = list(images)
            if len(ordered) != self.embodiment.num_cameras:
                raise ValueError(
                    f"Embodiment '{self.embodiment.name}' expects {self.embodiment.num_cameras} camera image(s) "
                    f"in order {self.embodiment.camera_views}, got {len(ordered)}"
                )
        return [_to_rgb_uint8(im) for im in ordered]

    def predict(
        self,
        *,
        images: Mapping[str, Any] | Sequence[Any],
        state: np.ndarray | Sequence[float],
        instruction: str,
        execute_horizon: int | None = None,
        num_ddim_steps: int | None = None,
        cfg_scale: float | None = None,
    ) -> np.ndarray:
        """Predict an unnormalized physical action chunk `[exec_H, action_dim]` in robot units."""
        pil_imgs = self._normalize_images(images)
        raw_state = np.asarray(state, dtype=np.float32).reshape(-1)
        packed_state, state_mask = self.embodiment.normalize_and_pack_state(raw_state, self.state_stats)
        action_mask = self.embodiment.build_action_mask(self.action_horizon)

        example = {
            "image": pil_imgs,
            "lang": self.embodiment.format_prompt(instruction),
            "state": packed_state[None, :],
            "state_mask": state_mask,
            "action_mask": action_mask,
            "fov": self.default_fov.copy(),
        }
        with torch.inference_mode():
            out = self.vla.predict_action(
                examples=[example],
                use_ddim=True,
                num_ddim_steps=int(num_ddim_steps or self.num_ddim_steps),
                cfg_scale=float(self.cfg_scale if cfg_scale is None else cfg_scale),
            )
        norm_192 = np.asarray(out["normalized_actions"][0], dtype=np.float32)
        exec_h = min(int(execute_horizon or self.default_execute_horizon), self.action_horizon)
        return self.embodiment.unpack_and_unnormalize_action(
            norm_192,
            self.action_stats,
            anchor_raw_state=raw_state,
            execute_horizon=exec_h,
        )

    def step(
        self,
        *,
        images: Mapping[str, Any] | Sequence[Any],
        state: np.ndarray | Sequence[float],
        instruction: str,
        execute_horizon: int | None = None,
    ) -> np.ndarray:
        """Receding-horizon single-step controller: queries model every `execute_horizon` ticks and pops 1 action `[action_dim]`."""
        if not self._action_queue:
            chunk = self.predict(images=images, state=state, instruction=instruction, execute_horizon=execute_horizon)
            for act in chunk:
                self._action_queue.append(act)
        return self._action_queue.popleft()
