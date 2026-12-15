"""Universal Custom-Task EpisodeWriter and PyTorch Dataset for Web-VLA downstream SFT.

Aligned 1-to-1 with the Web-VLA foundation checkpoint:
  - Proprioceptive state: automatic Euler `xyz` -> first-two-columns `rotation6D` expansion for EEF presets,
    followed by z-score (`mean / std`) normalization and packing into `212`-D unified state slots.
  - Action targets: chunk-relative encoding (`action_mode='rel'` default: chunk-relative arm joints & 6D EEF,
    absolute continuous grippers & dexterous slots) computed BEFORE window `mean / std` statistics and normalization,
    packed into `192`-D unified action slots.
  - Robot `fov`: `[0.0, 0.0]` default.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence

try:
    import av
except ImportError:
    av = None
import cv2
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torch.distributed as dist

from web_vla.embodiment import EmbodimentSpec, resolve_embodiment


class CustomEpisodeWriter:
    """Write custom robot trajectories into a clean, fast Web-VLA SFT dataset folder.

    Directory structure created:
        <dataset_dir>/
        ├── manifest.json
        ├── embodiment_spec.json
        ├── episodes/
        │   ├── episode_000000.npz       # state [T, D_s], action [T, D_a], instruction
        │   └── ...
        └── videos/
            ├── <cam_view_0>/episode_000000.mp4
            └── ...
    """

    def __init__(
        self,
        dataset_dir: Path | str,
        camera_views: Sequence[str],
        *,
        fps: float = 15.0,
        image_size: tuple[int, int] | None = (224, 224),
        embodiment: EmbodimentSpec | str | None = None,
        overwrite: bool = False,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        if overwrite and self.dataset_dir.exists():
            shutil.rmtree(self.dataset_dir)
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        self.camera_views = [str(v).strip() for v in camera_views if str(v).strip()]
        if not self.camera_views:
            raise ValueError("camera_views must have at least one camera view.")
        self.fps = float(fps)
        self.image_size = tuple(image_size) if image_size is not None else None
        self.embodiment = resolve_embodiment(embodiment, camera_views=self.camera_views, fps=self.fps) if embodiment else None
        self.episodes_meta: list[dict[str, Any]] = []
        self.state_dim: int | None = self.embodiment.state_dim if self.embodiment else None
        self.action_dim: int | None = self.embodiment.action_dim if self.embodiment else None

    def add_episode(
        self,
        *,
        images: Mapping[str, Sequence[np.ndarray] | np.ndarray],
        states: np.ndarray,
        actions: np.ndarray,
        instruction: str,
    ) -> int:
        st = np.asarray(states, dtype=np.float32)
        ac = np.asarray(actions, dtype=np.float32)
        if st.ndim != 2 or ac.ndim != 2 or st.shape[0] != ac.shape[0]:
            raise ValueError(f"states {st.shape} and actions {ac.shape} must be 2D with identical length T.")
        length = int(st.shape[0])
        if length < 2:
            raise ValueError(f"Episode must have at least 2 steps, got {length}.")

        if self.state_dim is None:
            self.state_dim = int(st.shape[1])
        elif st.shape[1] != self.state_dim:
            raise ValueError(f"Expected state_dim={self.state_dim}, got {st.shape[1]}")

        if self.action_dim is None:
            self.action_dim = int(ac.shape[1])
        elif ac.shape[1] != self.action_dim:
            raise ValueError(f"Expected action_dim={self.action_dim}, got {ac.shape[1]}")

        ep_idx = len(self.episodes_meta)
        for view in self.camera_views:
            if view not in images:
                raise KeyError(f"Missing camera view {view!r} in images keys {list(images.keys())}")
            frames = images[view]
            if len(frames) != length:
                raise ValueError(f"Camera {view!r} has {len(frames)} frames, expected {length}")
            mp4_path = self.dataset_dir / "videos" / view / f"episode_{ep_idx:06d}.mp4"
            _encode_rgb_mp4(frames, mp4_path, fps=self.fps, resize_hw=self.image_size)

        ep_npz = self.dataset_dir / "episodes" / f"episode_{ep_idx:06d}.npz"
        ep_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            ep_npz,
            state=st,
            action=ac,
            instruction=np.array(str(instruction).strip(), dtype=np.str_),
        )
        self.episodes_meta.append(
            {
                "episode_index": ep_idx,
                "length": length,
                "instruction": str(instruction).strip(),
                "npz": f"episodes/episode_{ep_idx:06d}.npz",
                "videos": {v: f"videos/{v}/episode_{ep_idx:06d}.mp4" for v in self.camera_views},
            }
        )
        return ep_idx

    def finalize(self) -> Path:
        if not self.episodes_meta:
            raise RuntimeError("Cannot finalize an empty dataset with 0 episodes.")
        manifest = {
            "format": "web_vla_custom_sft_v1",
            "num_episodes": len(self.episodes_meta),
            "total_frames": sum(ep["length"] for ep in self.episodes_meta),
            "fps": self.fps,
            "camera_views": self.camera_views,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "embodiment": self.embodiment.to_dict() if self.embodiment else None,
            "episodes": self.episodes_meta,
        }
        out = self.dataset_dir / "manifest.json"
        out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if self.embodiment is not None:
            self.embodiment.save_json(self.dataset_dir / "embodiment_spec.json")
        return out


def _encode_rgb_mp4(
    frames: Sequence[np.ndarray] | np.ndarray,
    out_mp4: Path,
    *,
    fps: float,
    resize_hw: tuple[int, int] | None,
) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    first = np.asarray(frames[0], dtype=np.uint8)
    h, w = resize_hw if resize_hw is not None else first.shape[:2]
    writer = cv2.VideoWriter(
        str(out_mp4),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (int(w), int(h)),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open cv2.VideoWriter for {out_mp4}")
    try:
        for frame in frames:
            rgb = np.asarray(frame, dtype=np.uint8)
            if rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError(f"Expected HxWx3 uint8 RGB frame, got {rgb.shape}")
            if rgb.shape[:2] != (int(h), int(w)):
                rgb = cv2.resize(rgb, (int(w), int(h)), interpolation=cv2.INTER_AREA)
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def _decode_mp4_frame_rgb(mp4_path: Path, frame_idx: int) -> Image.Image:
    if av is not None:
        with av.open(str(mp4_path)) as container:
            for idx, frame in enumerate(container.decode(video=0)):
                if idx == frame_idx:
                    return Image.fromarray(frame.to_ndarray(format="rgb24"))
    else:
        cap = cv2.VideoCapture(str(mp4_path))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, bgr = cap.read()
            if ok and bgr is not None:
                return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
    raise IndexError(f"Frame index {frame_idx} out of range in {mp4_path}")


class _StreamingVectorStats:
    """Exact streaming `mean / std / min / max` + bounded-memory `q01 / q99` accumulator."""

    def __init__(self, dim: int, max_quantile_samples: int = 1_000_000) -> None:
        self.dim = int(dim)
        self.max_quantile_samples = int(max_quantile_samples)
        self.count = 0
        self.sum = np.zeros((self.dim,), dtype=np.float64)
        self.sum_sq = np.zeros((self.dim,), dtype=np.float64)
        self.min_val = np.full((self.dim,), np.inf, dtype=np.float64)
        self.max_val = np.full((self.dim,), -np.inf, dtype=np.float64)
        self._chunks: list[np.ndarray] = []
        self._buffered_rows = 0

    def update(self, batch_2d: np.ndarray) -> None:
        arr = np.asarray(batch_2d, dtype=np.float64).reshape(-1, self.dim)
        if arr.shape[0] == 0:
            return
        self.count += int(arr.shape[0])
        self.sum += arr.sum(axis=0)
        self.sum_sq += np.square(arr).sum(axis=0)
        self.min_val = np.minimum(self.min_val, arr.min(axis=0))
        self.max_val = np.maximum(self.max_val, arr.max(axis=0))

        self._chunks.append(arr.astype(np.float32))
        self._buffered_rows += int(arr.shape[0])
        if self._buffered_rows > 2 * self.max_quantile_samples:
            self._compact()

    def _compact(self) -> None:
        merged = np.concatenate(self._chunks, axis=0)
        if merged.shape[0] > self.max_quantile_samples:
            stride = max(1, merged.shape[0] // self.max_quantile_samples)
            merged = merged[::stride][: self.max_quantile_samples]
        self._chunks = [merged]
        self._buffered_rows = int(merged.shape[0])

    def finalize(self, continuous_mask: np.ndarray) -> dict[str, Any]:
        if self.count == 0:
            raise RuntimeError("Cannot finalize empty statistics accumulator.")
        mean = self.sum / self.count
        var = np.maximum(self.sum_sq / self.count - np.square(mean), 0.0)
        std = np.maximum(np.sqrt(var), 1e-6)
        merged = np.concatenate(self._chunks, axis=0).astype(np.float64)
        if merged.shape[0] > self.max_quantile_samples:
            stride = max(1, merged.shape[0] // self.max_quantile_samples)
            merged = merged[::stride][: self.max_quantile_samples]
        return {
            "mean": mean.tolist(),
            "std": std.tolist(),
            "min": self.min_val.tolist(),
            "max": self.max_val.tolist(),
            "q01": np.quantile(merged, 0.01, axis=0).astype(np.float64).tolist(),
            "q99": np.quantile(merged, 0.99, axis=0).astype(np.float64).tolist(),
            "mask": np.asarray(continuous_mask, dtype=bool).tolist(),
        }


class CustomSFTDataset(Dataset):
    """Multi-task / single-task PyTorch Dataset reading `web_vla_custom_sft_v1` dataset folder(s)."""

    def __init__(
        self,
        dataset_dirs: Sequence[Path | str],
        embodiment: EmbodimentSpec,
        *,
        action_horizon: int = 16,
        image_size: tuple[int, int] = (224, 224),
        default_fov: Sequence[float] = (0.0, 0.0),
    ) -> None:
        self.dataset_dirs = [Path(d).expanduser().resolve() for d in dataset_dirs]
        self.embodiment = embodiment
        self.action_horizon = int(action_horizon)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.default_fov = np.asarray(default_fov, dtype=np.float32)

        self.episodes: list[dict[str, Any]] = []
        self.sample_index: list[tuple[int, int]] = []  # (global_ep_idx, t)
        state_acc = _StreamingVectorStats(self.embodiment.packed_state_dim)
        action_acc = _StreamingVectorStats(self.embodiment.action_dim)

        for d_dir in self.dataset_dirs:
            manifest_path = d_dir / "manifest.json"
            if not manifest_path.is_file():
                raise FileNotFoundError(
                    f"Custom dataset manifest not found at {manifest_path}. "
                    "Prepare your dataset with `CustomEpisodeWriter` or `python scripts/prepare_custom_data.py`."
                )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if int(manifest["state_dim"]) != self.embodiment.state_dim:
                raise ValueError(
                    f"Dataset {d_dir} has state_dim={manifest['state_dim']}, "
                    f"but embodiment '{self.embodiment.name}' expects state_dim={self.embodiment.state_dim}."
                )
            if int(manifest["action_dim"]) != self.embodiment.action_dim:
                raise ValueError(
                    f"Dataset {d_dir} has action_dim={manifest['action_dim']}, "
                    f"but embodiment '{self.embodiment.name}' expects action_dim={self.embodiment.action_dim}."
                )
            missing_views = [v for v in self.embodiment.camera_views if v not in manifest["camera_views"]]
            if missing_views:
                raise ValueError(
                    f"Dataset {d_dir} has cameras {manifest['camera_views']}, "
                    f"missing required embodiment views {missing_views}."
                )

            for ep_meta in manifest["episodes"]:
                npz_data = np.load(d_dir / ep_meta["npz"], allow_pickle=False)
                st = np.asarray(npz_data["state"], dtype=np.float32)
                ac = np.asarray(npz_data["action"], dtype=np.float32)
                instr = str(npz_data["instruction"].item()) if "instruction" in npz_data else str(ep_meta["instruction"])
                g_idx = len(self.episodes)
                self.episodes.append(
                    {
                        "state": st,
                        "action": ac,
                        "instruction": instr,
                        "videos": {v: d_dir / ep_meta["videos"][v] for v in self.embodiment.camera_views},
                    }
                )
                state_acc.update(self.embodiment.expand_raw_state(st))
                encoded_win = self.embodiment.encode_episode_windows(st, ac, self.action_horizon)
                action_acc.update(encoded_win.reshape(-1, self.embodiment.action_dim))
                for t in range(len(st)):
                    self.sample_index.append((g_idx, t))

        if not self.sample_index:
            raise RuntimeError(f"No valid training frames found in {self.dataset_dirs}")

        self.state_stats = state_acc.finalize(self.embodiment.state_continuous_mask())
        self.action_stats = action_acc.finalize(self.embodiment.action_continuous_mask())
        action_repr = (
            "chunk_relative" if self.embodiment.action_mode == "rel" else "absolute"
        )
        self.dataset_statistics = {
            self.embodiment.name: {
                "action_representation": action_repr,
                "horizon": self.action_horizon,
                "state": self.state_stats,
                "action": self.action_stats,
                "embodiment": self.embodiment.to_dict(),
            }
        }

    def __len__(self) -> int:
        return len(self.sample_index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ep_idx, t = self.sample_index[idx]
        ep = self.episodes[ep_idx]
        st_seq = ep["state"]
        ac_seq = ep["action"]
        length = len(ac_seq)

        indices = np.minimum(np.arange(t, t + self.action_horizon), length - 1)
        raw_state = st_seq[t]
        raw_action_chunk = ac_seq[indices]

        packed_state, state_mask = self.embodiment.normalize_and_pack_state(raw_state, self.state_stats)
        packed_action, action_mask = self.embodiment.normalize_and_pack_action(
            raw_action_chunk,
            self.action_stats,
            anchor_raw_state=raw_state,
        )

        imgs: list[Image.Image] = []
        for view in self.embodiment.camera_views:
            pil_img = _decode_mp4_frame_rgb(ep["videos"][view], t)
            if pil_img.size != (self.image_size[1], self.image_size[0]):
                pil_img = pil_img.resize((self.image_size[1], self.image_size[0]), Image.BILINEAR)
            imgs.append(pil_img)

        return {
            "image": imgs,
            "lang": self.embodiment.format_prompt(ep["instruction"]),
            "state": packed_state[None, :],
            "state_mask": state_mask,
            "action": packed_action,
            "action_mask": action_mask,
            "fov": self.default_fov.copy(),
        }

    def save_dataset_statistics(self, out_path: Path | str) -> None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.dataset_statistics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        self.embodiment.save_json(out.parent / "embodiment_spec.json")


def _collate_identity(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return batch


def build_custom_sft_dataloader(cfg, statistics_output_dir: Path | str | None = None) -> DataLoader:
    from omegaconf import OmegaConf

    vla_cfg = cfg.datasets.vla_data
    emb_raw = (
        OmegaConf.to_container(cfg.embodiment, resolve=True)
        if hasattr(cfg, "embodiment") and cfg.embodiment
        else "single_arm_7dof_joints"
    )
    spec = resolve_embodiment(emb_raw)

    raw_roots = str(vla_cfg.data_root_dir)
    dataset_dirs = [Path(p.strip()) for p in raw_roots.split(",") if p.strip()]
    action_horizon = int(cfg.framework.action_model.future_action_window_size) + 1
    image_size = tuple(vla_cfg.get("image_size", [224, 224]))
    default_fov = tuple(cfg.framework.web_vla.get("default_fov", [0.0, 0.0]))

    dataset = CustomSFTDataset(
        dataset_dirs=dataset_dirs,
        embodiment=spec,
        action_horizon=action_horizon,
        image_size=(int(image_size[0]), int(image_size[1])),
        default_fov=default_fov,
    )

    num_workers = int(getattr(vla_cfg, "num_workers", 2))
    kwargs: dict[str, Any] = {
        "batch_size": int(vla_cfg.per_device_batch_size),
        "shuffle": True,
        "collate_fn": _collate_identity,
        "num_workers": num_workers,
        "persistent_workers": num_workers > 0,
        "pin_memory": False,
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = int(getattr(vla_cfg, "prefetch_factor", 2))

    if (not dist.is_initialized()) or dist.get_rank() == 0:
        out_dir = Path(statistics_output_dir or cfg.output_dir)
        dataset.save_dataset_statistics(out_dir / "dataset_statistics.json")
        print(
            f"[CustomSFTDataset] Loaded {len(dataset.episodes)} episodes ({len(dataset)} frames) "
            f"for embodiment '{spec.name}' (state_dim={spec.state_dim}->packed={spec.packed_state_dim}, "
            f"action_dim={spec.action_dim}, action_mode={spec.action_mode}, gripper_mode={spec.gripper_mode}, "
            f"cameras={spec.camera_views}, expert_id={spec.action_expert_id}, fov={list(default_fov)})",
            flush=True,
        )

    return DataLoader(dataset, **kwargs)
