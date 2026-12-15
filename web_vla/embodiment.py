"""Multi-embodiment & custom robot specification for Web-VLA downstream SFT and deployment.

Unified robot state/action slot contract (`state_dim=212`, `action_dim=192`, `num_action_experts=7`):
  - State slots (`212`-D; `[0:102]` and `[192:212]` reserved):
      * [102:109] robot left / primary arm joint positions (up to 7-DoF)
      * [109:116] robot right / secondary arm joint positions (up to 7-DoF)
      * [116:125] robot left / primary arm EEF state ([116:119] xyz + [119:125] rotation6D first-two-columns)
      * [125:134] robot right / secondary arm EEF state ([125:128] xyz + [128:134] rotation6D first-two-columns)
      * [134]     robot left / primary gripper state
      * [135]     robot right / secondary gripper state
      * [136:192] dexterous robot finger / auxiliary state slots (up to 56 extra DoFs)
  - Action slots (`192`-D; `[0:102]` reserved):
      * [102:109] robot left / primary arm joint targets (up to 7-DoF; chunk-relative `q_target - q_anchor` in `rel` mode)
      * [109:116] robot right / secondary arm joint targets (up to 7-DoF; chunk-relative `q_target - q_anchor` in `rel` mode)
      * [116:122] robot left / primary arm 6D EEF targets (xyz + Euler xyz; `p_target - p_anchor` & `Euler(R_target @ R_anchor.T)` in `rel` mode)
      * [122:128] robot right / secondary arm 6D EEF targets (xyz + Euler xyz; `p_target - p_anchor` & `Euler(R_target @ R_anchor.T)` in `rel` mode)
      * [128]     robot left / primary gripper target (stays absolute)
      * [129]     robot right / secondary gripper target (stays absolute)
      * [130:192] dexterous robot finger / auxiliary action slots (stay absolute)

  - Robot Action Expert IDs (`1..6`; `0` reserved):
      * 1: single_arm_joints_eef
      * 2: single_arm_joints
      * 3: single_arm_eef
      * 4: dual_arm_joints_eef
      * 5: dual_arm_joints
      * 6: dual_arm_eef
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

UNIFIED_STATE_DIM = 212
UNIFIED_ACTION_DIM = 192

# Unified EEF slot correspondences: (action_xyz_rot_start_6d, state_xyz_rot6d_start_9d)
_EEF_BRANCHES: tuple[tuple[int, int], ...] = ((116, 116), (122, 125))


def euler_xyz_to_rot6d(euler_xyz: np.ndarray) -> np.ndarray:
    """Encode Euler `xyz` radians `[..., 3]` into first-two-columns `rotation6D` `[..., 6]`."""
    arr = np.asarray(euler_xyz, dtype=np.float64)
    orig_shape = arr.shape[:-1]
    mats = Rotation.from_euler("xyz", arr.reshape(-1, 3)).as_matrix()  # [N, 3, 3]
    rot6d = np.concatenate([mats[:, :, 0], mats[:, :, 1]], axis=-1)    # [N, 6]
    return rot6d.reshape(*orig_shape, 6).astype(np.float32)


def rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """Decode first-two-columns `rotation6D` `[..., 6]` into `3x3` rotation matrices `[..., 3, 3]`."""
    val = np.asarray(rot6d, dtype=np.float64)
    first = val[..., :3]
    second = val[..., 3:6]
    third = np.cross(first, second)
    return np.stack((first, second, third), axis=-1)


@dataclass
class EmbodimentSpec:
    name: str
    robot_id: str
    action_expert_id: int
    camera_views: list[str]
    state_slots: list[int]
    action_slots: list[int]
    action_mode: str = "rel"          # "rel" (chunk-relative default) or "abs"
    gripper_mode: str = "continuous"  # "continuous" (mean/std default) or "binary"
    binary_threshold: float = 0.49
    fps: float = 15.0
    # Optional indices in the USER's raw state vector where a 3D Euler `xyz` orientation `[rx, ry, rz]`
    # should be expanded into 6D `rotation6D` to fill the 9D EEF state slots `[116..124]` / `[125..133]`.
    eef_euler_state_groups: list[int] = field(default_factory=list)
    state_gripper_indices: list[int] = field(default_factory=list)
    action_gripper_indices: list[int] = field(default_factory=list)
    state_names: list[str] = field(default_factory=list)
    action_names: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.action_expert_id = int(self.action_expert_id)
        if not 0 <= self.action_expert_id < 7:
            raise ValueError(f"action_expert_id must be in 0..6, got {self.action_expert_id}")
        self.camera_views = [str(v).strip() for v in self.camera_views if str(v).strip()]
        if not self.camera_views:
            raise ValueError("camera_views must contain at least one RGB camera view name (e.g. ['head']).")
        self.state_slots = [int(i) for i in self.state_slots]
        self.action_slots = [int(i) for i in self.action_slots]
        if not self.state_slots or len(set(self.state_slots)) != len(self.state_slots):
            raise ValueError(f"state_slots must be non-empty and unique, got {self.state_slots}")
        if not self.action_slots or len(set(self.action_slots)) != len(self.action_slots):
            raise ValueError(f"action_slots must be non-empty and unique, got {self.action_slots}")
        if any(i < 0 or i >= UNIFIED_STATE_DIM for i in self.state_slots):
            raise ValueError(f"state_slots indices must be in [0, {UNIFIED_STATE_DIM - 1}], got {self.state_slots}")
        if any(i < 0 or i >= UNIFIED_ACTION_DIM for i in self.action_slots):
            raise ValueError(f"action_slots indices must be in [0, {UNIFIED_ACTION_DIM - 1}], got {self.action_slots}")
        self.action_mode = str(self.action_mode).strip().lower()
        if self.action_mode not in {"rel", "abs"}:
            raise ValueError(f"action_mode must be 'rel' or 'abs', got {self.action_mode!r}")
        self.gripper_mode = str(self.gripper_mode).strip().lower()
        if self.gripper_mode not in {"continuous", "binary"}:
            raise ValueError(f"gripper_mode must be 'continuous' or 'binary', got {self.gripper_mode!r}")
        self.eef_euler_state_groups = sorted(int(i) for i in self.eef_euler_state_groups)
        self.state_gripper_indices = [int(i) for i in self.state_gripper_indices]
        self.action_gripper_indices = [int(i) for i in self.action_gripper_indices]

    @property
    def packed_state_dim(self) -> int:
        """Number of active slots in the unified 212-D state vector (after Euler -> rotation6D expansion)."""
        return len(self.state_slots)

    @property
    def raw_state_dim(self) -> int:
        """Expected user-facing state dimension (e.g. 7 for single-arm 6D EEF + gripper, expanded internally to 10)."""
        return len(self.state_slots) - 3 * len(self.eef_euler_state_groups)

    @property
    def state_dim(self) -> int:
        """User-facing state dimension expected in dataset episodes and `policy.predict(state=...)`."""
        return self.raw_state_dim

    @property
    def action_dim(self) -> int:
        return len(self.action_slots)

    @property
    def num_cameras(self) -> int:
        return len(self.camera_views)

    def expand_raw_state(self, raw_state: np.ndarray) -> np.ndarray:
        """Expand user state `[..., raw_state_dim]` (or already-expanded `[..., packed_state_dim]`) into `[..., packed_state_dim]`."""
        arr = np.asarray(raw_state, dtype=np.float32)
        if not self.eef_euler_state_groups or arr.shape[-1] == self.packed_state_dim:
            if arr.shape[-1] != self.packed_state_dim:
                raise ValueError(
                    f"Embodiment '{self.name}' expects state_dim={self.raw_state_dim} (or packed {self.packed_state_dim}), "
                    f"got shape {raw_state.shape}"
                )
            return arr
        if arr.shape[-1] != self.raw_state_dim:
            raise ValueError(
                f"Embodiment '{self.name}' expects state_dim={self.raw_state_dim} (or packed {self.packed_state_dim}), "
                f"got shape {raw_state.shape}"
            )
        parts: list[np.ndarray] = []
        cursor = 0
        for g_start in self.eef_euler_state_groups:
            if g_start > cursor:
                parts.append(arr[..., cursor:g_start])
            parts.append(euler_xyz_to_rot6d(arr[..., g_start : g_start + 3]))
            cursor = g_start + 3
        if cursor < self.raw_state_dim:
            parts.append(arr[..., cursor:])
        out = np.concatenate(parts, axis=-1).astype(np.float32)
        assert out.shape[-1] == self.packed_state_dim
        return out

    def state_continuous_mask(self) -> np.ndarray:
        mask = np.ones((self.packed_state_dim,), dtype=bool)
        if self.gripper_mode == "binary":
            for idx in self.state_gripper_indices:
                if 0 <= idx < self.packed_state_dim:
                    mask[idx] = False
        return mask

    def action_continuous_mask(self) -> np.ndarray:
        mask = np.ones((self.action_dim,), dtype=bool)
        if self.gripper_mode == "binary":
            for idx in self.action_gripper_indices:
                if 0 <= idx < self.action_dim:
                    mask[idx] = False
        return mask

    def format_prompt(self, instruction: str) -> str:
        from starVLA.utils.unified_prompt import instruction_prompt

        return instruction_prompt(
            instruction=instruction,
            robot_id=self.robot_id,
            fps=self.fps,
            camera_views=self.camera_views,
        )

    def _pack_raw_state_212(self, raw_state_1d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        exp = self.expand_raw_state(np.asarray(raw_state_1d, dtype=np.float32).reshape(-1))
        vec212 = np.zeros((UNIFIED_STATE_DIM,), dtype=np.float32)
        mask212 = np.zeros((UNIFIED_STATE_DIM,), dtype=bool)
        slots = np.asarray(self.state_slots, dtype=np.int64)
        vec212[slots] = exp
        mask212[slots] = True
        return vec212, mask212

    def encode_action_chunk(self, raw_actions: np.ndarray, anchor_raw_state: np.ndarray) -> np.ndarray:
        """Transform physical absolute targets `[H, action_dim]` into training action representation (`rel` or `abs`).

        In `"rel"` mode, uses chunk-relative action encoding:
          - Arm joints `[102:116]`: `q_target - q_anchor`
          - EEF pose `[116:122]` / `[122:128]`: `p_target - p_anchor` and `Euler_xyz(R_target @ R_anchor.T)`
          - Grippers `[128, 129]` & dexterous/auxiliary slots `[130:192]`: unchanged (stay absolute).
        """
        arr = np.asarray(raw_actions, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.action_dim:
            raise ValueError(
                f"Embodiment '{self.name}' expects raw_actions [H, {self.action_dim}], got shape {raw_actions.shape}"
            )
        if self.action_mode == "abs":
            return arr.copy()

        horizon = arr.shape[0]
        act192 = np.zeros((horizon, UNIFIED_ACTION_DIM), dtype=np.float64)
        amask192 = np.zeros((UNIFIED_ACTION_DIM,), dtype=bool)
        aslots = np.asarray(self.action_slots, dtype=np.int64)
        act192[:, aslots] = arr.astype(np.float64)
        amask192[aslots] = True

        st212, smask212 = self._pack_raw_state_212(anchor_raw_state)
        st212_f64 = st212.astype(np.float64)

        # 1. Arm joints [102:116]: q_target - q_anchor
        joint_active = amask192[102:116] & smask212[102:116]
        if np.any(joint_active):
            j_idx = np.where(joint_active)[0] + 102
            act192[:, j_idx] -= st212_f64[None, j_idx]

        # 2. EEF branches (116 <-> 116..125, 122 <-> 125..134): p_target - p_anchor & Euler_xyz(R_target @ R_anchor.T)
        for a_start, s_start in _EEF_BRANCHES:
            pos_ok = amask192[a_start : a_start + 3].all() and smask212[s_start : s_start + 3].all()
            if pos_ok:
                act192[:, a_start : a_start + 3] -= st212_f64[None, s_start : s_start + 3]
            rot_ok = amask192[a_start + 3 : a_start + 6].all() and smask212[s_start + 3 : s_start + 9].all()
            if rot_ok:
                r_anchor = rot6d_to_matrix(st212_f64[s_start + 3 : s_start + 9])             # [3, 3]
                r_target = Rotation.from_euler("xyz", act192[:, a_start + 3 : a_start + 6]).as_matrix()  # [H, 3, 3]
                r_rel = np.einsum("hij,kj->hik", r_target, r_anchor)                        # R_target @ R_anchor.T
                act192[:, a_start + 3 : a_start + 6] = Rotation.from_matrix(r_rel).as_euler("xyz")

        return act192[:, aslots].astype(np.float32)

    def encode_episode_windows(self, raw_states: np.ndarray, raw_actions: np.ndarray, horizon: int) -> np.ndarray:
        """Vectorized `[T, H, action_dim]` window encoding across an entire episode `[T, ...]`."""
        st = np.asarray(raw_states, dtype=np.float32)
        ac = np.asarray(raw_actions, dtype=np.float32)
        t_len = int(ac.shape[0])
        h_len = int(horizon)
        idx = np.minimum(np.arange(t_len)[:, None] + np.arange(h_len)[None, :], t_len - 1)
        if self.action_mode == "abs":
            return ac[idx].astype(np.float32)

        exp_st = self.expand_raw_state(st).astype(np.float64)
        st212 = np.zeros((t_len, UNIFIED_STATE_DIM), dtype=np.float64)
        smask212 = np.zeros((UNIFIED_STATE_DIM,), dtype=bool)
        sslots = np.asarray(self.state_slots, dtype=np.int64)
        st212[:, sslots] = exp_st
        smask212[sslots] = True

        act192_seq = np.zeros((t_len, UNIFIED_ACTION_DIM), dtype=np.float64)
        amask192 = np.zeros((UNIFIED_ACTION_DIM,), dtype=bool)
        aslots = np.asarray(self.action_slots, dtype=np.int64)
        act192_seq[:, aslots] = ac.astype(np.float64)
        amask192[aslots] = True

        win192 = act192_seq[idx]  # [T, H, 192]

        joint_active = amask192[102:116] & smask212[102:116]
        if np.any(joint_active):
            j_idx = np.where(joint_active)[0] + 102
            win192[:, :, j_idx] -= st212[:, None, j_idx]

        for a_start, s_start in _EEF_BRANCHES:
            pos_ok = amask192[a_start : a_start + 3].all() and smask212[s_start : s_start + 3].all()
            if pos_ok:
                win192[:, :, a_start : a_start + 3] -= st212[:, None, s_start : s_start + 3]
            rot_ok = amask192[a_start + 3 : a_start + 6].all() and smask212[s_start + 3 : s_start + 9].all()
            if rot_ok:
                r_anchor = rot6d_to_matrix(st212[:, s_start + 3 : s_start + 9])                   # [T, 3, 3]
                r_target_seq = Rotation.from_euler("xyz", act192_seq[:, a_start + 3 : a_start + 6]).as_matrix()  # [T, 3, 3]
                r_target_win = r_target_seq[idx]                                                  # [T, H, 3, 3]
                r_rel = np.einsum("thij,tkj->thik", r_target_win, r_anchor)                       # R_target @ R_anchor.T
                win192[:, :, a_start + 3 : a_start + 6] = Rotation.from_matrix(
                    r_rel.reshape(-1, 3, 3)
                ).as_euler("xyz").reshape(t_len, h_len, 3)

        return win192[:, :, aslots].astype(np.float32)

    def decode_action_chunk(self, model_actions: np.ndarray, anchor_raw_state: np.ndarray | None) -> np.ndarray:
        """Invert `encode_action_chunk` back to physical robot targets."""
        arr = np.asarray(model_actions, dtype=np.float32)
        if self.action_mode == "abs":
            return arr.copy()
        if anchor_raw_state is None:
            raise ValueError(
                f"Embodiment '{self.name}' uses action_mode='rel' (chunk_relative) and requires current `state` to decode actions."
            )

        horizon = arr.shape[0]
        act192 = np.zeros((horizon, UNIFIED_ACTION_DIM), dtype=np.float64)
        amask192 = np.zeros((UNIFIED_ACTION_DIM,), dtype=bool)
        aslots = np.asarray(self.action_slots, dtype=np.int64)
        act192[:, aslots] = arr.astype(np.float64)
        amask192[aslots] = True

        st212, smask212 = self._pack_raw_state_212(anchor_raw_state)
        st212_f64 = st212.astype(np.float64)

        joint_active = amask192[102:116] & smask212[102:116]
        if np.any(joint_active):
            j_idx = np.where(joint_active)[0] + 102
            act192[:, j_idx] += st212_f64[None, j_idx]

        for a_start, s_start in _EEF_BRANCHES:
            pos_ok = amask192[a_start : a_start + 3].all() and smask212[s_start : s_start + 3].all()
            if pos_ok:
                act192[:, a_start : a_start + 3] += st212_f64[None, s_start : s_start + 3]
            rot_ok = amask192[a_start + 3 : a_start + 6].all() and smask212[s_start + 3 : s_start + 9].all()
            if rot_ok:
                r_anchor = rot6d_to_matrix(st212_f64[s_start + 3 : s_start + 9])             # [3, 3]
                r_rel = Rotation.from_euler("xyz", act192[:, a_start + 3 : a_start + 6]).as_matrix()     # [H, 3, 3]
                r_target = np.einsum("hij,jk->hik", r_rel, r_anchor)                        # R_rel @ R_anchor
                act192[:, a_start + 3 : a_start + 6] = Rotation.from_matrix(r_target).as_euler("xyz")

        return act192[:, aslots].astype(np.float32)

    def normalize_and_pack_state(self, raw_state: np.ndarray, state_stats: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        vec = self.expand_raw_state(np.asarray(raw_state, dtype=np.float32).reshape(-1))
        mean = np.asarray(state_stats["mean"], dtype=np.float32)
        std = np.asarray(state_stats["std"], dtype=np.float32)
        cont = np.asarray(state_stats.get("mask", self.state_continuous_mask()), dtype=bool)

        norm = vec.copy()
        valid_cont = cont & (std > 1e-6)
        norm[valid_cont] = (vec[valid_cont] - mean[valid_cont]) / std[valid_cont]
        zero_std = cont & ~(std > 1e-6)
        if zero_std.any():
            norm[zero_std] = vec[zero_std] - mean[zero_std]
        if (~cont).any():
            norm[~cont] = (vec[~cont] > self.binary_threshold).astype(np.float32)

        packed = np.zeros((UNIFIED_STATE_DIM,), dtype=np.float32)
        state_mask = np.zeros((UNIFIED_STATE_DIM,), dtype=bool)
        slots = np.asarray(self.state_slots, dtype=np.int64)
        packed[slots] = norm
        state_mask[slots] = True
        return packed, state_mask

    def normalize_and_pack_action(
        self,
        raw_actions: np.ndarray,
        action_stats: dict[str, Any],
        *,
        anchor_raw_state: np.ndarray | None = None,
        already_encoded: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        if already_encoded:
            arr = np.asarray(raw_actions, dtype=np.float32)
        elif self.action_mode == "rel":
            if anchor_raw_state is None:
                raise ValueError(f"Embodiment '{self.name}' requires anchor_raw_state when action_mode='rel'")
            arr = self.encode_action_chunk(raw_actions, anchor_raw_state)
        else:
            arr = np.asarray(raw_actions, dtype=np.float32)

        if arr.ndim != 2 or arr.shape[1] != self.action_dim:
            raise ValueError(
                f"Embodiment '{self.name}' expects actions [H, {self.action_dim}], got shape {arr.shape}"
            )
        mean = np.asarray(action_stats["mean"], dtype=np.float32)
        std = np.asarray(action_stats["std"], dtype=np.float32)
        cont = np.asarray(action_stats.get("mask", self.action_continuous_mask()), dtype=bool)

        norm = arr.copy()
        valid_cont = cont & (std > 1e-6)
        norm[:, valid_cont] = (arr[:, valid_cont] - mean[valid_cont]) / std[valid_cont]
        zero_std = cont & ~(std > 1e-6)
        if zero_std.any():
            norm[:, zero_std] = arr[:, zero_std] - mean[zero_std]
        if (~cont).any():
            norm[:, ~cont] = (arr[:, ~cont] > self.binary_threshold).astype(np.float32)

        horizon = arr.shape[0]
        packed = np.zeros((horizon, UNIFIED_ACTION_DIM), dtype=np.float32)
        action_mask = np.zeros((horizon, UNIFIED_ACTION_DIM), dtype=bool)
        slots = np.asarray(self.action_slots, dtype=np.int64)
        packed[:, slots] = norm
        action_mask[:, slots] = True
        return packed, action_mask

    def build_action_mask(self, horizon: int) -> np.ndarray:
        mask = np.zeros((int(horizon), UNIFIED_ACTION_DIM), dtype=bool)
        mask[:, np.asarray(self.action_slots, dtype=np.int64)] = True
        return mask

    def unpack_and_unnormalize_action(
        self,
        packed_norm_actions: np.ndarray,
        action_stats: dict[str, Any],
        *,
        anchor_raw_state: np.ndarray | None = None,
        execute_horizon: int | None = None,
    ) -> np.ndarray:
        arr = np.asarray(packed_norm_actions, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != UNIFIED_ACTION_DIM:
            raise ValueError(f"Expected packed actions [H, {UNIFIED_ACTION_DIM}], got {arr.shape}")
        if execute_horizon is not None:
            arr = arr[: int(execute_horizon)]
        slots = np.asarray(self.action_slots, dtype=np.int64)
        norm_sub = arr[:, slots]

        mean = np.asarray(action_stats["mean"], dtype=np.float32)
        std = np.asarray(action_stats["std"], dtype=np.float32)
        cont = np.asarray(action_stats.get("mask", self.action_continuous_mask()), dtype=bool)
        unnorm = np.where(
            cont[None, :],
            norm_sub * std[None, :] + mean[None, :],
            (norm_sub > self.binary_threshold).astype(np.float32),
        ).astype(np.float32)
        return self.decode_action_chunk(unnorm, anchor_raw_state)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EmbodimentSpec":
        allowed = {
            "name", "robot_id", "action_expert_id", "camera_views", "state_slots", "action_slots",
            "action_mode", "gripper_mode", "binary_threshold", "fps", "eef_euler_state_groups",
            "state_gripper_indices", "action_gripper_indices", "state_names", "action_names",
        }
        return cls(**{k: v for k, v in data.items() if k in allowed})

    @classmethod
    def from_yaml(cls, path: Path | str) -> "EmbodimentSpec":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if "embodiment" in raw and isinstance(raw["embodiment"], dict):
            raw = raw["embodiment"]
        return cls.from_dict(raw)

    @classmethod
    def from_json(cls, path: Path | str) -> "EmbodimentSpec":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


PRESET_EMBODIMENTS: dict[str, EmbodimentSpec] = {
    # 1. Single-arm 6-DoF joints + 1 gripper = 7-DoF (e.g. UR5, xArm6, Piper, WidowX)
    "single_arm_6dof_joints": EmbodimentSpec(
        name="single_arm_6dof_joints",
        robot_id="single_arm_6dof_2camera",
        action_expert_id=2,
        camera_views=["head", "wrist"],
        state_slots=[102, 103, 104, 105, 106, 107, 134],
        action_slots=[102, 103, 104, 105, 106, 107, 128],
        action_mode="rel",
        gripper_mode="continuous",
        state_gripper_indices=[6],
        action_gripper_indices=[6],
        state_names=[f"joint_{i}" for i in range(6)] + ["gripper"],
        action_names=[f"joint_{i}" for i in range(6)] + ["gripper"],
    ),
    # 2. Single-arm 7-DoF joints + 1 gripper = 8-DoF (e.g. Franka Research 3 / Panda, KUKA iiwa, Kinova Gen3)
    "single_arm_7dof_joints": EmbodimentSpec(
        name="single_arm_7dof_joints",
        robot_id="single_arm_7dof_2camera",
        action_expert_id=2,
        camera_views=["head", "wrist"],
        state_slots=[102, 103, 104, 105, 106, 107, 108, 134],
        action_slots=[102, 103, 104, 105, 106, 107, 108, 128],
        action_mode="rel",
        gripper_mode="continuous",
        state_gripper_indices=[7],
        action_gripper_indices=[7],
        state_names=[f"joint_{i}" for i in range(7)] + ["gripper"],
        action_names=[f"joint_{i}" for i in range(7)] + ["gripper"],
    ),
    # 3. Single-arm 6D EEF [x, y, z, rx, ry, rz] + 1 gripper = 7-DoF user state -> 10-D rot6D state [116..124, 134]
    "single_arm_eef": EmbodimentSpec(
        name="single_arm_eef",
        robot_id="single_arm_eef_2camera",
        action_expert_id=3,
        camera_views=["head", "wrist"],
        state_slots=[116, 117, 118, 119, 120, 121, 122, 123, 124, 134],
        action_slots=[116, 117, 118, 119, 120, 121, 128],
        action_mode="rel",
        gripper_mode="continuous",
        eef_euler_state_groups=[3],
        state_gripper_indices=[9],
        action_gripper_indices=[6],
        state_names=["eef_x", "eef_y", "eef_z", "eef_rx", "eef_ry", "eef_rz", "gripper"],
        action_names=["eef_x", "eef_y", "eef_z", "eef_rx", "eef_ry", "eef_rz", "gripper"],
    ),
    # 4. Dual-arm 6-DoF joints + 2 grippers = 14-DoF [L_j0..5, L_grip, R_j0..5, R_grip]
    "dual_arm_6dof_joints": EmbodimentSpec(
        name="dual_arm_6dof_joints",
        robot_id="dual_arm_14D_3camera",
        action_expert_id=5,
        camera_views=["head", "left_wrist", "right_wrist"],
        state_slots=[102, 103, 104, 105, 106, 107, 134, 109, 110, 111, 112, 113, 114, 135],
        action_slots=[102, 103, 104, 105, 106, 107, 128, 109, 110, 111, 112, 113, 114, 129],
        action_mode="rel",
        gripper_mode="continuous",
        state_gripper_indices=[6, 13],
        action_gripper_indices=[6, 13],
        state_names=[f"left_joint_{i}" for i in range(6)] + ["left_gripper"] + [f"right_joint_{i}" for i in range(6)] + ["right_gripper"],
        action_names=[f"left_joint_{i}" for i in range(6)] + ["left_gripper"] + [f"right_joint_{i}" for i in range(6)] + ["right_gripper"],
    ),
    # 5. Dual-arm 7-DoF joints + 2 grippers = 16-DoF [L_j0..6, L_grip, R_j0..6, R_grip]
    "dual_arm_7dof_joints": EmbodimentSpec(
        name="dual_arm_7dof_joints",
        robot_id="dual_arm_16D_3camera",
        action_expert_id=5,
        camera_views=["head", "left_wrist", "right_wrist"],
        state_slots=[102, 103, 104, 105, 106, 107, 108, 134, 109, 110, 111, 112, 113, 114, 115, 135],
        action_slots=[102, 103, 104, 105, 106, 107, 108, 128, 109, 110, 111, 112, 113, 114, 115, 129],
        action_mode="rel",
        gripper_mode="continuous",
        state_gripper_indices=[7, 15],
        action_gripper_indices=[7, 15],
        state_names=[f"left_joint_{i}" for i in range(7)] + ["left_gripper"] + [f"right_joint_{i}" for i in range(7)] + ["right_gripper"],
        action_names=[f"left_joint_{i}" for i in range(7)] + ["left_gripper"] + [f"right_joint_{i}" for i in range(7)] + ["right_gripper"],
    ),
    # 6. Dual-arm 6D EEF + 2 grippers = 14-DoF user state -> 20-D rot6D state [116..124, 134, 125..133, 135]
    "dual_arm_eef": EmbodimentSpec(
        name="dual_arm_eef",
        robot_id="dual_arm_eef_3camera",
        action_expert_id=6,
        camera_views=["head", "left_wrist", "right_wrist"],
        state_slots=[116, 117, 118, 119, 120, 121, 122, 123, 124, 134, 125, 126, 127, 128, 129, 130, 131, 132, 133, 135],
        action_slots=[116, 117, 118, 119, 120, 121, 128, 122, 123, 124, 125, 126, 127, 129],
        action_mode="rel",
        gripper_mode="continuous",
        eef_euler_state_groups=[3, 10],
        state_gripper_indices=[9, 19],
        action_gripper_indices=[6, 13],
        state_names=["left_x", "left_y", "left_z", "left_rx", "left_ry", "left_rz", "left_gripper",
                     "right_x", "right_y", "right_z", "right_rx", "right_ry", "right_rz", "right_gripper"],
        action_names=["left_x", "left_y", "left_z", "left_rx", "left_ry", "left_rz", "left_gripper",
                      "right_x", "right_y", "right_z", "right_rx", "right_ry", "right_rz", "right_gripper"],
    ),
}


def resolve_embodiment(
    preset_or_path: str | Path | dict[str, Any] | EmbodimentSpec,
    *,
    robot_id: str | None = None,
    camera_views: Sequence[str] | None = None,
    fps: float | None = None,
    action_expert_id: int | None = None,
    action_mode: str | None = None,
    gripper_mode: str | None = None,
) -> EmbodimentSpec:
    if isinstance(preset_or_path, EmbodimentSpec):
        spec = EmbodimentSpec.from_dict(preset_or_path.to_dict())
    elif isinstance(preset_or_path, dict):
        if "preset" in preset_or_path and "state_slots" not in preset_or_path:
            base = PRESET_EMBODIMENTS[str(preset_or_path["preset"])].to_dict()
            base.update({k: v for k, v in preset_or_path.items() if k != "preset" and v is not None})
            spec = EmbodimentSpec.from_dict(base)
        else:
            spec = EmbodimentSpec.from_dict(preset_or_path)
    else:
        key = str(preset_or_path).strip()
        p = Path(key)
        if p.is_file():
            spec = EmbodimentSpec.from_json(p) if p.suffix == ".json" else EmbodimentSpec.from_yaml(p)
        elif key in PRESET_EMBODIMENTS:
            spec = EmbodimentSpec.from_dict(PRESET_EMBODIMENTS[key].to_dict())
        else:
            raise ValueError(
                f"Unknown embodiment preset or file {key!r}. "
                f"Available presets: {sorted(PRESET_EMBODIMENTS.keys())}, or pass a YAML/JSON file path."
            )

    data = spec.to_dict()
    if robot_id is not None:
        data["robot_id"] = str(robot_id)
    if camera_views is not None:
        data["camera_views"] = [str(v).strip() for v in camera_views if str(v).strip()]
    if fps is not None:
        data["fps"] = float(fps)
    if action_expert_id is not None:
        data["action_expert_id"] = int(action_expert_id)
    if action_mode is not None:
        data["action_mode"] = str(action_mode)
    if gripper_mode is not None:
        data["gripper_mode"] = str(gripper_mode)
    return EmbodimentSpec.from_dict(data)
