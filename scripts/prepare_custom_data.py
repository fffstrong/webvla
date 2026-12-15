#!/usr/bin/env python3
"""Convert custom robot manipulation episodes (HDF5 or NPZ) of any embodiment / camera count into a Web-VLA SFT dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from web_vla.custom_dataset import CustomEpisodeWriter  # noqa: E402
from web_vla.embodiment import PRESET_EMBODIMENTS, resolve_embodiment  # noqa: E402


def _parse_camera_map(spec_str: str | None) -> dict[str, str]:
    if not spec_str:
        return {}
    mapping: dict[str, str] = {}
    for item in spec_str.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"--camera-map entry {item!r} must have format view_name=hdf5_or_npz_key")
        k, v = item.split("=", 1)
        mapping[k.strip()] = v.strip()
    return mapping


def _unpack_instruction_value(val) -> str | None:
    if val is None:
        return None
    if isinstance(val, (bytes, np.bytes_)):
        return _unpack_instruction_value(val.decode("utf-8", errors="replace"))
    if isinstance(val, str):
        text = val.strip()
        if not text:
            return None
        if (text.startswith("[") and text.endswith("]")) or (text.startswith("{") and text.endswith("}")):
            try:
                parsed = json.loads(text)
                res = _unpack_instruction_value(parsed)
                if res:
                    return res
            except json.JSONDecodeError:
                pass
        return text
    if isinstance(val, dict):
        for k in ("seen", "instructions", "instruction", "language_instruction", "task_instruction"):
            if k in val:
                res = _unpack_instruction_value(val[k])
                if res:
                    return res
        return None
    if isinstance(val, np.ndarray):
        if val.ndim == 0:
            return _unpack_instruction_value(val.item())
        return _unpack_instruction_value(val.tolist())
    if isinstance(val, (list, tuple)):
        for item in val:
            res = _unpack_instruction_value(item)
            if res:
                return res
        return None
    text = str(val).strip()
    return text or None


def _find_sibling_instruction_json(ep_path: Path) -> str | None:
    stem = ep_path.stem
    m = re.fullmatch(r"episode_?(\d+)", stem, flags=re.IGNORECASE)
    ep_num = int(m.group(1)) if m else None
    names = [f"{stem}.json", "instructions.json"]
    if ep_num is not None:
        names.extend([f"episode_{ep_num:07d}.json", f"episode{ep_num}.json", f"episode_{ep_num}.json"])
    dirs = [ep_path.parent]
    if ep_path.parent.parent != ep_path.parent:
        dirs.extend([ep_path.parent.parent / "instruction", ep_path.parent.parent / "instructions"])
    for d in dirs:
        if not d.is_dir():
            continue
        for name in names:
            cand = d / name
            if cand.is_file():
                try:
                    parsed = json.loads(cand.read_text(encoding="utf-8"))
                    res = _unpack_instruction_value(parsed)
                    if res:
                        return res
                except Exception:
                    continue
    return None


def _read_h5_episode(
    path: Path,
    camera_views: list[str],
    camera_map: dict[str, str],
    state_key: str | None,
    action_key: str | None,
    instruction_key: str | None,
    default_instruction: str,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, str]:
    import h5py

    with h5py.File(path, "r") as h5:
        st_cands = [state_key] if state_key else ["observations/qpos", "observation/state", "state", "qpos", "joint_action/vector"]
        states = None
        used_joint_vector = False
        for k in st_cands:
            if k and k in h5 and isinstance(h5[k], h5py.Dataset):
                states = np.asarray(h5[k], dtype=np.float32)
                used_joint_vector = k == "joint_action/vector"
                break
        if states is None:
            raise KeyError(f"Could not find state array in {path} (tried {st_cands}); pass --state-key.")

        if used_joint_vector and not action_key and "action" not in h5:
            actions = states[1:]
            states = states[:-1]
        else:
            ac_cands = [action_key] if action_key else ["action", "actions", "joint_action/vector"]
            actions = None
            for k in ac_cands:
                if k and k in h5 and isinstance(h5[k], h5py.Dataset):
                    actions = np.asarray(h5[k], dtype=np.float32)
                    break
            if actions is None:
                actions = np.concatenate([states[1:], states[-1:]], axis=0)

        length = min(len(states), len(actions))
        states, actions = states[:length], actions[:length]

        images: dict[str, np.ndarray] = {}
        for view in camera_views:
            cands = [camera_map[view]] if view in camera_map else [
                f"observations/images/{view}",
                f"observation/{view}/rgb",
                f"observation/images/{view}",
                f"images/{view}",
                view,
            ]
            found = None
            for ck in cands:
                if ck in h5 and isinstance(h5[ck], h5py.Dataset):
                    found = np.asarray(h5[ck][:length], dtype=np.uint8)
                    break
            if found is None:
                raise KeyError(f"Could not find camera view {view!r} in {path} (tried {cands}); pass --camera-map.")
            images[view] = found

        instr = None
        ins_cands = [instruction_key] if instruction_key else [
            "instructions",
            "instruction",
            "language_instruction",
            "seen_instruction",
            "task_instruction",
        ]
        for ik in ins_cands:
            if not ik:
                continue
            if ik in h5:
                node = h5[ik]
                if isinstance(node, h5py.Dataset):
                    instr = _unpack_instruction_value(node[()])
                elif isinstance(node, h5py.Group):
                    for subk in ("seen", "instructions", "instruction", "language_instruction"):
                        if subk in node and isinstance(node[subk], h5py.Dataset):
                            instr = _unpack_instruction_value(node[subk][()])
                            if instr:
                                break
                if instr:
                    break
            if ik in h5.attrs:
                instr = _unpack_instruction_value(h5.attrs[ik])
                if instr:
                    break

        if not instr:
            instr = _find_sibling_instruction_json(path) or default_instruction

    return images, states, actions, instr


def _read_npz_episode(
    path: Path,
    camera_views: list[str],
    camera_map: dict[str, str],
    state_key: str | None,
    action_key: str | None,
    instruction_key: str | None,
    default_instruction: str,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, str]:
    data = np.load(path, allow_pickle=False)
    sk = state_key or ("state" if "state" in data else "qpos")
    ak = action_key or ("action" if "action" in data else "actions")
    states = np.asarray(data[sk], dtype=np.float32)
    actions = np.asarray(data[ak], dtype=np.float32) if ak in data else np.concatenate([states[1:], states[-1:]], axis=0)
    length = min(len(states), len(actions))
    states, actions = states[:length], actions[:length]

    images: dict[str, np.ndarray] = {}
    for view in camera_views:
        ck = camera_map.get(view) or (f"image_{view}" if f"image_{view}" in data else view)
        if ck not in data:
            raise KeyError(f"Missing camera {view!r} (key {ck!r}) in {path} keys {list(data.keys())}")
        images[view] = np.asarray(data[ck][:length], dtype=np.uint8)

    ins_cands = [instruction_key] if instruction_key else ["instructions", "instruction", "language_instruction"]
    instr = None
    for ik in ins_cands:
        if ik and ik in data:
            instr = _unpack_instruction_value(data[ik])
            if instr:
                break
    return images, states, actions, instr or default_instruction


def _discover_episode_files(input_dir: Path) -> list[Path]:
    direct = sorted(
        list(input_dir.glob("*.hdf5")) + list(input_dir.glob("*.h5")) + list(input_dir.glob("*.npz"))
    )
    if direct:
        return direct
    return sorted(
        list(input_dir.rglob("*.hdf5")) + list(input_dir.rglob("*.h5")) + list(input_dir.rglob("*.npz"))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare custom robot episodes (HDF5 / NPZ) for Web-VLA SFT")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory containing .hdf5/.h5 or .npz episode files")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output Web-VLA custom dataset directory")
    parser.add_argument(
        "--embodiment",
        type=str,
        default="single_arm_7dof_joints",
        help=f"Embodiment preset ({', '.join(PRESET_EMBODIMENTS)}) or path to custom embodiment YAML/JSON",
    )
    parser.add_argument("--robot-id", type=str, default=None, help="Optional robot_id override")
    parser.add_argument("--camera-views", type=str, default=None, help="Optional comma-separated camera view names override (e.g. head,wrist)")
    parser.add_argument("--camera-map", type=str, default=None, help="Optional view=key mapping (e.g. head=obs/top,wrist=obs/wrist)")
    parser.add_argument("--state-key", type=str, default=None, help="State array key inside HDF5/NPZ")
    parser.add_argument("--action-key", type=str, default=None, help="Action array key inside HDF5/NPZ")
    parser.add_argument("--instruction-key", type=str, default=None, help="Instruction key inside HDF5/NPZ")
    parser.add_argument("--default-instruction", type=str, default="complete the manipulation task")
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--action-mode", type=str, choices=["rel", "abs"], default=None, help="Optional action_mode override ('rel' default)")
    parser.add_argument("--gripper-mode", type=str, choices=["continuous", "binary"], default=None, help="Optional gripper_mode override ('continuous' default)")
    parser.add_argument("--max-episodes", type=int, default=0, help="Max episodes to convert (0 = all)")
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Overwrite output directory if it exists (pass --no-overwrite to fail instead)",
    )
    args = parser.parse_args()

    if not args.overwrite and args.output_dir.exists():
        raise FileExistsError(f"Output directory {args.output_dir} already exists (--no-overwrite set).")

    cam_views = [v.strip() for v in args.camera_views.split(",") if v.strip()] if args.camera_views else None
    spec = resolve_embodiment(
        args.embodiment,
        robot_id=args.robot_id,
        camera_views=cam_views,
        fps=args.fps,
        action_mode=args.action_mode,
        gripper_mode=args.gripper_mode,
    )
    cam_map = _parse_camera_map(args.camera_map)

    files = _discover_episode_files(args.input_dir)
    if args.max_episodes > 0:
        files = files[: args.max_episodes]
    if not files:
        raise FileNotFoundError(f"No .hdf5, .h5, or .npz episode files found in {args.input_dir}")

    writer = CustomEpisodeWriter(
        args.output_dir,
        camera_views=spec.camera_views,
        fps=spec.fps,
        embodiment=spec,
        overwrite=bool(args.overwrite),
    )
    for ep_file in files:
        if ep_file.suffix == ".npz":
            imgs, states, actions, instr = _read_npz_episode(
                ep_file, spec.camera_views, cam_map, args.state_key, args.action_key, args.instruction_key, args.default_instruction
            )
        else:
            imgs, states, actions, instr = _read_h5_episode(
                ep_file, spec.camera_views, cam_map, args.state_key, args.action_key, args.instruction_key, args.default_instruction
            )
        writer.add_episode(images=imgs, states=states, actions=actions, instruction=instr)

    manifest_path = writer.finalize()
    print(
        f"[prepare] Converted {len(files)} episodes for embodiment '{spec.name}' "
        f"(state_dim={spec.state_dim}, action_dim={spec.action_dim}, cameras={spec.camera_views}) -> {manifest_path}"
    )


if __name__ == "__main__":
    main()
