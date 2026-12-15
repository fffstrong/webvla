"""Downstream SFT trainer continuing from the Web-VLA foundation checkpoint for any custom embodiment."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from omegaconf import OmegaConf
import torch

from web_vla.embodiment import resolve_embodiment


def load_strict_sft_weights(model, checkpoint_path, reload_modules=None, **options):
    """Load an already-SFT'd Web-VLA checkpoint strictly with mmap=True."""
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"[SFT] Strictly loaded {len(state)} downstream SFT tensors from {checkpoint_path}", flush=True)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Web-VLA Downstream SFT Trainer")
    parser.add_argument("--config_yaml", type=str, required=True, help="Path to downstream SFT YAML configuration")
    parser.add_argument(
        "--base_checkpoint",
        type=str,
        default=None,
        help="Path to foundation weights.pt (or directory containing weights.pt + config.json)",
    )
    parser.add_argument(
        "--resume_sft_checkpoint",
        type=str,
        default=None,
        help="Optional path to an already-SFT'd steps_*_pytorch_model.pt checkpoint to continue SFT from",
    )
    parser.add_argument(
        "--embodiment",
        type=str,
        default=None,
        help="Embodiment preset (single_arm_7dof_joints, single_arm_6dof_joints, single_arm_eef, dual_arm_6dof_joints, dual_arm_7dof_joints, dual_arm_eef) or custom YAML path",
    )
    parser.add_argument("--robot_id", type=str, default=None, help="Optional robot_id override")
    parser.add_argument("--camera_views", type=str, default=None, help="Optional comma-separated camera view names (e.g. head,wrist)")
    parser.add_argument("--fps", type=float, default=None, help="Optional control FPS override for prompt")
    parser.add_argument("--action_mode", type=str, choices=["rel", "abs"], default=None, help="Override action_mode ('rel' default, or 'abs')")
    parser.add_argument("--gripper_mode", type=str, choices=["continuous", "binary"], default=None, help="Override gripper_mode ('continuous' default, or 'binary')")
    parser.add_argument("--data_root_dir", type=str, default=None, help="Dataset folder (or comma-separated dataset folders for multi-task SFT)")
    parser.add_argument("--action_horizon", type=int, default=None, help="Override target action horizon (native=16, or e.g. 50)")
    parser.add_argument("--action_expert_id", type=int, default=None, help="Override action_expert_id (1..6)")
    parser.add_argument("--run_root_dir", type=str, default=None, help="Override run_root_dir")
    parser.add_argument("--run_id", type=str, default=None, help="Override run_id")
    parser.add_argument("--max_train_steps", type=int, default=None, help="Override trainer.max_train_steps")
    parser.add_argument("--save_interval", type=int, default=None, help="Override trainer.save_interval")
    parser.add_argument("--per_device_batch_size", type=int, default=None, help="Override datasets.vla_data.per_device_batch_size")
    parser.add_argument("--seed", type=int, default=None, help="Override training seed")
    args, extra = parser.parse_known_args()

    if args.base_checkpoint and args.resume_sft_checkpoint:
        raise ValueError("Pass either --base_checkpoint (foundation weights.pt) OR --resume_sft_checkpoint, not both.")

    cfg = OmegaConf.load(args.config_yaml)
    cfg.config_yaml = str(Path(args.config_yaml).resolve())

    if args.base_checkpoint is not None:
        cfg.framework.web_vla.pretrained_checkpoint = args.base_checkpoint
        cfg.trainer.pretrained_checkpoint = None
    if args.resume_sft_checkpoint is not None:
        cfg.trainer.pretrained_checkpoint = args.resume_sft_checkpoint
        cfg.framework.web_vla.pretrained_checkpoint = None

    if args.data_root_dir is not None:
        cfg.datasets.vla_data.data_root_dir = args.data_root_dir

    if args.action_horizon is not None:
        h = int(args.action_horizon)
        if h < 1:
            raise ValueError(f"--action_horizon must be >= 1, got {h}")
        cfg.framework.action_model.action_horizon = h
        cfg.framework.action_model.future_action_window_size = h - 1

    if args.run_root_dir is not None:
        cfg.run_root_dir = args.run_root_dir
    if args.run_id is not None:
        cfg.run_id = args.run_id
    if args.max_train_steps is not None:
        cfg.trainer.max_train_steps = int(args.max_train_steps)
    if args.save_interval is not None:
        cfg.trainer.save_interval = int(args.save_interval)
    if args.per_device_batch_size is not None:
        cfg.datasets.vla_data.per_device_batch_size = int(args.per_device_batch_size)
    if args.seed is not None:
        cfg.seed = int(args.seed)

    dotlist = []
    idx = 0
    while idx < len(extra):
        tok = extra[idx]
        if tok.startswith("--") and "=" in tok:
            dotlist.append(tok[2:])
            idx += 1
        elif tok.startswith("--") and idx + 1 < len(extra) and not extra[idx + 1].startswith("--"):
            dotlist.append(f"{tok[2:]}={extra[idx + 1]}")
            idx += 2
        elif "=" in tok and not tok.startswith("-"):
            dotlist.append(tok)
            idx += 1
        else:
            raise ValueError(f"Unrecognized override argument: {tok}")
    if dotlist:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(dotlist))

    cam_override = [v.strip() for v in args.camera_views.split(",") if v.strip()] if args.camera_views else None
    emb_src = args.embodiment or (
        OmegaConf.to_container(cfg.embodiment, resolve=True)
        if hasattr(cfg, "embodiment") and cfg.embodiment
        else "single_arm_7dof_joints"
    )
    spec = resolve_embodiment(
        emb_src,
        robot_id=args.robot_id,
        camera_views=cam_override,
        fps=args.fps,
        action_expert_id=args.action_expert_id,
        action_mode=args.action_mode,
        gripper_mode=args.gripper_mode,
    )
    cfg.embodiment = OmegaConf.create(spec.to_dict())
    cfg.framework.web_vla.robot_id = spec.robot_id
    cfg.framework.web_vla.action_expert_id = spec.action_expert_id
    cfg.framework.web_vla.camera_views = list(spec.camera_views)
    cfg.framework.web_vla.prompt_fps = float(spec.fps)
    cfg.framework.web_vla.state_slots = list(spec.state_slots)
    cfg.framework.web_vla.action_slots = list(spec.action_slots)
    if cfg.framework.web_vla.get("default_fov", None) is None:
        cfg.framework.web_vla.default_fov = [0.0, 0.0]
    if not cfg.datasets.vla_data.get("data_mix"):
        cfg.datasets.vla_data.data_mix = spec.name

    target_horizon = int(cfg.framework.action_model.future_action_window_size) + 1
    cfg.framework.action_model.action_horizon = target_horizon
    cfg.datasets.vla_data.action_horizon = target_horizon

    from starVLA.training import train_starvla as trainer

    if cfg.trainer.get("pretrained_checkpoint"):
        trainer.VLATrainer.load_pretrained_backbones = staticmethod(load_strict_sft_weights)

    if int(os.environ.get("RANK", "0")) == 0:
        init_src = cfg.framework.web_vla.get("pretrained_checkpoint") or cfg.trainer.get("pretrained_checkpoint")
        print(
            f"[SFT] Initializing downstream SFT from: {init_src} "
            f"(embodiment={spec.name}, action_mode={spec.action_mode}, gripper_mode={spec.gripper_mode}, "
            f"action_horizon={target_horizon}, robot_id={spec.robot_id}, action_expert_id={spec.action_expert_id}, "
            f"fov={list(cfg.framework.web_vla.default_fov)})",
            flush=True,
        )

    trainer.main(cfg)


if __name__ == "__main__":
    main()
