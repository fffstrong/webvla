#!/usr/bin/env python3
"""Standalone inference script using `WebVLAPolicy` (supports ANY custom embodiment & camera count)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from web_vla.policy import WebVLAPolicy  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone Web-VLA inference for any fine-tuned checkpoint")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to SFT checkpoint steps_*_pytorch_model.pt")
    parser.add_argument("--images", type=str, default=None, help="Optional comma-separated image file paths in camera_views order")
    parser.add_argument("--state", type=str, default=None, help="Optional comma-separated robot state floats matching embodiment state_dim")
    parser.add_argument("--instruction", type=str, default="pick up the target object", help="Natural language task instruction")
    parser.add_argument("--execute-horizon", type=int, default=16)
    parser.add_argument("--num-ddim-steps", type=int, default=20)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    policy = WebVLAPolicy.from_pretrained(
        args.ckpt,
        execute_horizon=args.execute_horizon,
        num_ddim_steps=args.num_ddim_steps,
        cfg_scale=args.cfg_scale,
        seed=args.seed,
    )
    emb = policy.embodiment

    if args.images:
        paths = [Path(p.strip()) for p in args.images.split(",") if p.strip()]
        imgs = [np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) for p in paths]
    else:
        rng = np.random.default_rng(args.seed)
        imgs = [rng.integers(0, 255, size=(224, 224, 3), dtype=np.uint8) for _ in range(emb.num_cameras)]

    if args.state:
        state = np.asarray([float(x) for x in args.state.split(",")], dtype=np.float32)
    else:
        state = np.zeros((emb.state_dim,), dtype=np.float32)

    actions = policy.predict(
        images=imgs,
        state=state,
        instruction=args.instruction,
        execute_horizon=args.execute_horizon,
    )
    print(f"[inference] Checkpoint: {args.ckpt}")
    print(f"[inference] Embodiment: {emb.name} (robot_id={emb.robot_id}, expert_id={emb.action_expert_id}, cameras={emb.camera_views})")
    print(f"[inference] Predicted physical action chunk shape: {actions.shape}")
    print(f"[inference] Step-0 action ({emb.action_dim}-DoF): {np.round(actions[0], 5).tolist()}")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "checkpoint": str(args.ckpt),
            "embodiment": emb.to_dict(),
            "instruction": args.instruction,
            "actions": actions.tolist(),
        }
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[inference] Saved action chunk JSON -> {args.output_json}")


if __name__ == "__main__":
    main()
