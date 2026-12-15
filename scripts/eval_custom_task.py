#!/usr/bin/env python3
"""Run closed-loop evaluation on ANY user-defined custom environment (`BaseCustomEvalEnv`).

Supports BOTH:
  - In-process GPU inference: `--ckpt results/checkpoints/<run>/checkpoints/steps_<N>_pytorch_model.pt`
  - Remote WebSocket inference: `--host 127.0.0.1 --port 5694` (zero PyTorch required in simulator env!)

Usage:
  python scripts/eval_custom_task.py \
      --env examples/custom_task/dummy_franka_env.py:DummyFrankaReachEnv \
      --ckpt results/checkpoints/my_franka_sft/checkpoints/steps_10000_pytorch_model.pt \
      --num-episodes 20 \
      --output-json results/eval_franka.json
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_env_class(spec: str):
    if ":" not in spec:
        raise ValueError(f"--env must have format 'module_or_file.py:ClassName', got {spec!r}")
    mod_part, cls_name = spec.split(":", 1)
    p = Path(mod_part)
    if p.is_file():
        mod_spec = importlib.util.spec_from_file_location("custom_user_env_mod", str(p.resolve()))
        module = importlib.util.module_from_spec(mod_spec)
        assert mod_spec and mod_spec.loader
        mod_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(mod_part)
    return getattr(module, cls_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Web-VLA on a custom task environment")
    parser.add_argument("--env", type=str, required=True, help="Environment class 'path/to/my_env.py:MyEnvClass' or 'pkg.mod:MyEnvClass'")
    parser.add_argument("--ckpt", type=Path, default=None, help="Local SFT checkpoint .pt (omit if using --host/--port remote server)")
    parser.add_argument("--host", type=str, default=None, help="Remote WebSocket policy server host")
    parser.add_argument("--port", type=int, default=5694, help="Remote WebSocket policy server port")
    parser.add_argument("--execute-horizon", type=int, default=16)
    parser.add_argument("--num-episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--scene-seed", type=int, default=0)
    parser.add_argument("--model-seed", type=int, default=44)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    if args.ckpt is None and not args.host:
        raise ValueError("Provide either --ckpt (in-process GPU policy) OR --host/--port (remote WebSocket policy server).")

    if args.ckpt is not None:
        from web_vla.policy import WebVLAPolicy

        controller = WebVLAPolicy.from_pretrained(
            args.ckpt,
            execute_horizon=args.execute_horizon,
            seed=args.model_seed,
        )
        mode_desc = f"local:{args.ckpt}"
    else:
        from web_vla.client import WebVLARemoteClient

        controller = WebVLARemoteClient(host=args.host, port=args.port)
        mode_desc = f"ws://{args.host}:{args.port}"

    env_cls = _load_env_class(args.env)
    env = env_cls()
    max_steps = int(args.max_steps or getattr(env, "max_episode_steps", 200))

    episodes_log = []
    wins = 0
    t0 = time.time()
    try:
        for ep_idx in range(args.num_episodes):
            controller.reset()
            obs = env.reset(seed=args.scene_seed + ep_idx, episode_idx=ep_idx)
            ep_success = False
            steps_taken = 0
            for _ in range(max_steps):
                action = controller.step(
                    images=obs["images"],
                    state=obs["state"],
                    instruction=obs["instruction"],
                    execute_horizon=args.execute_horizon,
                )
                obs, success, done, _info = env.step(action)
                steps_taken += 1
                if success:
                    ep_success = True
                if done or ep_success:
                    break
            wins += int(ep_success)
            episodes_log.append({"episode_idx": ep_idx, "success": bool(ep_success), "steps": steps_taken})
            print(
                f"[eval] Episode {ep_idx + 1}/{args.num_episodes}: success={ep_success} "
                f"(steps={steps_taken}) | running={wins}/{ep_idx + 1} ({100.0 * wins / (ep_idx + 1):.1f}%)",
                flush=True,
            )
    finally:
        env.close()
        if hasattr(controller, "close"):
            controller.close()

    summary = {
        "env": args.env,
        "policy": mode_desc,
        "num_episodes": args.num_episodes,
        "successes": wins,
        "success_rate": wins / max(1, args.num_episodes),
        "elapsed_sec": round(time.time() - t0, 2),
        "episodes": episodes_log,
    }
    print(
        f"[eval-done] {wins}/{args.num_episodes} ({100.0 * summary['success_rate']:.2f}%) in {summary['elapsed_sec']}s",
        flush=True,
    )
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
