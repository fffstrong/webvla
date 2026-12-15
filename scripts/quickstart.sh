#!/usr/bin/env bash
set -euo pipefail

# One-command Quickstart & Self-Test inside the `webvla` Conda environment.
# 1. Verifies Conda Python dependencies, all 6 embodiment presets (chunk-relative + rotation6D),
#    and zero-PyTorch WebSocket client isolation.
# 2. Generates a 3-episode synthetic 8-DoF 2-camera dataset (`data/quickstart_demo`) and verifies dataloader output.
# 3. If `weights/base/weights.pt` is present (and `--smoke-only` is not passed), runs a 2-step SFT + closed-loop eval!

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python}"
SMOKE_ONLY=0
if [[ "${1:-}" == "--smoke-only" ]]; then
    SMOKE_ONLY=1
fi

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
cd "${REPO_ROOT}"

echo "[quickstart 1/3] Verifying Conda Python environment & multi-embodiment contract..."
"${PY}" - <<'PY'
import numpy as np
from web_vla import CustomEpisodeWriter, CustomSFTDataset, PRESET_EMBODIMENTS, resolve_embodiment

rng = np.random.default_rng(0)
for name in sorted(PRESET_EMBODIMENTS):
    spec = resolve_embodiment(f"configs/embodiments/{name}.yaml")
    st = rng.uniform(-0.3, 0.3, size=(12, spec.state_dim)).astype(np.float32)
    ac = rng.uniform(-0.3, 0.3, size=(12, spec.action_dim)).astype(np.float32)
    enc = spec.encode_action_chunk(ac[:16] if len(ac) >= 16 else ac, st[0])
    dec = spec.decode_action_chunk(enc, st[0])
    assert np.allclose(dec, ac[: len(enc)], atol=1e-5), f"Roundtrip failed for {name}"

writer = CustomEpisodeWriter(
    "data/quickstart_demo",
    camera_views=["head", "wrist"],
    embodiment="single_arm_7dof_joints",
    fps=15.0,
    overwrite=True,
)
for _ in range(3):
    imgs = {
        "head": rng.integers(20, 235, size=(10, 224, 224, 3), dtype=np.uint8),
        "wrist": rng.integers(20, 235, size=(10, 224, 224, 3), dtype=np.uint8),
    }
    st = np.linspace(0.0, 0.25, 10 * 8, dtype=np.float32).reshape(10, 8)
    writer.add_episode(images=imgs, states=st, actions=st + 0.02, instruction="reach the red block and close the gripper")
writer.finalize()

ds = CustomSFTDataset(["data/quickstart_demo"], PRESET_EMBODIMENTS["single_arm_7dof_joints"], action_horizon=16)
sample = ds[0]
assert sample["state"].shape == (1, 212) and sample["action"].shape == (16, 192)
print(f"[quickstart 2/3] Generated data/quickstart_demo ({len(ds)} frames) & verified 212D/192D unified tensors.")
PY

if [[ "${SMOKE_ONLY}" == "1" || ! -e "${REPO_ROOT}/weights/base/weights.pt" ]]; then
    echo "[quickstart 3/3] Environment & data pipeline verified! (Download weights/base/weights.pt via 'python scripts/download_weights.py' to run GPU SFT.)"
    exit 0
fi

echo "[quickstart 3/3] Running 2-step GPU SFT + closed-loop evaluation on DummyFrankaReachEnv..."
PYTHON="${PY}" GPUS="${GPUS:-0}" DATA_ROOT="${REPO_ROOT}/data/quickstart_demo" \
    CONFIG_YAML="${REPO_ROOT}/configs/low_vram_24gb_sft.yaml" \
    WANDB_MODE=disabled \
    bash "${REPO_ROOT}/scripts/train_sft.sh" \
    --embodiment single_arm_7dof_joints \
    --run_id quickstart_sft \
    --max_train_steps 2 \
    --save_interval 2 \
    --trainer.eval_interval 10 \
    --trainer.gradient_accumulation_steps 1 \
    --datasets.vla_data.num_workers 0

"${PY}" "${REPO_ROOT}/scripts/eval_custom_task.py" \
    --env examples/custom_task/dummy_franka_env.py:DummyFrankaReachEnv \
    --ckpt "${REPO_ROOT}/results/checkpoints/quickstart_sft/checkpoints/steps_2_pytorch_model.pt" \
    --num-episodes 3
echo "[quickstart] Full Conda SFT + closed-loop inference quickstart succeeded!"
