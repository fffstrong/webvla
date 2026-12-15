#!/usr/bin/env bash
set -euo pipefail

# Launch the universal Web-VLA WebSocket policy server (supports ANY custom embodiment).
# Usage: bash scripts/serve_policy.sh <sft_ckpt_pt> [port] [gpu_id] [model_seed]
CKPT_PATH="${1:?Usage: bash scripts/serve_policy.sh <sft_ckpt_pt> [port] [gpu_id] [model_seed]}"
PORT="${2:-5694}"
GPU_ID="${3:-0}"
MODEL_SEED="${4:-44}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
exec "${PYTHON:-python}" "${REPO_ROOT}/scripts/policy_server.py" \
    --ckpt "$(realpath "${CKPT_PATH}")" \
    --port "${PORT}" \
    --seed "${MODEL_SEED}"
