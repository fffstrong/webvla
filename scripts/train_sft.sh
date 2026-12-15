#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_YAML="${CONFIG_YAML:-${REPO_ROOT}/configs/custom_sft.yaml}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data/my_custom_task}"
BASE_CKPT="${BASE_CKPT:-${REPO_ROOT}/weights/base/weights.pt}"
RESUME_SFT_CKPT="${RESUME_SFT_CKPT:-}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
NUM_PROCESSES=$(awk -F',' '{print NF}' <<< "${GPUS}")

CKPT_ARGS=()
if [[ -n "${RESUME_SFT_CKPT}" ]]; then
    if [[ ! -f "${RESUME_SFT_CKPT}" ]]; then
        echo "[train] Missing resume SFT checkpoint: ${RESUME_SFT_CKPT}" >&2
        exit 1
    fi
    CKPT_ARGS=(--resume_sft_checkpoint "${RESUME_SFT_CKPT}")
else
    if [[ ! -e "${BASE_CKPT}" ]]; then
        echo "[train] Missing Web-VLA foundation checkpoint: ${BASE_CKPT}" >&2
        echo "[train] Run: python scripts/download_weights.py" >&2
        exit 1
    fi
    CKPT_ARGS=(--base_checkpoint "${BASE_CKPT}")
fi

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${GPUS}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NO_ALBUMENTATIONS_UPDATE=1

cd "${REPO_ROOT}"
exec "${PYTHON:-python}" -m accelerate.commands.launch \
    --num_processes "${NUM_PROCESSES}" \
    --num_machines 1 \
    --mixed_precision bf16 \
    --dynamo_backend no \
    starVLA/training/train_downstream_sft.py \
    --config_yaml "${CONFIG_YAML}" \
    "${CKPT_ARGS[@]}" \
    --data_root_dir "${DATA_ROOT}" \
    "$@"
