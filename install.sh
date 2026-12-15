#!/usr/bin/env bash
set -euo pipefail

# Standard Conda environment installer for Web-VLA (`webvla`).
# Usage:
#   Option A (1-step create + install Conda env `webvla`):
#       bash install.sh webvla
#       conda activate webvla
#
#   Option B (install into your currently activated Conda env):
#       conda create -n webvla python=3.10 ffmpeg -c conda-forge -y
#       conda activate webvla
#       bash install.sh
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REQUESTED_ENV="${1:-}"

if [[ -n "${REQUESTED_ENV}" && -x "${REQUESTED_ENV}" && -f "${REQUESTED_ENV}" ]]; then
    PY="${REQUESTED_ENV}"
elif command -v conda >/dev/null 2>&1 && [[ "${USE_CURRENT_PYTHON:-0}" != "1" ]]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    if [[ -n "${REQUESTED_ENV}" ]]; then
        ENV_NAME="${REQUESTED_ENV}"
    elif [[ -n "${CONDA_DEFAULT_ENV:-}" && "${CONDA_DEFAULT_ENV}" != "base" ]]; then
        ENV_NAME="${CONDA_DEFAULT_ENV}"
    else
        ENV_NAME="webvla"
    fi
    if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
        echo "[install] Creating Conda environment '${ENV_NAME}' (python=3.10, ffmpeg)..."
        conda create -y -n "${ENV_NAME}" python=3.10 ffmpeg -c conda-forge
    fi
    conda activate "${ENV_NAME}"
    PY="python"
else
    PY="${PYTHON:-python3}"
fi

"${PY}" -m pip install --upgrade pip
"${PY}" -m pip install -r "${REPO_ROOT}/requirements.txt"
"${PY}" -m pip install -e "${REPO_ROOT}" --no-deps
"${PY}" -c "import torch, transformers, accelerate, web_vla; print(f'[install] Verified webvla with PyTorch {torch.__version__} ({torch.cuda.is_available()=})')"
echo "[install] Web-VLA installed successfully in $(${PY} -c 'import sys; print(sys.executable)')."
