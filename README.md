<div align="center">

# Web-VLA: Pretraining Generalist Vision-Language-Action Models on In-the-Wild Internet Videos

<p>
  <a href="https://fffstrong.github.io/Web-VLA/"><img src="https://img.shields.io/badge/Project_Page-Web--VLA-2b6cb0?style=flat-square" alt="Project Page"/></a>
  <a href="#"><img src="https://img.shields.io/badge/arXiv-Coming_Soon-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"/></a>
  <a href="#"><img src="https://img.shields.io/badge/Paper-PDF-4a5568?style=flat-square" alt="Paper PDF"/></a>
  <a href="https://huggingface.co/fffstrong/base-weights"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Base_Weights-Hugging_Face-ffb000?style=flat-square" alt="Base Weights"/></a>
  <a href="https://github.com/fffstrong/webvla-robotwin"><img src="https://img.shields.io/badge/RoboTwin_2.0-Benchmark_Suite-2f855a?style=flat-square" alt="RoboTwin 2.0"/></a>
</p>

<p>
  <a href="https://fffstrong.github.io/Web-VLA/"><b>🌐 Project Page</b></a> &nbsp;|&nbsp;
  <a href="#"><b>📄 Paper</b></a> &nbsp;|&nbsp;
  <a href="#"><b>📚 arXiv</b></a> &nbsp;|&nbsp;
  <a href="https://huggingface.co/fffstrong/base-weights"><b>🤗 Base Weights</b></a> &nbsp;|&nbsp;
  <a href="https://github.com/fffstrong/webvla-robotwin"><b>🤖 RoboTwin 2.0 Reproduction</b></a>
</p>

<img src="assets/teaser.png" alt="Web-VLA Overview" width="100%"/>

</div>

---

Official repository for **Web-VLA** downstream supervised fine-tuning (SFT) and closed-loop inference from the foundation checkpoint ([`fffstrong/base-weights`](https://huggingface.co/fffstrong/base-weights)).

---

## 1. Environment Installation

```bash
git clone https://github.com/fffstrong/webvla.git
cd webvla

conda create -n webvla python=3.10 ffmpeg -c conda-forge -y
conda activate webvla
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e . --no-deps

# Download foundation weights (`weights/base/config.json` + `weights/base/weights.pt`):
python scripts/download_weights.py

# Optional 1-command self-test (synthetic data -> 2-step SFT -> closed-loop inference):
bash scripts/quickstart.sh
```

---

## 2. Training (SFT)

### Prepare Dataset

Convert existing HDF5 / NPZ demonstrations into Web-VLA training episodes (builtin presets under `configs/embodiments/`: `single_arm_7dof_joints`, `single_arm_6dof_joints`, `single_arm_eef`, `dual_arm_6dof_joints`, `dual_arm_7dof_joints`, `dual_arm_eef`, or a custom YAML):

```bash
python scripts/prepare_custom_data.py \
    --input-dir /path/to/raw_hdf5_or_npz \
    --output-dir data/my_task \
    --embodiment single_arm_7dof_joints \
    --state-key observations/qpos \
    --action-key action \
    --camera-map head=observations/images/head,wrist=observations/images/wrist
```

### Run Fine-Tuning

```bash
DATA_ROOT=data/my_task \
GPUS=0,1,2,3,4,5,6,7 \
bash scripts/train_sft.sh \
    --embodiment single_arm_7dof_joints \
    --run_id my_task_sft \
    --max_train_steps 20000 \
    --save_interval 5000
```

*(For single 24 GB GPU fine-tuning, add `CONFIG_YAML=configs/low_vram_24gb_sft.yaml GPUS=0`.)*

---

## 3. Inference

### CLI Inference

```bash
python scripts/run_inference.py \
    --ckpt results/checkpoints/my_task_sft/checkpoints/steps_20000_pytorch_model.pt \
    --instruction "pick up the red mug"
```

### Python Inference

```python
from web_vla import WebVLAPolicy

policy = WebVLAPolicy.from_pretrained(
    "results/checkpoints/my_task_sft/checkpoints/steps_20000_pytorch_model.pt",
    device="cuda",
    dtype="bf16",
    execute_horizon=16,
)

# Predict an action chunk `[16, D_action]`:
action_chunk = policy.predict(
    images={"head": head_rgb, "wrist": wrist_rgb},
    state=current_state,
    instruction="pick up the red mug",
)
```

*(For decoupled WebSocket serving across separate simulator environments, run `bash scripts/serve_policy.sh <ckpt_path> 5694 0 44` and query with `web_vla.client.WebVLARemoteClient`.)*

---

## Acknowledgements

Our codebase builds upon [VITRA](https://github.com/microsoft/VITRA) and [StarVLA](https://github.com/StarVLA/starVLA). We sincerely thank their authors for open-sourcing their great works.

## License

Released under the [Apache-2.0 License](LICENSE). Third-party open-source attributions are listed in [NOTICE](NOTICE).
