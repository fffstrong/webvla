"""Read local SFT checkpoint configuration and normalization statistics."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from omegaconf import OmegaConf

overwatch = logging.getLogger(__name__)


def resolve_checkpoint_run_dir(checkpoint_pt: Path) -> Path:
    """Resolve the metadata directory containing `config.yaml` and `dataset_statistics.json`.

    Supports both standard training layouts (`<run_dir>/checkpoints/steps_*_pytorch_model.pt`
    or `<run_dir>/final_model/pytorch_model.pt`) and flat single-folder exports
    (`<dir>/model.pt` alongside `<dir>/config.yaml`).
    """
    if (checkpoint_pt.parent / "config.yaml").is_file() or (
        checkpoint_pt.parent / "dataset_statistics.json"
    ).is_file():
        return checkpoint_pt.parent
    if (checkpoint_pt.parent / "config.json").is_file() and checkpoint_pt.name == "weights.pt":
        raise ValueError(
            f"`{checkpoint_pt}` is the multi-embodiment Web-VLA foundation checkpoint "
            "(it has no target-robot `dataset_statistics.json`). "
            "Fine-tune it on your target robot dataset first via `bash scripts/train_sft.sh`, "
            "then run inference on `results/checkpoints/<run_id>/checkpoints/steps_<N>_pytorch_model.pt`."
        )
    return checkpoint_pt.parents[1]


def read_mode_config(pretrained_checkpoint):
    """Load `(vla_cfg, norm_stats)` adjacent to a fine-tuned `.pt` / `.safetensors` checkpoint."""
    if not os.path.isfile(pretrained_checkpoint):
        overwatch.error(f"Checkpoint `{pretrained_checkpoint}` does not exist.")
        raise FileNotFoundError(f"Checkpoint `{pretrained_checkpoint}` does not exist.")

    checkpoint_pt = Path(pretrained_checkpoint).expanduser().resolve()
    if checkpoint_pt.suffix not in {".pt", ".safetensors"}:
        raise ValueError(f"Expected a .pt or .safetensors checkpoint file, got {checkpoint_pt}")

    run_dir = resolve_checkpoint_run_dir(checkpoint_pt)
    config_yaml = run_dir / "config.yaml"
    dataset_statistics_json = run_dir / "dataset_statistics.json"
    if not config_yaml.is_file():
        raise FileNotFoundError(f"Missing `config.yaml` in checkpoint directory `{run_dir}`.")
    if not dataset_statistics_json.is_file():
        raise FileNotFoundError(f"Missing `dataset_statistics.json` in checkpoint directory `{run_dir}`.")

    ocfg = OmegaConf.load(str(config_yaml))
    global_cfg = OmegaConf.to_container(ocfg, resolve=True)

    with open(dataset_statistics_json, "r", encoding="utf-8") as f:
        norm_stats = json.load(f)
    return global_cfg, norm_stats
