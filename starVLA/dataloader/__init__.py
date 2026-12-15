import json
from pathlib import Path
from accelerate.logging import get_logger
import numpy as np

logger = get_logger(__name__)


def _to_json_compatible(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _to_json_compatible(sub_value) for key, sub_value in value.items()}
    if isinstance(value, list):
        return [_to_json_compatible(item) for item in value]
    return value


def save_dataset_statistics(dataset_statistics, run_dir):
    """Saves a `dataset_statistics.json` file."""
    out_path = Path(run_dir) / "dataset_statistics.json"
    with open(out_path, "w", encoding="utf-8") as f_json:
        json.dump(_to_json_compatible(dataset_statistics), f_json, indent=2)
    logger.info(f"Saved dataset statistics file at path {out_path}")


def build_dataloader(cfg, dataset_py="custom_sft_dataset", statistics_output_dir=None):
    if dataset_py == "custom_sft_dataset":
        from web_vla.custom_dataset import build_custom_sft_dataloader

        return build_custom_sft_dataloader(cfg, statistics_output_dir=statistics_output_dir)
    raise ValueError(
        f"Unsupported dataset_py={dataset_py!r} in webvla; expected 'custom_sft_dataset'."
    )
