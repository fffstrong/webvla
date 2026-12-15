from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import random
import sys
from typing import List, Optional

import numpy as np
from PIL import Image, ImageEnhance
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from deployment.model_server.tools.image_tools import to_pil_preserve
from starVLA.model.framework.base_framework import baseframework
from starVLA.model.framework.share_tools import merge_framework_config
from starVLA.model.tools import FRAMEWORK_REGISTRY
from starVLA.training.trainer_utils import initialize_overwatch
from starVLA.utils.unified_prompt import ACTION_SLOTS, STATE_SLOTS, instruction_prompt

logger = initialize_overwatch(__name__)

WEB_VLA_UNIFIED_ACTION_DIM = 192
WEB_VLA_UNIFIED_STATE_DIM = 212
WEB_VLA_DEFAULT_ROBOT_SLOT_START = 102
WEB_VLA_DEFAULT_ROBOT_SLOT_END = 116


@dataclass
class WebVLAPaliGemmaDefaultConfig:
    name: str = "WebVLAPaliGemma"

    web_vla: dict = field(
        default_factory=lambda: {
            "source_root": str(Path(__file__).resolve().parents[4]),
            "pretrained_checkpoint": None,
            "strict_pretrained": True,
            "pretrained_resize_positional_embedding": True,
            "base_vlm": "google/paligemma2-3b-mix-224",
            "use_bf16": True,
            "use_fov": True,
            "default_fov": [0.0, 0.0],
            "use_state": "DiT",
            "state_mode": "on",
            "freeze_option": "full_finetune",
            "untied_cognition_token": True,
            "cognition_token_id": 10,
            "num_action_experts": 7,
            "action_expert_id": 2,
            "robot_id": "single_arm_7dof_2camera",
            "camera_views": ["head", "wrist"],
            "prompt_fps": 15.0,
            "use_first_image_only": False,
            "attention_backend": "eager",
        }
    )

    action_model: dict = field(
        default_factory=lambda: {
            "model_type": "DiT-B",
            "token_size": 2304,
            "action_dim": WEB_VLA_UNIFIED_ACTION_DIM,
            "state_dim": WEB_VLA_UNIFIED_STATE_DIM,
            "future_action_window_size": 15,
            "action_horizon": 16,
            "past_action_window_size": 0,
            "repeated_diffusion_steps": 8,
        }
    )

    obs_image_size: Optional[list] = None
    image_augmentation: dict = field(
        default_factory=lambda: {
            "enabled": False,
            "random_crop_scale": [0.95, 1.0],
            "brightness": 0.08,
            "contrast": 0.08,
            "saturation": 0.05,
            "hue": 0.0,
            "rgb_gain": 0.0,
            "rotation_degrees": 0.0,
        }
    )


def _to_container(value):
    try:
        from omegaconf import OmegaConf

        return OmegaConf.to_container(value, resolve=True)
    except Exception:
        if hasattr(value, "to_dict"):
            return value.to_dict()
        if hasattr(value, "__dict__"):
            return dict(value.__dict__)
        return value


def _ensure_web_vla_importable(source_root: str) -> None:
    source_root = str(Path(source_root).expanduser())
    if source_root and source_root not in sys.path:
        sys.path.insert(0, source_root)


def _normalize_state_mode(value) -> str:
    if value is None:
        return "null_state"
    normalized = str(value).strip().lower().replace("-", "_")
    if normalized in {"on", "real", "enabled", "true", "1"}:
        return "on"
    if normalized in {"null", "null_state", "off", "disabled", "false", "0", "none"}:
        return "null_state"
    raise ValueError(f"Unsupported framework.web_vla.state_mode={value!r}; expected 'on' or 'null'.")


def _resolve_checkpoint(path: str | os.PathLike | None) -> Path | None:
    if path is None or str(path) == "":
        return None
    checkpoint = Path(path).expanduser()
    if checkpoint.is_dir():
        weights = checkpoint / "weights.pt"
        if weights.exists():
            return weights
    return checkpoint


def _load_web_vla_checkpoint_state_dict(checkpoint: Path) -> dict:
    try:
        state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    except TypeError:
        state = torch.load(checkpoint, map_location="cpu")

    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    elif isinstance(state, dict) and "model" in state:
        state = state["model"]
    if not isinstance(state, dict):
        raise TypeError(f"Expected a state-dict checkpoint at {checkpoint}, got {type(state)!r}.")
    return state


def _set_config_value(container, key: str, value) -> None:
    try:
        container[key] = value
        return
    except Exception:
        pass
    setattr(container, key, value)


def _normalize_paligemma_attention_backend(value) -> str:
    backend = str(value or "eager").strip().lower()
    aliases = {
        "": "eager",
        "default": "eager",
        "eager": "eager",
        "flash_attention_2_bidirectional": "flash_attention_2_bidirectional",
        "flash_attention_2_bidir": "flash_attention_2_bidirectional",
    }
    try:
        return aliases[backend]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported framework.web_vla.attention_backend={value!r}; "
            "expected 'eager' or 'flash_attention_2_bidirectional'."
        ) from exc


@FRAMEWORK_REGISTRY.register("WebVLAPaliGemma")
class WebVLA_PaliGemma_Framework(baseframework):
    """Framework wrapper for Web-VLA (`PaliGemma-2-3B` + `DiT-B`, 212-D state / 192-D action)."""

    def __init__(self, config: Optional[dict] = None, **kwargs) -> None:
        super().__init__()
        self.config = merge_framework_config(WebVLAPaliGemmaDefaultConfig, config)
        self.state_mode = _normalize_state_mode(self.config.framework.web_vla.get("state_mode", "on"))
        _set_config_value(self.config.framework.web_vla, "state_mode", self.state_mode)

        env_attention_backend = os.getenv("WEB_VLA_PALIGEMMA_ATTENTION_BACKEND", "").strip()
        configured_attention_backend = self.config.framework.web_vla.get("attention_backend", "eager")
        if env_attention_backend:
            configured_attention_backend = env_attention_backend
        self.attention_backend = _normalize_paligemma_attention_backend(configured_attention_backend)
        _set_config_value(self.config.framework.web_vla, "attention_backend", self.attention_backend)

        source_root = self.config.framework.web_vla.get("source_root")
        _ensure_web_vla_importable(source_root)
        from web_vla.models.vla.web_vla_paligemma import WebVLA_Paligemma

        self.web_vla = WebVLA_Paligemma(
            configs=self._build_web_vla_configs(),
            train_setup_configs={"freeze_option": self.config.framework.web_vla.freeze_option},
            act_model_configs=self._build_web_vla_action_configs(),
            fwd_pred_next_n=self.action_horizon,
            repeated_diffusion_steps=self.config.framework.action_model.repeated_diffusion_steps,
            use_state=self.config.framework.web_vla.use_state,
            use_fov=self.config.framework.web_vla.use_fov,
            use_bf16=self.config.framework.web_vla.use_bf16,
        )
        self._install_paligemma_compat()
        self._load_web_vla_checkpoint_if_requested()
        self._setup_trainable_params()
        self.web_vla.model.use_bf16 = self.config.framework.web_vla.use_bf16
        self.web_vla.use_bf16 = self.config.framework.web_vla.use_bf16

    @property
    def action_model(self):
        return self.web_vla.act_model

    @property
    def action_horizon(self) -> int:
        return int(self.config.framework.action_model.future_action_window_size) + 1

    @property
    def processor(self):
        return self.web_vla.processor

    def _build_web_vla_action_configs(self) -> dict:
        action_cfg = _to_container(self.config.framework.action_model)
        return {
            "model_type": action_cfg.get("model_type", "DiT-B"),
            "token_size": action_cfg.get("token_size", 2304),
            "action_dim": action_cfg.get("action_dim", WEB_VLA_UNIFIED_ACTION_DIM),
            "hidden_size": action_cfg.get("hidden_size", 1024),
        }

    def _build_web_vla_configs(self) -> dict:
        web_vla_cfg = _to_container(self.config.framework.web_vla)
        action_cfg = _to_container(self.config.framework.action_model)
        trainer_cfg = getattr(self.config, "trainer", None)
        has_trainer_ckpt = bool(self._cfg_get(trainer_cfg, "pretrained_checkpoint", None))
        has_vlm_ckpt = _resolve_checkpoint(web_vla_cfg.get("pretrained_checkpoint", None)) is not None
        skip_vlm_weights = bool(web_vla_cfg.get("skip_vlm_pretrained_weights", False)) or has_vlm_ckpt or has_trainer_ckpt

        configs = {
            "vla_name": "WebVLA_Paligemma",
            "model": "web_vla_paligemma2",
            "fwd_pred_next_n": self.action_horizon,
            "use_bf16": web_vla_cfg.get("use_bf16", True),
            "use_fov": web_vla_cfg.get("use_fov", True),
            "untied_cognition_token": web_vla_cfg.get("untied_cognition_token", True),
            "cognition_token_id": web_vla_cfg.get("cognition_token_id", 10),
            "use_state": web_vla_cfg.get("use_state", "DiT"),
            "train_setup": {"freeze_option": web_vla_cfg.get("freeze_option", "full_finetune")},
            "state_encoder": {"state_dim": action_cfg.get("state_dim", WEB_VLA_UNIFIED_STATE_DIM)},
            "action_model": self._build_web_vla_action_configs(),
            "vlm": {
                "type": "PaliGemmaForConditionalGeneration",
                "name": "paligemma",
                "pretrained_model_name_or_path": web_vla_cfg.get("base_vlm", "google/paligemma2-3b-mix-224"),
                "attention_backend": web_vla_cfg.get("attention_backend", "eager"),
                "skip_pretrained_weights": skip_vlm_weights,
            },
            "repeated_diffusion_steps": action_cfg.get("repeated_diffusion_steps", 8),
        }
        num_action_experts = int(web_vla_cfg.get("num_action_experts", 0))
        if num_action_experts:
            configs["num_embodiments"] = num_action_experts
        return configs

    def _forward_web_vla_act_model(self, cognition_mask: Optional[torch.Tensor] = None, **kwargs):
        if int(self.config.framework.web_vla.get("num_action_experts", 0)):
            features = kwargs["vlm_features"]
            kwargs["embodiment_ids"] = torch.full(
                (features.shape[0],),
                int(self.config.framework.web_vla.get("action_expert_id", 0)),
                device=features.device,
                dtype=torch.long,
            )
        if cognition_mask is not None:
            kwargs["cognition_mask"] = cognition_mask
        return self.web_vla._forward_act_model(**kwargs)

    def _install_paligemma_compat(self) -> None:
        model = self.web_vla.model
        inner_model = getattr(model, "model", None)
        if inner_model is not None:
            for attr_name in ("language_model", "vision_tower", "multi_modal_projector"):
                if not hasattr(model, attr_name) and hasattr(inner_model, attr_name):
                    model.__dict__[attr_name] = getattr(inner_model, attr_name)

        get_image_features = getattr(model, "get_image_features", None)
        if get_image_features is not None and not getattr(model, "_starvla_image_features_compat", False):

            def _get_image_features_compat(pixel_values, *args, **kwargs):
                image_features = get_image_features(pixel_values, *args, **kwargs)
                if torch.is_tensor(image_features):
                    return image_features

                projected_features = getattr(image_features, "pooler_output", None)
                if torch.is_tensor(projected_features):
                    hidden_size = getattr(getattr(model.config, "text_config", None), "hidden_size", None)
                    if hidden_size:
                        projected_features = projected_features / (hidden_size**0.5)
                    return projected_features

                last_hidden_state = getattr(image_features, "last_hidden_state", None)
                if torch.is_tensor(last_hidden_state):
                    return last_hidden_state

                if isinstance(image_features, (tuple, list)):
                    tensor_items = [item for item in image_features if torch.is_tensor(item)]
                    if len(tensor_items) >= 2:
                        return tensor_items[1]
                    if tensor_items:
                        return tensor_items[0]

                return image_features

            model.get_image_features = _get_image_features_compat
            model._starvla_image_features_compat = True

        if hasattr(model, "_update_causal_mask"):
            return
        update_causal_mask = getattr(inner_model, "_update_causal_mask", None)

        def _update_causal_mask(
            attention_mask,
            token_type_ids=None,
            past_key_values=None,
            cache_position=None,
            input_ids=None,
            inputs_embeds=None,
            is_training=None,
        ):
            input_tensor = inputs_embeds if inputs_embeds is not None else input_ids
            if update_causal_mask is None:
                return self._build_paligemma_causal_mask_compat(
                    model,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                    input_tensor=input_tensor,
                    is_training=is_training,
                )
            return update_causal_mask(
                attention_mask,
                token_type_ids=token_type_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                input_tensor=input_tensor,
                is_training=is_training,
            )

        model._update_causal_mask = _update_causal_mask

    @staticmethod
    def _build_paligemma_causal_mask_compat(
        model: torch.nn.Module,
        *,
        attention_mask: Optional[torch.Tensor],
        token_type_ids: Optional[torch.Tensor],
        past_key_values,
        cache_position: Optional[torch.Tensor],
        input_tensor: Optional[torch.Tensor],
        is_training: Optional[bool],
    ) -> Optional[torch.Tensor]:
        text_config = getattr(getattr(model, "config", None), "text_config", None)
        if getattr(text_config, "_attn_implementation", None) == "flash_attention_2":
            if attention_mask is not None and 0.0 in attention_mask:
                return attention_mask
            return None

        if attention_mask is not None and attention_mask.dim() == 4:
            return attention_mask

        is_training = bool(model.training if is_training is None else is_training)
        if input_tensor is None:
            input_tensor = attention_mask
        if input_tensor is None:
            raise ValueError("PaliGemma causal-mask compat requires input_ids, inputs_embeds, or attention_mask.")

        if cache_position is None:
            cache_position = torch.arange(input_tensor.shape[1], device=input_tensor.device)

        if input_tensor.is_floating_point():
            mask_dtype = input_tensor.dtype
        else:
            try:
                mask_dtype = next(model.parameters()).dtype
            except StopIteration:
                mask_dtype = torch.float32
        min_dtype = torch.finfo(mask_dtype).min

        inputs_lead_dim, sequence_length = input_tensor.shape[:2]
        if past_key_values is not None and hasattr(past_key_values, "get_max_cache_shape"):
            target_length = past_key_values.get_max_cache_shape()
        elif attention_mask is not None:
            target_length = attention_mask.shape[-1]
        else:
            target_length = int(cache_position[0].item()) + sequence_length + 1

        causal_mask = torch.full(
            (sequence_length, target_length),
            fill_value=min_dtype,
            dtype=mask_dtype,
            device=cache_position.device,
        )
        if sequence_length != 1:
            if is_training:
                causal_mask = torch.triu(causal_mask, diagonal=1)
            else:
                causal_mask[:, :sequence_length] = 0.0

        causal_mask *= torch.arange(target_length, device=cache_position.device) > cache_position.reshape(-1, 1)
        causal_mask = causal_mask[None, None, :, :].expand(inputs_lead_dim, 1, -1, -1)

        if attention_mask is not None:
            causal_mask = causal_mask.clone()
            mask_length = attention_mask.shape[-1]
            if is_training:
                if token_type_ids is None:
                    raise ValueError("Token type ids must be provided during PaliGemma causal-suffix training.")
                causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(
                    token_type_ids[:, None, None, :].to(causal_mask.device) == 0,
                    0,
                )
            padding_mask = (causal_mask[:, :, :, :mask_length] + attention_mask[:, None, None, :].to(causal_mask.device)) == 0
            causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(
                padding_mask,
                min_dtype,
            )
        return causal_mask

    @staticmethod
    def _get_input_embedding_module(model: torch.nn.Module) -> torch.nn.Module | None:
        if hasattr(model, "get_input_embeddings"):
            embeddings = model.get_input_embeddings()
            if embeddings is not None:
                return embeddings
        for path in (
            ("language_model", "model", "embed_tokens"),
            ("model", "language_model", "embed_tokens"),
            ("model", "language_model", "model", "embed_tokens"),
        ):
            module = model
            for attr in path:
                module = getattr(module, attr, None)
                if module is None:
                    break
            if module is not None:
                return module
        return None

    @staticmethod
    def _get_vision_tower(model: torch.nn.Module) -> torch.nn.Module | None:
        for path in (("vision_tower",), ("model", "vision_tower")):
            module = model
            for attr in path:
                module = getattr(module, attr, None)
                if module is None:
                    break
            if module is not None:
                return module
        return None

    def _setup_trainable_params(self) -> None:
        model = self.web_vla.model
        if hasattr(model, "config"):
            model.config.use_cache = False

        freeze_option = self.config.framework.web_vla.get("freeze_option", "full_finetune")
        vision_tower = self._get_vision_tower(model)
        word_embedding = self._get_input_embedding_module(model)

        if freeze_option == "full_finetune":
            model.requires_grad_(True)
            if vision_tower is not None:
                vision_tower.requires_grad_(True)
            if word_embedding is not None:
                word_embedding.requires_grad_(True)
        elif freeze_option == "only_head_and_token":
            model.requires_grad_(False)
            if vision_tower is not None:
                vision_tower.requires_grad_(False)
            if word_embedding is not None:
                word_embedding.requires_grad_(False)
        elif freeze_option == "freeze_backbone_and_word_embedding":
            model.requires_grad_(False)
            if vision_tower is not None:
                vision_tower.requires_grad_(True)
            if word_embedding is not None:
                word_embedding.requires_grad_(False)
        elif freeze_option == "freeze_vision_encoder":
            model.requires_grad_(True)
            if vision_tower is not None:
                vision_tower.requires_grad_(False)
            if word_embedding is not None:
                word_embedding.requires_grad_(True)
        elif freeze_option == "freeze_vision_and_word_embedding":
            model.requires_grad_(True)
            if vision_tower is not None:
                vision_tower.requires_grad_(False)
            if word_embedding is not None:
                word_embedding.requires_grad_(False)
        else:
            raise ValueError(f"Unsupported freeze_option: {freeze_option}")

        if self.web_vla.act_model is not None:
            self.web_vla.act_model.requires_grad_(True)
        if self.web_vla.use_state == "VLM":
            self.web_vla.vlm_state_encoder.requires_grad_(True)
        if self.web_vla.use_fov:
            self.web_vla.fov_encoder.requires_grad_(True)
        if self.web_vla.cognition_token is not None:
            self.web_vla.cognition_token.requires_grad_(True)

    def _load_web_vla_checkpoint_if_requested(self) -> None:
        checkpoint = _resolve_checkpoint(self.config.framework.web_vla.get("pretrained_checkpoint", None))
        if checkpoint is None:
            return
        if not checkpoint.exists():
            raise FileNotFoundError(f"Web-VLA foundation checkpoint not found: {checkpoint}")

        state = _load_web_vla_checkpoint_state_dict(checkpoint)
        state = self._remap_pretrained_state_dict(state)

        strict = bool(self.config.framework.web_vla.get("strict_pretrained", True))
        if bool(self.config.framework.web_vla.get("pretrained_resize_positional_embedding", True)):
            state = self._resize_pretrained_positional_embedding(state)
        missing_keys, unexpected_keys = self.web_vla.load_state_dict(state, strict=strict)
        if strict and (missing_keys or unexpected_keys):
            raise RuntimeError(f"Strict foundation checkpoint load failed: missing={missing_keys}, unexpected={unexpected_keys}")
        logger.info(f"Loaded Web-VLA foundation checkpoint from {checkpoint} (strict={strict})")

    def _remap_pretrained_state_dict(self, state: dict) -> dict:
        web_vla_target_keys = set(self.web_vla.state_dict().keys())
        target_keys = set(web_vla_target_keys)
        target_keys.update(f"web_vla.{key}" for key in web_vla_target_keys)

        remapped = {}
        remap_count = 0
        for key, value in state.items():
            new_key = self._remap_paligemma_checkpoint_key(key, target_keys)
            if new_key != key:
                remap_count += 1
            remapped[new_key] = value

        if remap_count > 0:
            logger.info(f"Remapped {remap_count} PaliGemma checkpoint keys across transformers versions.")
            return remapped
        return state

    @staticmethod
    def _remap_paligemma_checkpoint_key(key: str, target_keys: set[str]) -> str:
        if key in target_keys:
            return key

        candidates = []
        for prefix in ("", "web_vla."):
            backbone_prefix = f"{prefix}backbone."
            if not key.startswith(backbone_prefix):
                continue
            rest = key[len(backbone_prefix) :]
            if rest == "language_model.lm_head.weight":
                candidates.append(f"{prefix}backbone.lm_head.weight")
                candidates.append(f"{prefix}backbone.model.language_model.lm_head.weight")
            elif rest.startswith("language_model.model."):
                suffix = rest[len("language_model.model.") :]
                candidates.append(f"{prefix}backbone.model.language_model.{suffix}")
                candidates.append(f"{prefix}backbone.model.language_model.model.{suffix}")
            elif rest.startswith("language_model."):
                suffix = rest[len("language_model.") :]
                candidates.append(f"{prefix}backbone.model.language_model.{suffix}")
                candidates.append(f"{prefix}backbone.model.language_model.model.{suffix}")
            elif rest == "model.language_model.lm_head.weight":
                candidates.append(f"{prefix}backbone.lm_head.weight")
                candidates.append(f"{prefix}backbone.language_model.lm_head.weight")
            elif rest.startswith("model.language_model.model."):
                suffix = rest[len("model.language_model.model.") :]
                candidates.append(f"{prefix}backbone.language_model.{suffix}")
                candidates.append(f"{prefix}backbone.language_model.model.{suffix}")
            elif rest.startswith("model.language_model."):
                suffix = rest[len("model.language_model.") :]
                candidates.append(f"{prefix}backbone.language_model.{suffix}")
                candidates.append(f"{prefix}backbone.language_model.model.{suffix}")
            elif rest.startswith("multi_modal_projector."):
                candidates.append(
                    f"{prefix}backbone.model.multi_modal_projector.{rest[len('multi_modal_projector.') :]}"
                )
            elif rest.startswith("model.multi_modal_projector."):
                candidates.append(
                    f"{prefix}backbone.multi_modal_projector.{rest[len('model.multi_modal_projector.') :]}"
                )
            elif rest.startswith("vision_tower.vision_model."):
                suffix = rest[len("vision_tower.vision_model.") :]
                candidates.append(f"{prefix}backbone.model.vision_tower.{suffix}")
                candidates.append(f"{prefix}backbone.model.vision_tower.vision_model.{suffix}")
            elif rest.startswith("vision_tower."):
                suffix = rest[len("vision_tower.") :]
                candidates.append(f"{prefix}backbone.model.vision_tower.{suffix}")
                candidates.append(f"{prefix}backbone.model.vision_tower.vision_model.{suffix}")
            elif rest.startswith("model.vision_tower.vision_model."):
                suffix = rest[len("model.vision_tower.vision_model.") :]
                candidates.append(f"{prefix}backbone.model.vision_tower.{suffix}")
                candidates.append(f"{prefix}backbone.vision_tower.vision_model.{suffix}")
                candidates.append(f"{prefix}backbone.vision_tower.{suffix}")
            elif rest.startswith("model.vision_tower."):
                suffix = rest[len("model.vision_tower.") :]
                candidates.append(f"{prefix}backbone.model.vision_tower.vision_model.{suffix}")
                candidates.append(f"{prefix}backbone.vision_tower.{suffix}")
                candidates.append(f"{prefix}backbone.vision_tower.vision_model.{suffix}")

        for candidate in candidates:
            if candidate in target_keys:
                return candidate
        return key

    def _resize_pretrained_positional_embedding(self, state: dict) -> dict:
        key = "act_model.net.positional_embedding"
        if key not in state:
            raise KeyError(f"Missing `{key}` in checkpoint.")

        target = self.web_vla.state_dict()[key]
        source = state[key]
        if source.shape == target.shape:
            return state
        if source.ndim != 2 or target.ndim != 2 or source.shape[1] != target.shape[1]:
            raise ValueError(f"Cannot resize `{key}` from {tuple(source.shape)} to {tuple(target.shape)}.")

        prefix_len = 2 if self.config.framework.web_vla.use_state == "DiT" else 1
        if source.shape[0] <= prefix_len or target.shape[0] <= prefix_len:
            raise ValueError(
                f"Cannot resize `{key}` with prefix_len={prefix_len}: "
                f"source={tuple(source.shape)}, target={tuple(target.shape)}."
            )

        prefix = source[:prefix_len]
        source_steps = source[prefix_len:].transpose(0, 1).unsqueeze(0)
        target_steps = F.interpolate(
            source_steps,
            size=target.shape[0] - prefix_len,
            mode="linear",
            align_corners=True,
        ).squeeze(0).transpose(0, 1)

        resized = torch.cat([prefix, target_steps], dim=0).to(dtype=target.dtype)
        state = dict(state)
        state[key] = resized
        logger.info(f"Interpolated `{key}` from {tuple(source.shape)} to {tuple(target.shape)}")
        return state

    def _select_images(self, images) -> list[Image.Image]:
        if not isinstance(images, (list, tuple)):
            images = [images]
        if len(images) == 0:
            raise ValueError("WebVLAPaliGemma requires at least one RGB image per example.")
        if bool(self.config.framework.web_vla.get("use_first_image_only", False)):
            images = images[:1]
        return [to_pil_preserve(image) for image in images]

    @staticmethod
    def _as_bool(value, default: bool = False) -> bool:
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "y", "on"}
        return bool(value)

    @staticmethod
    def _cfg_get(cfg, key: str, default=None):
        if cfg is None:
            return default
        if hasattr(cfg, "get"):
            return cfg.get(key, default)
        return getattr(cfg, key, default)

    def _maybe_augment_images(self, images: list[Image.Image]) -> list[Image.Image]:
        image_augmentation = getattr(self.config.framework, "image_augmentation", {}) or {}
        aug_enabled = self._cfg_get(image_augmentation, "enabled", None)
        if not self.training or not self._as_bool(aug_enabled, default=False):
            return images
        return [self._augment_pil_image(image, image_augmentation) for image in images]

    def _augment_pil_image(self, image: Image.Image, aug_cfg) -> Image.Image:
        image = image.convert("RGB")
        resample = getattr(Image, "Resampling", Image).BICUBIC

        crop_scale = self._cfg_get(aug_cfg, "random_crop_scale", [1.0, 1.0]) or [1.0, 1.0]
        if isinstance(crop_scale, str):
            crop_scale = crop_scale.strip().strip("[]").split(",")
        if len(crop_scale) >= 2:
            min_scale = max(0.01, min(float(crop_scale[0]), float(crop_scale[1])))
            max_scale = min(1.0, max(float(crop_scale[0]), float(crop_scale[1])))
            if min_scale < max_scale:
                width, height = image.size
                scale = random.uniform(min_scale, max_scale)
                crop_width = max(1, int(round(width * scale)))
                crop_height = max(1, int(round(height * scale)))
                if crop_width < width or crop_height < height:
                    left = random.randint(0, width - crop_width)
                    top = random.randint(0, height - crop_height)
                    image = image.crop((left, top, left + crop_width, top + crop_height))
                    image = image.resize((width, height), resample=resample)

        brightness = float(self._cfg_get(aug_cfg, "brightness", 0.0) or 0.0)
        if brightness > 0:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(max(0.0, 1.0 - brightness), 1.0 + brightness))

        contrast = float(self._cfg_get(aug_cfg, "contrast", 0.0) or 0.0)
        if contrast > 0:
            image = ImageEnhance.Contrast(image).enhance(random.uniform(max(0.0, 1.0 - contrast), 1.0 + contrast))

        saturation = float(self._cfg_get(aug_cfg, "saturation", 0.0) or 0.0)
        if saturation > 0:
            image = ImageEnhance.Color(image).enhance(random.uniform(max(0.0, 1.0 - saturation), 1.0 + saturation))

        hue = float(self._cfg_get(aug_cfg, "hue", 0.0) or 0.0)
        if hue > 0:
            hue = min(hue, 0.5)
            hsv_arr = np.array(image.convert("HSV"), dtype=np.uint8)
            hue_shift = int(round(random.uniform(-hue, hue) * 255.0))
            hsv_arr[..., 0] = ((hsv_arr[..., 0].astype(np.int16) + hue_shift) % 256).astype(np.uint8)
            image = Image.fromarray(hsv_arr, mode="HSV").convert("RGB")

        rgb_gain = float(self._cfg_get(aug_cfg, "rgb_gain", 0.0) or 0.0)
        if rgb_gain > 0:
            low, high = max(0.0, 1.0 - rgb_gain), 1.0 + rgb_gain
            gains = np.asarray([random.uniform(low, high) for _ in range(3)], dtype=np.float32)
            image_arr = np.clip(np.asarray(image, dtype=np.float32) * gains.reshape(1, 1, 3), 0, 255).astype(np.uint8)
            image = Image.fromarray(image_arr, mode="RGB")

        rotation_degrees = float(self._cfg_get(aug_cfg, "rotation_degrees", 0.0) or 0.0)
        if rotation_degrees > 0:
            image = image.rotate(
                random.uniform(-rotation_degrees, rotation_degrees),
                resample=resample,
                fillcolor=(0, 0, 0),
            )
        return image

    def _encode_examples(self, examples: List[dict]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        input_ids = []
        pixel_values = []
        for example in examples:
            images = self._select_images(example["image"])
            instruction = example["lang"]
            if int(self.config.framework.web_vla.get("num_action_experts", 0)):
                instruction = instruction_prompt(
                    instruction,
                    self.config.framework.web_vla.get("robot_id", "single_arm_7dof_2camera"),
                    fps=self.config.framework.web_vla.get("prompt_fps", 15.0),
                    camera_views=self.config.framework.web_vla.get("camera_views", None),
                )
            text = "<image>" * len(images) + instruction
            images = self._maybe_augment_images(images)
            model_inputs = self.processor(text=text, images=images, return_tensors="pt").to(torch.float32)
            input_ids.append(model_inputs["input_ids"].squeeze(0).to(torch.long))
            pixel_values.append(model_inputs["pixel_values"])

        pad_token_id = self.processor.tokenizer.pad_token_id
        input_ids = pad_sequence(input_ids, batch_first=True, padding_value=pad_token_id)
        attention_mask = input_ids.ne(pad_token_id)
        pixel_values = torch.cat(pixel_values, dim=0)
        device = next(self.web_vla.parameters()).device
        return (
            pixel_values.to(device=device, dtype=torch.float32),
            input_ids.to(device=device),
            attention_mask.to(device=device),
        )

    def _action_mask_template(self) -> np.ndarray:
        action_dim = int(self.config.framework.action_model.action_dim)
        mask = np.zeros((self.action_horizon, action_dim), dtype=bool)
        if int(self.config.framework.web_vla.get("num_action_experts", 0)):
            _cslots = self.config.framework.web_vla.get("action_slots", None)
            mask[:, np.asarray(_cslots, dtype=np.int64) if _cslots else ACTION_SLOTS] = True
        elif action_dim == WEB_VLA_UNIFIED_ACTION_DIM:
            mask[:, WEB_VLA_DEFAULT_ROBOT_SLOT_START:WEB_VLA_DEFAULT_ROBOT_SLOT_END] = True
        else:
            raise ValueError(f"Unsupported Web-VLA action_dim={action_dim}; expected 192 unified slots.")
        return mask

    def _collect_actions(self, examples: List[dict], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        actions = torch.tensor(np.asarray([example["action"] for example in examples]), device=device, dtype=torch.float32)
        action_masks = [
            np.asarray(example["action_mask"], dtype=bool) if "action_mask" in example else self._action_mask_template()
            for example in examples
        ]
        action_masks_t = torch.tensor(np.asarray(action_masks), device=device, dtype=torch.bool)
        return actions[:, -self.action_horizon :, :], action_masks_t[:, -self.action_horizon :, :]

    def _collect_eval_action_mask(self, examples: List[dict], device: torch.device) -> torch.Tensor:
        action_masks = []
        for example in examples:
            if "action_mask" in example:
                mask = np.asarray(example["action_mask"], dtype=bool)
                if mask.ndim == 1:
                    mask = np.broadcast_to(mask[None, :], (self.action_horizon, mask.shape[0]))
            else:
                mask = self._action_mask_template()
            action_masks.append(mask)
        return torch.tensor(np.asarray(action_masks), device=device, dtype=torch.bool)[:, -self.action_horizon :, :]

    def _collect_state(self, examples: List[dict], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self.state_mode == "null_state":
            state_dim = int(self.config.framework.action_model.state_dim)
            batch_size = len(examples)
            return (
                torch.zeros((batch_size, state_dim), device=device, dtype=torch.float32),
                torch.zeros((batch_size, state_dim), device=device, dtype=torch.bool),
            )

        states = []
        state_masks = []
        for example in examples:
            if "state" in example:
                state = np.asarray(example["state"], dtype=np.float32)
                if state.ndim == 2:
                    state = state[0]
            else:
                state = np.zeros((int(self.config.framework.action_model.state_dim),), dtype=np.float32)
            if "state_mask" in example:
                state_mask = np.asarray(example["state_mask"], dtype=bool)
                if state_mask.ndim == 2:
                    state_mask = state_mask[0]
            else:
                state_mask = np.zeros((state.shape[0],), dtype=bool)
                if int(self.config.framework.web_vla.get("num_action_experts", 0)):
                    _cslots = self.config.framework.web_vla.get("state_slots", None)
                    state_mask[np.asarray(_cslots, dtype=np.int64) if _cslots else STATE_SLOTS] = True
                elif state.shape[0] == WEB_VLA_UNIFIED_STATE_DIM:
                    state_mask[WEB_VLA_DEFAULT_ROBOT_SLOT_START:WEB_VLA_DEFAULT_ROBOT_SLOT_END] = True
            states.append(state)
            state_masks.append(state_mask)
        return (
            torch.tensor(np.asarray(states), device=device, dtype=torch.float32),
            torch.tensor(np.asarray(state_masks), device=device, dtype=torch.bool),
        )

    def _collect_fov(self, examples: List[dict], device: torch.device) -> torch.Tensor:
        default_fov = np.asarray(self.config.framework.web_vla.get("default_fov", [0.0, 0.0]), dtype=np.float32)
        fov = [np.asarray(example.get("fov", default_fov), dtype=np.float32) for example in examples]
        return torch.tensor(np.asarray(fov), device=device, dtype=torch.float32)

    def _model_float_dtype(self) -> torch.dtype:
        for parameter in self.web_vla.parameters():
            if parameter.is_floating_point():
                return parameter.dtype
        return torch.float32

    def _sample_web_vla_no_cfg(
        self,
        action_features: torch.Tensor,
        current_state: Optional[torch.FloatTensor],
        current_state_mask: Optional[torch.BoolTensor],
        use_ddim: bool,
        num_ddim_steps: int,
        action_masks: torch.Tensor,
    ) -> torch.Tensor:
        act_model = self.web_vla.act_model
        noise = torch.randn(
            action_features.shape[0],
            act_model.future_action_window_size + 1,
            act_model.in_channels,
            device=action_features.device,
        )
        x_mask = action_masks.to(action_features.device)

        def model_forward(x, t, z, x_mask, state=None, state_mask=None):
            x_mask_float = x_mask.to(dtype=x.dtype)
            x = x * x_mask_float
            x = torch.cat([x, x_mask_float], dim=2)
            x = x.to(next(act_model.net.x_embedder.parameters()).dtype)
            expert_kwargs = {}
            if int(self.config.framework.web_vla.get("num_action_experts", 0)):
                expert_kwargs["embodiment_ids"] = torch.full(
                    (x.shape[0],),
                    int(self.config.framework.web_vla.get("action_expert_id", 0)),
                    device=x.device,
                    dtype=torch.long,
                )
            if self.web_vla.use_state == "DiT":
                return act_model.net(x, t, z, state, state_mask, **expert_kwargs)
            return act_model.net(x, t, z, **expert_kwargs)

        model_kwargs = {"z": action_features, "x_mask": x_mask}
        if self.web_vla.use_state == "DiT":
            model_kwargs["state"] = current_state
            model_kwargs["state_mask"] = current_state_mask

        if use_ddim and num_ddim_steps is not None:
            if act_model.ddim_diffusion is None:
                act_model.create_ddim(ddim_step=num_ddim_steps)
            return act_model.ddim_diffusion.ddim_sample_loop(
                model_forward,
                noise.shape,
                noise,
                clip_denoised=False,
                model_kwargs=model_kwargs,
                progress=False,
                device=action_features.device,
                eta=0.0,
            )

        return act_model.diffusion.p_sample_loop(
            model_forward,
            noise.shape,
            noise,
            clip_denoised=False,
            model_kwargs=model_kwargs,
            progress=False,
            device=action_features.device,
        )

    def forward(self, examples: List[dict] = None, **kwargs) -> dict:
        if not isinstance(examples, list):
            examples = [examples]
        pixel_values, input_ids, attention_mask = self._encode_examples(examples)
        device = input_ids.device
        actions, action_masks = self._collect_actions(examples, device)
        current_state, current_state_mask = self._collect_state(examples, device)
        fov = self._collect_fov(examples, device)

        expert_kwargs = {}
        if int(self.config.framework.web_vla.get("num_action_experts", 0)):
            expert_kwargs["embodiment_ids"] = torch.full(
                (len(examples),),
                int(self.config.framework.web_vla.get("action_expert_id", 0)),
                device=device,
                dtype=torch.long,
            )
        loss_dict = self.web_vla.forward(
            pixel_values,
            input_ids,
            attention_mask=attention_mask,
            action_labels=actions,
            action_masks=action_masks,
            current_state_mask=current_state_mask,
            current_state=current_state,
            fov=fov,
            mode="train",
            **expert_kwargs,
        )
        return {"action_loss": loss_dict["loss"]}

    @torch.inference_mode()
    def predict_action(self, examples: List[dict], **kwargs) -> dict:
        if not isinstance(examples, list):
            examples = [examples]
        pixel_values, input_ids, attention_mask = self._encode_examples(examples)
        device = input_ids.device
        current_state, current_state_mask = self._collect_state(examples, device)
        fov = self._collect_fov(examples, device)
        action_masks = self._collect_eval_action_mask(examples, device)

        model_dtype = self._model_float_dtype()
        autocast_enabled = device.type == "cuda" and model_dtype in (torch.float16, torch.bfloat16)
        with torch.autocast(device_type=device.type, dtype=model_dtype, enabled=autocast_enabled):
            output_hs, inputs_masks, cognition_mask = self.web_vla.prepare_vlm_features(
                pixel_values,
                input_ids,
                attention_mask,
                current_state_mask,
                current_state,
                fov,
                use_cache=False,
            )
            cfg_scale = float(kwargs.get("cfg_scale", 1.0))
            use_ddim = bool(kwargs.get("use_ddim", True))
            num_ddim_steps = int(kwargs.get("num_ddim_steps", 20))
            if cfg_scale > 1.0:
                samples, _ = self._forward_web_vla_act_model(
                    vlm_features=output_hs,
                    attention_mask=inputs_masks,
                    cognition_mask=cognition_mask,
                    action_masks=action_masks,
                    current_state=current_state,
                    current_state_mask=current_state_mask,
                    mode="eval",
                    repeated_diffusion_steps=1,
                    cfg_scale=cfg_scale,
                    use_ddim=use_ddim,
                    num_ddim_steps=num_ddim_steps,
                )
            else:
                action_features = self.web_vla.extract_cognition_token(
                    output_hs, inputs_masks, cognition_mask=cognition_mask
                )
                action_features = action_features.to(next(self.web_vla.act_model.net.parameters()).dtype)
                samples = self._sample_web_vla_no_cfg(
                    action_features=action_features,
                    current_state=current_state.unsqueeze(1) if self.web_vla.use_state == "DiT" else None,
                    current_state_mask=current_state_mask.unsqueeze(1) if self.web_vla.use_state == "DiT" else None,
                    use_ddim=use_ddim,
                    num_ddim_steps=num_ddim_steps,
                    action_masks=action_masks,
                )
        samples = samples * action_masks.to(samples.dtype)
        return {"normalized_actions": samples.float().detach().cpu().numpy()}
