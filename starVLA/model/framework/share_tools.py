"""Shared configuration helpers for Web-VLA framework components."""

import dataclasses
import functools
import inspect
from types import SimpleNamespace
from typing import Any

from omegaconf import DictConfig, ListConfig, OmegaConf

from starVLA.training.trainer_utils import initialize_overwatch
from starVLA.utils.checkpoint_metadata import read_mode_config

overwatch = initialize_overwatch(__name__)


class NamespaceWithGet(SimpleNamespace):
    def get(self, key, default=None):
        return getattr(self, key, default)

    def items(self):
        return ((key, getattr(self, key)) for key in self.__dict__)

    def __iter__(self):
        return iter(self.__dict__)

    def to_dict(self):
        return {key: value.to_dict() if isinstance(value, NamespaceWithGet) else value for key, value in self.items()}


def dict_to_namespace(d):
    return OmegaConf.create(d)


def _to_omegaconf(x: Any):
    if x is None:
        return OmegaConf.create({})
    if isinstance(x, (DictConfig, ListConfig)):
        return x
    if isinstance(x, str):
        return OmegaConf.load(x)
    if isinstance(x, dict):
        return OmegaConf.create(x)
    if isinstance(x, (NamespaceWithGet, SimpleNamespace)):
        d = x.to_dict() if hasattr(x, "to_dict") else vars(x)
        return OmegaConf.create(d)
    return OmegaConf.create(x)


def merge_pram_config(init):
    @functools.wraps(init)
    def wrapper(self, *args, **kwargs):
        sig = inspect.signature(init)
        param_names = [name for i, (name, _) in enumerate(sig.parameters.items()) if i > 0]
        init_kwargs = dict(zip(param_names, args))
        init_kwargs.update(kwargs)

        provided_config = init_kwargs.get("config", None)
        loaded_cfg = _to_omegaconf(provided_config)
        params = {k: v for k, v in init_kwargs.items() if k != "config"}
        params_cfg = OmegaConf.create(params) if params else OmegaConf.create({})
        merged = OmegaConf.merge(loaded_cfg, params_cfg)

        try:
            self.config = merged
        except Exception:
            self.config = OmegaConf.to_container(merged, resolve=True)

        call_kwargs = dict(init_kwargs)
        call_kwargs["config"] = merged
        return init(self, **call_kwargs)

    return wrapper


def merge_framework_config(default_config_cls, cfg):
    defaults_omega = OmegaConf.create(dataclasses.asdict(default_config_cls()))

    if hasattr(cfg, "framework"):
        yaml_fw = cfg.framework
        if hasattr(yaml_fw, "_cfg"):
            yaml_fw = yaml_fw._cfg
        if not isinstance(yaml_fw, DictConfig):
            yaml_fw = OmegaConf.create(yaml_fw if isinstance(yaml_fw, dict) else {})
    else:
        yaml_fw = OmegaConf.create({})

    merged_fw = OmegaConf.merge(defaults_omega, yaml_fw)

    if hasattr(cfg, "_cfg") and isinstance(cfg._cfg, DictConfig):
        cfg._cfg.framework = merged_fw
        if hasattr(cfg, "_children") and "framework" in cfg._children:
            old_accessed = cfg._children["framework"]._local_accessed.copy()
            del cfg._children["framework"]
            new_child = cfg.framework
            new_child._local_accessed.update(old_accessed)
    elif isinstance(cfg, DictConfig):
        cfg.framework = merged_fw
    else:
        try:
            cfg.framework = merged_fw
        except Exception:
            overwatch.warning("Could not write merged framework config back to cfg.")

    return cfg


read_model_config = read_mode_config
