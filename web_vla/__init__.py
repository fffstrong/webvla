"""Public Python SDK for Web-VLA downstream SFT and deployment."""
from __future__ import annotations

__all__ = [
    "BaseCustomEvalEnv",
    "CustomEpisodeWriter",
    "CustomSFTDataset",
    "EmbodimentSpec",
    "PRESET_EMBODIMENTS",
    "WebVLAPolicy",
    "WebVLARemoteClient",
    "resolve_embodiment",
]


def __getattr__(name: str):
    if name in {"EmbodimentSpec", "PRESET_EMBODIMENTS", "resolve_embodiment"}:
        from . import embodiment as _emb

        return getattr(_emb, name)
    if name in {"CustomEpisodeWriter", "CustomSFTDataset"}:
        from . import custom_dataset as _cd

        return getattr(_cd, name)
    if name == "WebVLAPolicy":
        from .policy import WebVLAPolicy

        return WebVLAPolicy
    if name == "WebVLARemoteClient":
        from .client import WebVLARemoteClient

        return WebVLARemoteClient
    if name == "BaseCustomEvalEnv":
        from .eval_interface import BaseCustomEvalEnv

        return BaseCustomEvalEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
