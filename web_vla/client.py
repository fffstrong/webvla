"""Lightweight zero-PyTorch WebSocket client (`WebVLARemoteClient`) for real-robot & simulator control."""
from __future__ import annotations

from typing import Any, Mapping, Sequence
import numpy as np
import websockets.sync.client

from deployment.model_server.tools import msgpack_numpy


class WebVLARemoteClient:
    """Connects to `scripts/policy_server.py` (`scripts/serve_policy.sh`) without requiring PyTorch on the client."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5694, open_timeout: float = 30.0) -> None:
        self.uri = f"ws://{host}:{int(port)}"
        self._packer = msgpack_numpy.Packer()
        self._ws = websockets.sync.client.connect(
            self.uri,
            compression=None,
            max_size=None,
            open_timeout=open_timeout,
        )
        self.server_metadata: dict[str, Any] = msgpack_numpy.unpackb(self._ws.recv())

    def reset(self) -> None:
        self._ws.send(self._packer.pack({"cmd": "reset"}))
        resp = msgpack_numpy.unpackb(self._ws.recv())
        if resp.get("status") != "ok":
            raise RuntimeError(f"Remote policy server reset error: {resp}")

    def predict(
        self,
        *,
        images: Mapping[str, np.ndarray] | Sequence[np.ndarray],
        state: np.ndarray | Sequence[float],
        instruction: str,
        execute_horizon: int | None = None,
    ) -> np.ndarray:
        payload = {
            "cmd": "predict",
            "images": {k: np.asarray(v, dtype=np.uint8) for k, v in images.items()}
            if isinstance(images, Mapping)
            else [np.asarray(v, dtype=np.uint8) for v in images],
            "state": np.asarray(state, dtype=np.float32),
            "instruction": str(instruction),
            "execute_horizon": execute_horizon,
        }
        self._ws.send(self._packer.pack(payload))
        resp = msgpack_numpy.unpackb(self._ws.recv())
        if "error" in resp:
            raise RuntimeError(f"Remote policy server error: {resp['error']}")
        return np.asarray(resp["actions"], dtype=np.float32)

    def step(
        self,
        *,
        images: Mapping[str, np.ndarray] | Sequence[np.ndarray],
        state: np.ndarray | Sequence[float],
        instruction: str,
        execute_horizon: int | None = None,
    ) -> np.ndarray:
        payload = {
            "cmd": "step",
            "images": {k: np.asarray(v, dtype=np.uint8) for k, v in images.items()}
            if isinstance(images, Mapping)
            else [np.asarray(v, dtype=np.uint8) for v in images],
            "state": np.asarray(state, dtype=np.float32),
            "instruction": str(instruction),
            "execute_horizon": execute_horizon,
        }
        self._ws.send(self._packer.pack(payload))
        resp = msgpack_numpy.unpackb(self._ws.recv())
        if "error" in resp:
            raise RuntimeError(f"Remote policy server error: {resp['error']}")
        return np.asarray(resp["action"], dtype=np.float32)

    def close(self) -> None:
        try:
            self._ws.close()
        except Exception:
            pass
