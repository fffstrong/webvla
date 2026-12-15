#!/usr/bin/env python3
"""Universal MsgPack-NumPy WebSocket Policy Server serving `WebVLAPolicy` for ANY custom embodiment."""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import sys
import traceback

import websockets.asyncio.server
import websockets.frames

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deployment.model_server.tools import msgpack_numpy  # noqa: E402
from web_vla.policy import WebVLAPolicy  # noqa: E402


class CustomPolicyWebSocketServer:
    def __init__(self, policy: WebVLAPolicy, host: str = "0.0.0.0", port: int = 5694) -> None:
        self.policy = policy
        self.host = host
        self.port = int(port)

    async def _handler(self, websocket: websockets.asyncio.server.ServerConnection) -> None:
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(self.policy.metadata()))
        while True:
            try:
                raw = await websocket.recv()
                req = msgpack_numpy.unpackb(raw)
                cmd = req.get("cmd", "predict")
                if cmd == "reset":
                    self.policy.reset()
                    await websocket.send(packer.pack({"status": "ok"}))
                elif cmd == "step":
                    act = self.policy.step(
                        images=req["images"],
                        state=req["state"],
                        instruction=req["instruction"],
                        execute_horizon=req.get("execute_horizon"),
                    )
                    await websocket.send(packer.pack({"status": "ok", "action": act}))
                else:
                    chunk = self.policy.predict(
                        images=req["images"],
                        state=req["state"],
                        instruction=req["instruction"],
                        execute_horizon=req.get("execute_horizon"),
                    )
                    await websocket.send(packer.pack({"status": "ok", "actions": chunk}))
            except websockets.ConnectionClosed:
                break
            except Exception:
                tb = traceback.format_exc()
                await websocket.send(packer.pack({"error": tb}))

    async def serve_forever(self) -> None:
        async with websockets.asyncio.server.serve(
            self._handler,
            self.host,
            self.port,
            compression=None,
            max_size=None,
        ) as server:
            emb = self.policy.embodiment
            print(
                f"[WebVLAServer] Listening on ws://{self.host}:{self.port} "
                f"(embodiment={emb.name}, state_dim={emb.state_dim}, action_dim={emb.action_dim}, cameras={emb.camera_views})",
                flush=True,
            )
            await server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve a downstream SFT Web-VLA checkpoint over WebSocket")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to SFT steps_*_pytorch_model.pt")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5694)
    parser.add_argument("--execute-horizon", type=int, default=16)
    parser.add_argument("--num-ddim-steps", type=int, default=20)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bf16")
    args = parser.parse_args()

    policy = WebVLAPolicy.from_pretrained(
        args.ckpt,
        device=args.device,
        dtype=args.dtype,
        execute_horizon=args.execute_horizon,
        num_ddim_steps=args.num_ddim_steps,
        cfg_scale=args.cfg_scale,
        seed=args.seed,
    )
    asyncio.run(CustomPolicyWebSocketServer(policy, host=args.host, port=args.port).serve_forever())


if __name__ == "__main__":
    main()
