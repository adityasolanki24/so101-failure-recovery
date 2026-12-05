"""Wire protocol between the Isaac SO-101 (server, inside Antioch) and a client on a laptop or VM.

The client reaches the server through Antioch's authenticated tunnel:
    uv run antioch service ports --bind sim.arm=127.0.0.1:56322 --serve
Every message is a frame: 4-byte big-endian header length, a UTF-8 JSON header, then the raw bytes of the
arrays the header lists under "arrays" (name, dtype, shape) in order. No pickle, so neither side runs the
other's code. Requests are client -> server; each gets one reply.

  {"cmd": "hello"}                   -> {"ok", "meta": {joints, units, hz, image keys/shape, task, mode, ...}}
  {"cmd": "observe"}                 -> {"ok", "t", "task", "episode_over"} + arrays observation.state float32[6],
                                         observation.images.overhead / .wrist uint8[H,W,3]
  {"cmd": "step", "actions": [[6]..]} -> executes each 6-D absolute joint target for one control period (1/hz s);
                                         {"ok", "t", "steps", "episode_over", "telemetry": {q, qd, cmd, aperture...}}
  {"cmd": "telemetry"}               -> {"ok", "telemetry"}
  {"cmd": "truth"}                   -> ground-truth object poses (server mode only; refused during a gate run)
  {"cmd": "reset", "layout_id": k}   -> new layout (server mode only)
  {"cmd": "skill", "name", "object", "target"} -> runs home / release / pick(object) / place(object, target) to
                                         completion (server mode only)
  {"cmd": "fault", "kind": "friction", "object", "scale"} or {"kind": "force", "object", "force": [3], "duration"}
                                      -> fault injection (server mode only)
  {"cmd": "bye"}                    -> {"ok"}; the gate scores the episode, the server keeps serving
"""
from __future__ import annotations

import json
import socket
import struct
import time

import numpy as np

PORT = 56322
STATE_KEY = "observation.state"
IMAGE_KEYS = ("observation.images.overhead", "observation.images.wrist")
MAX_HEADER = 1 << 20
MAX_PAYLOAD = 64 << 20


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks, got = [], 0
    while got < n:
        chunk = sock.recv(min(n - got, 1 << 20))
        if not chunk:
            raise ConnectionError("peer closed")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def send(sock: socket.socket, header: dict, arrays: dict | None = None) -> None:
    arrays = {k: np.ascontiguousarray(v) for k, v in (arrays or {}).items()}
    header = {**header, "arrays": [[k, str(v.dtype), list(v.shape)] for k, v in arrays.items()]}
    raw = json.dumps(header, allow_nan=False).encode()
    sock.sendall(struct.pack(">I", len(raw)) + raw + b"".join(v.tobytes() for v in arrays.values()))


def recv(sock: socket.socket) -> tuple[dict, dict]:
    (n,) = struct.unpack(">I", _recv_exact(sock, 4))
    if n > MAX_HEADER:
        raise ValueError("header too large")
    header = json.loads(_recv_exact(sock, n))
    arrays, total = {}, 0
    for name, dtype, shape in header.pop("arrays", []):
        dt = np.dtype(dtype)
        if dt.kind not in "fiub":
            raise ValueError(f"refusing dtype {dtype}")
        size = int(np.prod(shape)) * dt.itemsize
        total += size
        if total > MAX_PAYLOAD:
            raise ValueError("payload too large")
        arrays[name] = np.frombuffer(_recv_exact(sock, size), dtype=dt).reshape(shape)
    return header, arrays


class AntiochArm:
    """Client: the same surface as VoLo's BlocksSim / SO101Arm (telemetry, step, frames, observation, hz).

    arm = AntiochArm()                  # 127.0.0.1:56322, i.e. the local end of the Antioch tunnel
    obs = arm.observation()             # {"observation.state": float32[6] rad, "observation.images.*": HxWx3}
    arm.step(action)                    # one 6-D absolute joint target in rad, one control period
    """

    def __init__(self, host: str = "127.0.0.1", port: int = PORT, timeout: float = 120.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.meta = self.call("hello")[0]["meta"]
        self.hz = float(self.meta["hz"])
        self.episode_over = False

    def call(self, cmd: str, **kw) -> tuple[dict, dict]:
        send(self.sock, {"cmd": cmd, **kw})
        header, arrays = recv(self.sock)
        if not header.get("ok"):
            raise RuntimeError(f"sim refused {cmd}: {header.get('error')}")
        self.episode_over = bool(header.get("episode_over", False))
        return header, arrays

    def observation(self, images: bool = True) -> dict:
        header, arrays = self.call("observe", images=images)
        out = {k: v for k, v in arrays.items()}
        out["task"] = header.get("task", "")
        return out

    def frames(self) -> dict:
        obs = self.observation()
        return {k.rsplit(".", 1)[-1]: obs[k] for k in IMAGE_KEYS if k in obs}

    def step(self, action) -> dict:
        return self.step_chunk(np.asarray(action, dtype=float).reshape(1, 6))

    def step_chunk(self, actions) -> dict:
        actions = np.asarray(actions, dtype=float).reshape(-1, 6)
        return self.call("step", actions=actions.tolist())[0]

    def telemetry(self) -> dict:
        tel = self.call("telemetry")[0]["telemetry"]
        return {k: np.asarray(v) if isinstance(v, list) else v for k, v in tel.items()}

    def truth(self) -> dict:
        return self.call("truth")[0]["truth"]

    def reset(self, layout_id: int) -> dict:
        return self.call("reset", layout_id=int(layout_id))[0]

    def skill(self, name: str, object: str | None = None, target: str | None = None, tick=None,  # noqa: A002
              poll_s: float = 0.04) -> dict:
        """Run a server-side rescue skill (home, release, pick(object), place(object, target)) until it ends.

        The server steps the skill between requests, so telemetry keeps flowing: `tick(telemetry)` is called after
        every poll, as VoLo's rescuer expects. Returns the final telemetry.
        """
        self.call("skill", name=name, object=object, target=target, wait=False)
        while True:
            header, _ = self.call("telemetry")
            tel = header["telemetry"]
            if tick is not None:
                tick(tel)
            if not header.get("skill_active"):
                return tel
            time.sleep(poll_s)

    def home(self, tick=None):
        return self.skill("home", tick=tick)

    def release(self, tick=None):
        return self.skill("release", tick=tick)

    def pick(self, object: str, tick=None):  # noqa: A002
        return self.skill("pick", object=object, tick=tick)

    def place(self, object: str, target: str = "bowl", tick=None):  # noqa: A002
        return self.skill("place", object=object, target=target, tick=tick)

    def fault(self, kind: str, object: str | None = None, **kw) -> dict:  # noqa: A002
        """friction (mu= absolute, or scale=; scale=1 restores) or force (force=[fx,fy,fz] N, duration= s)."""
        return self.call("fault", kind=kind, **({"object": object} if object else {}), **kw)[0]

    def set_friction(self, geom: str, mu: float) -> dict:
        return self.fault("friction", object=geom, mu=mu)

    def apply_force(self, body: str, f, duration: float = 0.05) -> dict:
        return self.fault("force", object=body, force=list(map(float, f)), duration=duration)

    def object_pos(self, name: str | None = None):
        t = self.truth()
        return np.asarray(t[name]["pos"] if name else t["object_pos"])

    def objects(self) -> list:
        return list(self.truth()["objects"])

    def tool_pos(self):
        return np.asarray(self.truth()["tool_pos"])

    def target_region(self, name: str = "bowl"):
        r = self.truth()["target_region"]
        return np.asarray(r["center"]), float(r["radius"])

    def close(self) -> None:
        try:
            send(self.sock, {"cmd": "bye"})
            recv(self.sock)
        except OSError:
            pass
        finally:
            self.sock.close()
