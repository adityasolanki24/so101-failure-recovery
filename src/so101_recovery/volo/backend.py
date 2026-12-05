"""SO-101 policy backend for VoLo, plus adapters for the cloud VLA, the robot MCP and the real arm.

SO101PolicyBackend follows VoLo's PolicyBackend protocol (metadata, begin_episode, infer_batch, reset,
goal_scope, close) and wraps one *action source*: anything with act(observation, instruction) -> (n, 6) chunk.

Action sources:
  sim.FakeVLA          MuJoCo stand-in that fails on purpose (tests, eval)
  LeRobotRemoteVLA     LeRobot 0.7 remote inference (Zenoh) client for the cloud VLA server (the VLA server)
  ScriptedSource       wraps the robot MCP's scripted skills as a fallback "policy"

Observation keys shared across the hackathon sessions (one dict per control step):
  observation.state            float32[6]  joint positions, rad, order: shoulder_pan, shoulder_lift, elbow_flex,
                                           wrist_flex, wrist_roll, gripper
  observation.images.overhead  uint8[H,W,3] RGB
  observation.images.wrist     uint8[H,W,3] RGB
  task                         str, the current step's instruction
Actions: float32[n, 6] absolute joint targets in the same order and units as observation.state.
Units are the robot's own: rad in MuJoCo; on the real arm, LeRobot so101_follower values (degrees with
use_degrees=True, gripper 0-100), i.e. whatever the VLA's training dataset used. The monitor converts.

Nothing here needs a secret. Server addresses come from env vars (VOLO_VLA_ENDPOINT, VOLO_VLA_DEPLOYMENT).
"""
from __future__ import annotations

import contextlib
import os
import time

import numpy as np

STATE_KEY = "observation.state"
IMAGE_KEYS = ("observation.images.overhead", "observation.images.wrist")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


class SO101PolicyBackend:
    """VoLo PolicyBackend for one SO-101 (env id 0)."""

    def __init__(self, source, *, name=None, needs_images=None):
        self.source = source
        self.episode = None
        self._metadata = {
            "backend_name": name or getattr(source, "name", type(source).__name__),
            "robot_type": "so101_follower", "num_envs": 1, "action_dim": 6, "joints": list(JOINTS),
            "observation_keys": [STATE_KEY, *IMAGE_KEYS, "task"],
            "needs_images": getattr(source, "needs_images", True) if needs_images is None else needs_images,
        }

    @property
    def metadata(self):
        return self._metadata

    def begin_episode(self, idx):
        self.episode = idx
        if hasattr(self.source, "reset"):
            self.source.reset()

    def infer_batch(self, obs, instruction, *, env_ids=(0,)):
        out = {}
        for env_id in env_ids:
            o = obs[env_id] if isinstance(obs, dict) and env_id in obs else obs
            chunk = np.asarray(self.source.act(o, instruction), dtype=np.float32)
            if chunk.ndim == 1:
                chunk = chunk[None]
            out[env_id] = {"action": chunk}
        return out

    def reset(self, *, env_id=0):
        if hasattr(self.source, "reset"):
            self.source.reset()

    @contextlib.contextmanager
    def goal_scope(self, goal=None, **_):
        """VoLo calls this around a sub-goal; the SO-101 VLA is stateless across goals, so it only resets."""
        self.reset()
        yield self

    def close(self):
        if hasattr(self.source, "close"):
            self.source.close()


class LeRobotRemoteVLA:
    """Client for a LeRobot 0.7 `lerobot-policy-server` (remote inference over Zenoh).

    UNTESTED against the live server: written from lerobot 0.7.0's remote_inference.client.RemoteClient
    (connect -> admit -> infer). Confirm the deployment name, features and action interval with whoever runs the VLA server.
    Endpoint and deployment come from VOLO_VLA_ENDPOINT (e.g. tcp/<host>:7447) and VOLO_VLA_DEPLOYMENT.
    """

    name = "lerobot_remote"
    needs_images = True

    def __init__(self, endpoint=None, deployment=None, *, image_shape=(480, 640, 3), hz=25.0, mode="chunk",
                 semantics="absolute_joint_position"):
        from lerobot.inference import FeatureSpec, RemoteInferenceConfig   # lerobot==0.7.0, extra "lerobot"
        from lerobot.remote_inference import RemoteClient

        self.cfg = RemoteInferenceConfig(endpoint=endpoint or os.environ["VOLO_VLA_ENDPOINT"],
                                         deployment=deployment or os.environ["VOLO_VLA_DEPLOYMENT"],
                                         mode=mode, semantics=semantics)
        self.client = RemoteClient.connect(self.cfg)
        feats = [FeatureSpec(STATE_KEY, (6,), "float32")] + [FeatureSpec(k, image_shape, "uint8") for k in IMAGE_KEYS]
        self.client.admit(features=tuple(feats), action_feature=FeatureSpec("action", (6,), "float32"),
                          semantics=semantics, action_interval=1.0 / hz, mode=mode)
        self._seq = 0

    def act(self, observation, instruction):
        from lerobot.inference import ChunkRequest, ExecutionMode, ObservationSnapshot
        from lerobot.inference.execution import QueueSnapshot

        feats = {k: np.asarray(observation[k]) for k in (STATE_KEY, *IMAGE_KEYS) if k in observation}
        snap = ObservationSnapshot(features=feats, capture_time=time.time(), task=instruction)
        self._seq += 1
        req = ChunkRequest(observation=snap, continuation=QueueSnapshot.empty(), request_id=f"volo-{self._seq}",
                           generation=self.client.generation, mode=ExecutionMode(self.cfg.mode), delay=0,
                           submitted_at=time.time())
        chunk = self.client.infer(req)
        return chunk.canonical_actions.detach().cpu().numpy().reshape(-1, 6)

    def close(self):
        self.client.close()


class MCPSkills:
    """Rescuer backed by the robot MCP server (the robot agent), over stdio.

    Tool names are configurable because the robot MCP is still settling; defaults match the shapes agreed in
    volo-howto.md: home(), release(), pick(object), place(object, target). Each call blocks until the motion ends;
    `tick` is called while waiting so VoLo keeps logging and monitoring telemetry from the arm.
    """

    def __init__(self, command, args=(), *, tools=None, env=None, poll_hz=25.0):
        self.command, self.args, self.env, self.poll = command, list(args), env, 1.0 / poll_hz
        self.tools = {"home": "home", "release": "release", "pick": "pick", "place": "place", **(tools or {})}

    def _call(self, tool, arguments, tick):
        import asyncio
        import threading

        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        result, done = {}, threading.Event()

        async def run():
            params = StdioServerParameters(command=self.command, args=self.args, env=self.env)
            async with stdio_client(params) as (r, w), ClientSession(r, w) as session:
                await session.initialize()
                result["r"] = await session.call_tool(self.tools[tool], arguments)

        def worker():
            try:
                asyncio.run(run())
            except Exception as exc:   # surfaced below
                result["e"] = exc
            finally:
                done.set()

        threading.Thread(target=worker, daemon=True).start()
        while not done.wait(self.poll):
            tick()
        if "e" in result:
            raise result["e"]
        r = result["r"]
        if getattr(r, "isError", False):
            raise RuntimeError(f"robot MCP {tool} failed: {r.content}")
        return r

    def home(self, tick):
        self._call("home", {}, tick)

    def release(self, tick):
        self._call("release", {}, tick)

    def pick(self, name, tick):
        self._call("pick", {"object": name}, tick)

    def place(self, name, target, tick):
        self._call("place", {"object": name, "target": target}, tick)


class SO101Arm:
    """Real-arm robot adapter for the runner: telemetry(), step(action), frames(), observation(), hz.

    UNTESTED on hardware. Uses LeRobot's SO-101 follower; load is the Feetech Present_Load register
    (signed, ~0.1 % units, scaled to -1..1) and aperture is the gripper position scaled by the calibrated range.
    Thresholds in MonitorConfig were tuned in sim: expect to re-tune empty_aperture and collision_load on the arm.
    """

    def __init__(self, port=None, *, cameras=None, hz=25.0, gripper_open=None, gripper_closed=None):
        from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

        cfg = SOFollowerRobotConfig(port=port or os.environ.get("SO101_PORT", "/dev/ttyACM0"),
                                    cameras=cameras or {})
        self.robot = SOFollower(cfg)
        self.robot.connect()
        self.hz, self.t0, self.last_cmd = hz, time.monotonic(), None
        self.open = gripper_open if gripper_open is not None else float(os.environ.get("SO101_GRIPPER_OPEN", 60))
        self.closed = gripper_closed if gripper_closed is not None else float(os.environ.get("SO101_GRIPPER_CLOSED", 0))
        self._prev = None

    def _read(self, register):
        bus = self.robot.bus
        vals = bus.sync_read(register)
        return np.array([vals[f"{j}"] for j in JOINTS], dtype=float)

    def telemetry(self):
        t = time.monotonic() - self.t0
        q = self._read("Present_Position")
        load = np.clip(self._read("Present_Load") / 1000.0, -1, 1)
        qd = np.zeros(6) if self._prev is None else (q - self._prev[1]) / max(1e-3, t - self._prev[0])
        self._prev = (t, q)
        cmd = q if self.last_cmd is None else self.last_cmd
        span = self.open - self.closed
        return {"t": t, "q": np.deg2rad(q), "qd": np.deg2rad(qd), "cmd": np.deg2rad(cmd), "load": load,
                "aperture": float(np.clip((q[5] - self.closed) / span, 0, 1)),
                "cmd_aperture": float(np.clip((cmd[5] - self.closed) / span, 0, 1))}

    def step(self, action):
        a = np.asarray(action, dtype=float)       # LeRobot units, straight from the VLA or the agent
        self.robot.send_action({f"{j}.pos": float(v) for j, v in zip(JOINTS, a)})
        self.last_cmd = a
        time.sleep(1.0 / self.hz)

    def frames(self):
        obs = self.robot.get_observation()
        return {k: v for k, v in obs.items() if isinstance(v, np.ndarray) and v.ndim == 3}

    def observation(self, images=True):
        obs = self.robot.get_observation()
        out = {STATE_KEY: np.array([obs[f"{j}.pos"] for j in JOINTS], dtype=np.float32)}
        if images:
            for cam in ("overhead", "wrist"):
                if cam in obs:
                    out[f"observation.images.{cam}"] = obs[cam]
        return out

    def close(self):
        self.robot.disconnect()
