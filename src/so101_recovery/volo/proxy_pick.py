"""Run a seeded SO-101 recovery through the pinned NVIDIA/Aryan VoLo WebSocket proxy."""
import argparse
import asyncio
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

import mujoco
import numpy as np
from websockets.asyncio.server import serve
from websockets.sync.client import connect
from vlm_orchestrator.protocols.openpi_ws import OpenpiWsSession
from vlm_orchestrator.proxy import OrchestratorProxy, ProxyConfig
from vlm_orchestrator.strategies.passthrough import PassthroughStrategy
from vlm_orchestrator.strategies.base import StrategyContext
from vlm_orchestrator.utils import codec

from .backend import JOINTS, SO101PolicyBackend
from .episode_log import read_mcap
from .judge import SimStateJudge
from .planner import rule_plan
from .runner import VoLoRunner
from .sim import BlocksSim, FakeVLA, Motion, SimSkills, home_segments, pick_segments

TASK = "put the red block in the bowl"
TARGET = "red_block"


class MeasuredScene(BlocksSim):
    def __init__(self, seed):
        super().__init__(seed)
        self.frame_tick = -1
        self.trace = []

    def frames(self):
        # The control client, judge and recorder share the exact RGB exposure at each tick.
        if self.frame_tick != self.ticks:
            if self.env.renderer is None:
                self.env.renderer = mujoco.Renderer(self.env.model, height=self.height, width=self.width)
            self.rgb = {}
            for name, camera in (("overhead", "overhead"), ("wrist", "wrist_cam")):
                self.env.renderer.update_scene(self.env.data, camera=camera)
                self.rgb[name] = self.env.renderer.render().copy()
            self.frame_tick = self.ticks
        return self.rgb

    def step(self, action):
        super().step(action)
        self.trace.append(np.concatenate((self.env.data.ctrl[:6], self.env.data.qpos[:6], self.object_pos(TARGET))))

    def telemetry(self):
        return {**super().telemetry(), "red_xyz_m": self.object_pos(TARGET),
                "tool_xyz_m": self.tool_pos()}


class StudentBackend:
    """The deterministic MuJoCo policy behind the upstream proxy's BackendConnection interface."""

    async def connect(self):
        return self

    async def recv_metadata(self):
        return {"model": "simulated_offset_policy", "joints": list(JOINTS), "units": "radians"}

    async def infer(self, obs):
        if "rescue_request" in obs or "teacher_skill" in obs:
            raise RuntimeError("A teacher request reached the student backend")
        joints = np.concatenate((obs["observation/joint_position"], obs["observation/gripper_position"]))
        overhead = obs["observation/exterior_image_1_left"]
        wrist = obs["observation/wrist_image_left"]
        if joints.shape != (6,) or any(im.ndim != 3 or im.shape[-1] != 3 for im in (overhead, wrist)):
            raise ValueError("Invalid SO-101 state or camera shape")
        observation = {"observation.state": joints, "observation.images.overhead": overhead,
                       "observation.images.wrist": wrist}
        return {"actions": self.policy.act(observation, obs["step_instruction"]), "actor": "student"}

    async def close(self):
        pass


class RecoveryTool:
    """A simulated teacher invoked by the upstream proxy's native grasp-tool branch."""

    def __init__(self, sim, route):
        self.sim, self.route = sim, route
        self.skill = self.motion = None

    def step(self, obs, state):
        if "rescue_request" in obs:
            # A routing response carries no motion command.
            return {"route": self.route, "actions": np.empty((0, 6)), "actor": "supervisor"}
        skill = obs["teacher_skill"]
        if self.route != "teacher" or skill not in ("home", "pick"):
            raise ValueError("No authorized simulated recovery for this request")
        if self.skill != skill:
            segments = home_segments(self.sim.tool_pos()) if skill == "home" else pick_segments(self.sim.perceive(TARGET))
            self.motion = Motion(self.sim, segments)
            self.skill = skill
        action = self.motion.act()
        return {"actions": action[None, :], "done": self.motion.done, "actor": "teacher"}


class PickSupervisor(PassthroughStrategy):
    def __init__(self, ctx, backend):
        super().__init__(ctx)
        self.backend = backend

    def process(self, obs, state):
        if "rescue_request" in obs:
            evidence = obs["rescue_request"]
            supported = (evidence["class"] == "missed_grasp" and evidence["skill"] == "pick"
                         and evidence["object"] == TARGET and evidence["holding"] is None)
            state.grasp_tool_executor = RecoveryTool(self.backend.policy.sim, "teacher" if supported else "abort")
            state.grasp_tool_active = True
            state.grasp_tool_target = evidence["object"]
        elif "teacher_skill" not in obs:
            state.grasp_tool_active = False
            state.grasp_tool_executor = None
        return obs, state


class ProxyClient:
    needs_images = True
    name = "simulated_offset_policy_via_volo"

    def __init__(self, ws, sim, episode):
        self.ws, self.sim, self.episode = ws, sim, episode
        self.packer = codec.Packer()
        meta = codec.unpackb(ws.recv(timeout=15))
        if not meta.get("orchestrator") or meta["joints"] != list(JOINTS) or meta["units"] != "radians":
            raise RuntimeError(f"Unexpected proxy handshake: {meta}")
        self.student_actions = self.teacher_actions = 0

    def request(self, obs, instruction, **extra):
        q = obs["observation.state"]
        self.ws.send(self.packer.pack({
            "prompt": TASK, "__episode_id": self.episode, "__step": self.sim.ticks, "step_instruction": instruction,
            "observation/joint_position": q[:5], "observation/gripper_position": q[5:],
            "observation/exterior_image_1_left": obs["observation.images.overhead"],
            "observation/wrist_image_left": obs["observation.images.wrist"], **extra,
        }))
        return codec.unpackb(self.ws.recv(timeout=30))

    def act(self, obs, instruction):
        reply = self.request(obs, instruction)
        actions = np.asarray(reply["actions"])
        if reply["actor"] != "student" or actions.shape != (1, 6) or not np.isfinite(actions).all():
            raise ValueError("Invalid student action from the proxy")
        self.student_actions += 1
        return actions

    def decide(self, record):
        evidence = {"class": record.failure_class, "skill": record.step["skill"], "object": record.step["object"],
                    "holding": record.evidence["camera"]["holding"]}
        reply = self.request(self.sim.observation(), record.step["instruction"], rescue_request=evidence)
        if reply["actor"] != "supervisor" or not reply["orchestrator_grasp_tool"]["active"]:
            raise RuntimeError("The NVIDIA proxy did not authorize a routing decision")
        return {"route": reply["route"], "owner": "PickSupervisor", "reason": record.reason}

    def _skill(self, skill, tick):
        for _ in range(500):
            reply = self.request(self.sim.observation(), "pick up the red block", teacher_skill=skill)
            actions = np.asarray(reply["actions"])
            if (reply["actor"] != "teacher" or not reply["orchestrator_grasp_tool"]["active"]
                    or actions.shape != (1, 6) or not np.isfinite(actions).all()):
                raise RuntimeError("Invalid grasp-tool response")
            self.sim.step(actions[0])
            self.teacher_actions += 1
            tick()
            if reply["done"]:
                return
        raise RuntimeError(f"Teacher exceeded step budget for {skill}")

    def home(self, tick):
        self._skill("home", tick)

    def pick(self, name, tick):
        if name != TARGET:
            raise ValueError(name)
        self._skill("pick", tick)


class Trial:
    """Give each trial a fresh seed and keep all rendering on its simulation thread."""

    def __init__(self, mode, seed, root, run, fault):
        self.mode, self.seed, self.root, self.run, self.fault = mode, seed, root, run, fault
        self.backend = StudentBackend()
        self.counts = {}
        self.episode_id = f"{run}-{mode}"

    def simulate(self, url=None):
        sim = MeasuredScene(self.seed)
        try:
            student = FakeVLA(sim, self.fault, self.seed)
            self.backend.policy = student
            connection = connect(url, compression=None, max_size=None, open_timeout=15) if url else nullcontext(None)
            with connection as ws:
                source = ProxyClient(ws, sim, self.episode_id) if ws else student
                supervised = self.mode == "supervised"
                runner = VoLoRunner(sim, SO101PolicyBackend(source, needs_images=True),
                                    source if supervised else SimSkills(sim), SimStateJudge(sim), rule_plan,
                                    self.root, self.run, frame_every=1,
                                    rescue_decision=source.decide if supervised else None)
                runner.run_episode(TASK, sim.objects, self.episode_id, extra_meta={
                    "seed": self.seed, "sim": True, "injected_fault": self.fault, "execution": self.mode,
                    "student_type": "scripted fault injection", "teacher_type": "scripted MuJoCo IK",
                    "judge_type": "simulator state", "task_object": TARGET})
                if ws:
                    self.counts = {"student": source.student_actions, "teacher": source.teacher_actions}
                self.trace = np.array(sim.trace)
        finally:
            sim.env.close()

    async def serve(self, host, port, on_session):
        # Use the fork's real WebSocket session and its proxy's full request handler.
        async def handle(ws):
            await on_session(OpenpiWsSession(ws))

        async with serve(handle, host, port, compression=None, max_size=None) as server:
            url = f"ws://{host}:{server.sockets[0].getsockname()[1]}"
            await asyncio.to_thread(self.simulate, url)

    def execute(self):
        if self.mode == "direct":
            self.simulate()
        else:
            ctx = StrategyContext(vlm=None)
            strategy = PickSupervisor(ctx, self.backend) if self.mode == "supervised" else PassthroughStrategy(ctx)
            proxy = OrchestratorProxy(ProxyConfig(host="127.0.0.1", port=0, frontend=self, backend=self.backend,
                                                  strategy=strategy))
            proxy.serve_forever()


def measurements(folder):
    meta = json.loads((folder / "metadata.json").read_text())
    rows = list(read_mcap(folder / "episode.mcap", ["/so101/joint_states", "/volo/step"]))
    samples = [s for topic, _, s in rows if topic == "/so101/joint_states"]
    steps = [s for topic, _, s in rows if topic == "/volo/step"]
    student_pick = [s for s in samples if s["policy"] == "vla" and s["step"] == 0]
    teacher = [s for s in samples if s["policy"] == "agent"]
    teacher_end = next((s for s in steps if s["status"] == "rescue_ok"), None)
    initial_z = student_pick[0]["red_xyz_m"][2]
    report = {"first_failure": meta["first_failure"], "goal_ok": meta["goal_ok"], "rescued_steps": meta["rescued_steps"],
              "student_pick_max_lift_m": max(s["red_xyz_m"][2] for s in student_pick) - initial_z,
              "teacher_max_lift_m": max((s["red_xyz_m"][2] - initial_z for s in teacher), default=0.),
              "final_block_xyz_m": samples[-1]["red_xyz_m"], "control_ticks": len(samples),
              "teacher_range_s": [teacher[0]["t"], teacher[-1]["t"]] if teacher else None,
              "teacher_completed_step": teacher_end["index"] if teacher_end else None,
              "handoffs": [s for s in steps if s["status"] == "handoff"]}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs/proxy-pick"))
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("pick-%Y%m%dT%H%M%S%fZ"))
    args = parser.parse_args()
    if args.run_id in ("", ".", "..") or Path(args.run_id).name != args.run_id or "\\" in args.run_id:
        parser.error("--run-id must be a single directory name")
    results, traces = {}, {}
    for mode in ("direct", "passthrough", "supervised"):
        trial = Trial(mode, args.seed, args.out, args.run_id, "missed_grasp")
        print(f"Running {mode}, seed {args.seed}", flush=True)
        trial.execute()
        traces[mode] = trial.trace
        report = measurements(args.out / args.run_id / trial.episode_id)
        results[mode] = {**report, "episode_id": trial.episode_id, "proxy_action_counts": trial.counts}
    reference = traces["direct"]
    parity = {mode: bool(trace.shape == reference.shape and np.allclose(trace, reference, rtol=0, atol=1e-6))
              for mode, trace in traces.items() if mode != "direct"}
    run = results["supervised"]
    passed = (all(parity.values()) and run["goal_ok"] and run["first_failure"] == "missed_grasp"
              and run["rescued_steps"] == 1 and run["student_pick_max_lift_m"] < .005
              and run["teacher_max_lift_m"] > .03 and [s["route"] for s in run["handoffs"]] == ["teacher"]
              and sum(run["proxy_action_counts"].values()) == run["control_ticks"])
    summary = {"task": TASK, "seed": args.seed, "run_id": args.run_id, "passed": passed,
               "host": platform.node(), "mujoco": mujoco.__version__,
               "trajectory_parity_at_1e-6": parity, "trials": results}
    text = json.dumps(summary, indent=2)
    (args.out / args.run_id / "summary.json").write_text(text + "\n")
    print(text)
    if not passed:
        raise SystemExit("Pick verification failed; see summary.json")


if __name__ == "__main__":
    main()
