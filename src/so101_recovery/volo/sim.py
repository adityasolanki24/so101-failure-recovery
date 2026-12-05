"""MuJoCo stand-ins for the hardware: the blocks scene, a fake VLA that fails on purpose, and a scripted agent.

Nothing here is used on the real arm. The fake VLA reads the step instruction (not the planner's step object)
and simulator state; each fault reproduces one failure class physically, so the monitor sees real signals:
  missed_grasp   grasps 3 cm beside the block          dropped     the block slips out mid-carry (friction drop)
  wrong_object   grasps the lookalike green block      missed_target  releases 9 cm outside the bowl
  stuck          freezes, or oscillates, mid-approach  collision   drives the gripper into the table
  knocked        sweeps low through the green block    perception  3.5 cm calibration offset, shared with the agent
  wrong_plan     (a planner fault, not a VLA fault: see runner)
"""
import numpy as np

from physical_ai.control import end_effector_pose
from physical_ai.simulation import RobotEnv
from physical_ai.so101 import SO101_BLOCKS, SO101_BOWL, SO101_BOWL_RADIUS
from .planner import COLOURS

OPEN, CLOSED = .75, -.13          # gripper range, rad (jaw joint); aperture is normalised on this range
JAW = .5                          # how far skills open: enough for a 2 cm block, a narrower swing past neighbours
FAULTS = ("missed_grasp", "dropped", "wrong_object", "missed_target", "stuck", "collision", "knocked",
          "wrong_plan", "perception")


class BlocksSim:
    def __init__(self, seed, *, width=160, height=120, frame_every=5):
        self.env = RobotEnv("so101-blocks", steps=10**7)
        self.env.reset(seed=seed)
        self.objects = list(SO101_BLOCKS)
        self.width, self.height, self.frame_every = width, height, frame_every
        self.hz = 1 / (self.env.model.opt.timestep * self.env.frame_skip)
        self.ticks = 0
        self.calibration_offset = np.zeros(3)   # perception fault: what the "cameras" think minus truth
        self.slot = 0                           # next free spot in the bowl

    # --- state the robot side would see
    def telemetry(self):
        d, m = self.env.data, self.env.model
        q = d.qpos[:6].copy()
        cmd = d.ctrl[:6].copy()
        span = OPEN - CLOSED
        return {"t": self.ticks / self.hz, "q": q, "qd": d.qvel[:6].copy(), "cmd": cmd,
                "load": d.actuator_force[:6] / m.actuator_forcerange[:6, 1],
                "aperture": float(np.clip((q[5] - CLOSED) / span, 0, 1)),
                "cmd_aperture": float(np.clip((cmd[5] - CLOSED) / span, 0, 1))}

    def observation(self, images=True):
        """LeRobot-style observation with the shared keys (6-D state in rad, HxWx3 uint8 images)."""
        obs = {"observation.state": self.env.data.qpos[:6].astype(np.float32)}
        if images:
            f = self.frames()
            obs["observation.images.overhead"], obs["observation.images.wrist"] = f["overhead"], f["wrist"]
        return obs

    def frames(self):
        out = {}
        for key, cam in (("overhead", "overhead"), ("wrist", "wrist_cam")):
            out[key] = self.env.camera_observation(self.width, self.height, camera=cam)["rgb"]
        return out

    def step(self, action):
        self.env.step(np.asarray(action, dtype=float))
        self.ticks += 1

    # --- ground truth, used by SimStateJudge and the fakes only
    def object_pos(self, name):
        return self.env.data.body(name).xpos.copy()

    def tool_pos(self):
        return self.env.data.site_xpos[self.env.tool].copy()

    def target_region(self, target):
        return np.array([*SO101_BOWL, 0.]), SO101_BOWL_RADIUS

    def perceive(self, name):
        """What the (simulated) cameras say an object's position is: truth plus any calibration error."""
        if name == "bowl":
            return self.place_spot() + self.calibration_offset
        return self.object_pos(name) + self.calibration_offset

    def place_spot(self):
        offsets = [(-.016, -.012), (.016, .012), (0, 0)]
        dx, dy = offsets[self.slot % len(offsets)]
        return np.array([SO101_BOWL[0] + dx, SO101_BOWL[1] + dy, .01])


class Motion:
    """Cartesian waypoints, linearly interpolated over each segment (smooth, like the agent's scripts)."""

    def __init__(self, sim, segments):
        self.sim, self.segments = sim, list(segments)
        self.k, self.i, self.start = 0, 0, sim.tool_pos()

    @property
    def done(self):
        return self.k >= len(self.segments)

    def act(self):
        env = self.sim.env
        if self.done:
            return env.data.ctrl.copy()
        target, jaw, n = self.segments[self.k]
        frac = min(1., (self.i + 1) / max(1, int(.7 * n)))
        point = self.start + frac * (np.asarray(target) - self.start)
        action = end_effector_pose(env, point, gripper=jaw, tool_z=[0, 0, 1], max_delta=.06)
        self.i += 1
        if self.i >= n:
            self.k, self.i, self.start = self.k + 1, 0, np.asarray(target, dtype=float)
        return action


def pick_segments(p, approach=.057):
    return [(p + [0, 0, approach], JAW, 35), (p + [0, 0, .004], JAW, 30), (p + [0, 0, .004], CLOSED, 20),
            (p + [0, 0, .065], CLOSED, 40)]


def home_segments(p):
    return [(np.array([p[0], p[1], .09]), JAW, 25), (np.array([.2, 0, .1]), JAW, 30)]


def place_segments(t):
    return [(t + [0, 0, .065], CLOSED, 45), (t + [0, 0, .018], CLOSED, 30), (t + [0, 0, .018], JAW, 18),
            (t + [0, 0, .07], JAW, 30)]


def parse_object(instruction, objects):
    text = instruction.lower()
    return next((o for o in objects if o.split("_")[0] in text and o.split("_")[0] in COLOURS), None)


class FakeVLA:
    """Action source with the VLA interface: act(observation, instruction) -> (n, 6) action chunk.
    `fault` names a FAULTS entry; it fires on the first step of the matching skill."""

    chunk = 1          # closed loop: IK is recomputed from the current state every tick
    name = "fake_vla"
    needs_images = False

    def __init__(self, sim, fault=None, seed=0):
        self.sim, self.fault, self.rng = sim, fault, np.random.default_rng(seed)
        self.instruction, self.motion, self.fired = None, None, False
        self.t_step = 0
        if fault == "perception":
            sim.calibration_offset = np.array([.035, 0., 0.])

    def _new_motion(self, instruction):
        sim = self.sim
        self.t_step = 0
        self.fault_active = False
        obj = parse_object(instruction, sim.objects)
        if instruction.startswith("pick"):
            if self.fault == "wrong_object" and not self.fired:
                obj, self.fault_active = "green_block", True
            p = sim.perceive(obj)
            segs = pick_segments(p)
            if self.fault == "missed_grasp" and not self.fired:
                segs = pick_segments(p + [0, .03, 0])
                self.fault_active = True
            elif self.fault == "collision" and not self.fired:
                segs = segs[:1] + [(p + [.0, 0, -.05], OPEN, 60)]
                self.fault_active = True
            elif self.fault == "knocked" and not self.fired:
                g = sim.object_pos("green_block")
                away = (g - p) / np.linalg.norm(g - p)       # from the target block towards the lookalike
                side = np.array([-away[1], away[0], 0.])     # sweep across that line, pushing away from both
                start = g - side * .045
                paddle = .2       # jaw nearly shut (too narrow for a block to pass), but not a grasp command
                segs = [(start + [0, 0, .05], paddle, 30), (start + [0, 0, .006], paddle, 25),
                        (g + side * .045 + [0, 0, .006], paddle, 40), (g + [0, 0, .06], paddle, 20)] + pick_segments(p)
                self.fault_active = True
            elif self.fault in ("stuck",) and not self.fired:
                self.fault_active = True
            self.fired = self.fired or self.fault_active
            self.motion = Motion(sim, segs)
        else:
            t = sim.perceive("bowl")
            if self.fault == "missed_target" and not self.fired:
                t = t + [0, .09, 0]
                self.fired = self.fault_active = True
            elif self.fault == "dropped" and not self.fired:
                self.fired = self.fault_active = True
            sim.slot += 1
            self.motion = Motion(sim, place_segments(t))
            self.place_obj = obj

    def act(self, observation, instruction):
        sim = self.sim
        if instruction != self.instruction:
            self.instruction = instruction
            self._new_motion(instruction)
        actions = []
        for _ in range(self.chunk):
            self.t_step += 1
            a = self.motion.act()
            if self.fault_active and self.fault == "stuck" and self.t_step > 20:
                if not hasattr(self, "_hold"):
                    self._hold = a.copy()
                a = self._hold.copy()
                if self.rng_parity():
                    a[0] += .12 * np.sign(np.sin(self.t_step * 2 * np.pi / 12))
            if self.fault_active and self.fault == "dropped" and self.t_step in (25, 45):
                self._slip(on=self.t_step == 25)
            actions.append(a)
        return np.array(actions)

    def _slip(self, on):
        """Mid-carry slip: MuJoCo uses the larger friction of a contact pair, so lower both the block's and the
        robot's geoms for 20 ticks, then restore the robot (the block stays slippery)."""
        m, d = self.sim.env.model, self.sim.env.data
        body = m.body(self.place_obj).id
        if on:
            root = m.body_rootid[m.site_bodyid[self.sim.env.tool]]
            self._robot_geoms = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == root]
            self._saved = m.geom_friction[self._robot_geoms, 0].copy()
            m.geom_friction[self._robot_geoms, 0] = 1e-4
            m.geom_friction[m.geom(self.place_obj).id, 0] = 1e-4
            d.xfrc_applied[body, 2] = -.3        # plus a small tug (0.3 N, ~3x its weight), like a bump
        elif hasattr(self, "_saved"):
            m.geom_friction[self._robot_geoms, 0] = self._saved
            d.xfrc_applied[body, 2] = 0.

    def rng_parity(self):
        if not hasattr(self, "_osc"):
            self._osc = bool(self.rng.integers(2))
        return self._osc


class SimSkills:
    """Stand-in for the robot MCP's scripted skills (the robot agent). Each call runs to completion, calling
    `tick(policy="agent")` after every control step so the runner logs and monitors the rescue."""

    def __init__(self, sim):
        self.sim = sim

    def _run(self, segments, tick):
        motion = Motion(self.sim, segments)
        while not motion.done:
            self.sim.step(motion.act())
            tick()

    def home(self, tick):
        self._run(home_segments(self.sim.tool_pos()), tick)

    def release(self, tick):
        p = self.sim.tool_pos()
        self._run([(p, JAW, 15), (p + [0, 0, .04], JAW, 15)], tick)

    def pick(self, name, tick):
        self._run(pick_segments(self.sim.perceive(name)), tick)

    def place(self, name, target, tick):
        self._run(place_segments(self.sim.perceive(target)), tick)
        self.sim.slot += 1
