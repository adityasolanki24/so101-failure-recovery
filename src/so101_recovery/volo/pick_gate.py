"""Frozen MuJoCo layouts and independent physics scorer for the teacher-off pick gate."""
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from .sim import BlocksSim, CLOSED, OPEN


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


GATE = json.loads(Path(__file__).with_name("pick_gate.json").read_text(encoding="utf-8"))
GATE_SHA = digest(GATE)
LAYOUTS = {layout["id"]: layout for layout in GATE["layouts"]}
STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION


class PickScore:
    """Observe synchronized physics samples. A gap in force-bearing contact resets the hold clock."""

    def __init__(self, initial_z):
        self.initial_z = initial_z
        self.contact_since = None
        self.longest_hold_s = self.max_lift_m = 0.0
        self.closed = False
        self.reason = None

    def observe(self, t, z, fixed, moving, cmd_aperture):
        if self.reason:
            return
        lift = z - self.initial_z
        self.max_lift_m = max(self.max_lift_m, lift)
        if self.closed and cmd_aperture > GATE["reopened_cmd_aperture"]:
            self.reason = "reopened_before_hold"
            return
        self.closed |= cmd_aperture < GATE["closed_cmd_aperture"]
        if fixed and moving and lift >= GATE["lift_m"]:
            if self.contact_since is None:
                self.contact_since = t
            hold = t - self.contact_since
            self.longest_hold_s = max(self.longest_hold_s, hold)
            if hold + 1e-10 >= GATE["continuous_bilateral_jaw_contact_s"]:
                self.reason = "lifted_and_held"
        else:
            self.contact_since = None


class PickScene(BlocksSim):
    def __init__(self, layout_id, *, hz=25, width=160, height=120):
        self.layout = LAYOUTS[layout_id]
        super().__init__(self.layout["seed"], width=width, height=height)
        env = self.env
        for name, (x, y, yaw) in self.layout["blocks_xy_yaw"].items():
            q = env.data.joint(name).qpos
            q[:2] = (x, y)
            q[3:] = (np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        env.model.geom("bowl").pos[:2] = self.layout["bowl_xy"]
        env.goal[:2] = self.layout["bowl_xy"]
        mujoco.mj_forward(env.model, env.data)
        self.hz = hz
        self.dt = env.model.opt.timestep
        if not (0 < self.hz <= 1 / self.dt):
            raise ValueError("Control frequency must fit the physics sample rate")
        self._substeps = 0
        self._red = env.model.geom(GATE["target"]).id
        names = [env.model.geom(i).name for i in range(env.model.ngeom)]
        self._fixed = {i for i, n in enumerate(names) if n.startswith("fixed_jaw_")}
        self._moving = {i for i, n in enumerate(names) if n.startswith("moving_jaw_")}
        if not self._fixed or not self._moving:
            raise ValueError("Missing SO-101 jaw geometry")

    def frames(self):
        if self.env.renderer is None:
            self.env.renderer = mujoco.Renderer(self.env.model, height=self.height, width=self.width)
        rgb = {}
        for key, camera in (("overhead", "overhead"), ("wrist", "wrist_cam")):
            self.env.renderer.update_scene(self.env.data, camera=camera)
            rgb[key] = self.env.renderer.render().copy()
        return rgb

    def red_jaw_contacts(self):
        fixed = moving = False
        for contact in self.env.data.contact:
            g1, g2 = contact.geom
            if self._red not in (g1, g2) or contact.efc_address < 0:
                continue
            if self.env.data.efc_force[contact.efc_address] <= 0:
                continue
            jaw = g2 if g1 == self._red else g1
            fixed |= jaw in self._fixed
            moving |= jaw in self._moving
        return fixed, moving

    def step(self, action, score=None):
        action = np.asarray(action, dtype=float)
        if action.shape != (6,) or not np.isfinite(action).all():
            raise ValueError("Expected six finite absolute joint targets in radians")
        env = self.env
        env.data.ctrl[:] = np.clip(action, env.action_space.low, env.action_space.high)
        cmd_aperture = float(np.clip((env.data.ctrl[-1] - CLOSED) / (OPEN - CLOSED), 0, 1))
        end = round((self.ticks + 1) / (self.hz * self.dt))
        samples = []
        for _ in range(self._substeps, end):
            mujoco.mj_step(env.model, env.data)
            # Refresh contact forces and positions at the *same*, post-integration instant.
            mujoco.mj_forward(env.model, env.data)
            self._substeps += 1
            if score is not None:
                fixed, moving = self.red_jaw_contacts()
                z = float(self.object_pos(GATE["target"])[2])
                sample = [float(env.data.time), z, bool(fixed), bool(moving), cmd_aperture]
                samples.append(sample)
                score.observe(*sample)
                if score.reason:
                    break
        self.ticks += 1
        env.elapsed_steps += 1
        return samples

    def integration_state(self):
        state = np.empty(mujoco.mj_stateSize(self.env.model, STATE_SPEC))
        mujoco.mj_getState(self.env.model, self.env.data, state, STATE_SPEC)
        return state

    def save_state(self, path):
        np.savez(path, state=self.integration_state(), layout_id=self.layout["id"], gate_sha256=GATE_SHA,
                 ticks=self.ticks, substeps=self._substeps, hz=self.hz, mujoco_version=mujoco.__version__)

    def restore_state(self, path):
        with np.load(path, allow_pickle=False) as snapshot:
            if (str(snapshot["gate_sha256"]) != GATE_SHA or int(snapshot["layout_id"]) != self.layout["id"]
                    or float(snapshot["hz"]) != self.hz or str(snapshot["mujoco_version"]) != mujoco.__version__):
                raise ValueError("Snapshot layout, physics version or clock differs from this scene")
            mujoco.mj_setState(self.env.model, self.env.data, snapshot["state"], STATE_SPEC)
            self.ticks = self.env.elapsed_steps = int(snapshot["ticks"])
            self._substeps = int(snapshot["substeps"])
            mujoco.mj_forward(self.env.model, self.env.data)
