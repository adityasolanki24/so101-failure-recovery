"""Official SO-101 MJCF assets; snapshots are integration state + complete binary model."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import mujoco as mj
import numpy as np
from mujoco import gl_context
from PIL import Image

ROOT = Path(__file__).resolve().parent / "assets"
JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]
STATE = mj.mjtState.mjSTATE_INTEGRATION
REVISION = "e68145d8bd793c27fa2c13e31369a616895c5acb"
CONTROL_FPS = 20


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


class _SafeRenderer(mj.Renderer):
    """MuJoCo 3.3.7's destructor assumes these fields survived construction."""

    def __init__(self, *args, **kwargs):
        self._mjr_context = None
        self._gl_context = None
        try:
            super().__init__(*args, **kwargs)
        except BaseException:
            self.close()
            raise


class World:
    width, height = 480, 360

    def __init__(self, progress=None):
        self._progress = progress or (lambda message: None)
        self._progress("Checking assets and compiling the SO-101 model...")
        manifest = json.loads((ROOT / "manifest.json").read_text())
        for name, expected in manifest["sha256"].items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Asset integrity mismatch: {name}")
        spec = mj.MjSpec.from_file(str(ROOT / "so101_tabletop.xml"))
        arm = mj.MjSpec.from_file(str(ROOT / "robotstudio_so101" / "so101.xml"))
        for name in dir(arm.option):
            if not name.startswith("_"):
                setattr(spec.option, name, getattr(arm.option, name))
        for material in arm.materials:
            if not material.name.startswith("sts3215"):
                material.rgba = [0.30, 0.62, 0.68, 1]
        spec.attach(arm, site="so101_mount", prefix="")
        self.model = spec.compile()
        self._progress("Model compiled.")
        self._init_data()
        self.seed = None
        self.rng = np.random.default_rng(0)
        self.steps = 0
        self.max_steps = 30000
        self.events = []
        self.frame_callback = None
        self.transition_recorder = None
        self.telemetry = None
        self.live = None
        self.deadline = float("inf")

    def _init_data(self):
        self.data = mj.MjData(self.model)
        self.control_steps = round(1 / (CONTROL_FPS * self.model.opt.timestep))
        if not np.isclose(
            self.control_steps * self.model.opt.timestep, 1 / CONTROL_FPS
        ):
            raise ValueError("Physics timestep must divide the control period exactly")
        self.qadr = np.array([self.model.joint(n).qposadr[0] for n in JOINTS])
        self.dadr = np.array([self.model.joint(n).dofadr[0] for n in JOINTS])
        self.aids = np.array([self.model.actuator(n).id for n in JOINTS])
        self.limits = self.model.actuator_ctrlrange[self.aids].copy()
        self.site = self.model.site("gripperframe").id
        self.base = self.model.body("base").id
        self._progress(
            "Initializing rendering: "
            f"{gl_context.GLContext.__module__}, {self.width}×{self.height}..."
        )
        self.renderer = _SafeRenderer(self.model, self.height, self.width)
        self._progress("Cameras ready: top and wrist_cam.")
        self.render_option = mj.MjvOption()
        self.render_option.geomgroup[3:] = (
            0  # hide collision hulls, retain visual meshes
        )
        self.steps = 0

    def close(self):
        self.renderer.close()

    def reset(self, seed=7):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        mj.mj_resetData(self.model, self.data)
        self.events = []
        self.steps = 0
        self.deadline = float("inf")
        self.max_steps = 30000
        self.data.qpos[self.qadr] = np.deg2rad([0, -60, 60, 35, 0, 65])
        self.data.ctrl[self.aids] = self.data.qpos[self.qadr]
        # Controlled, disjoint workspace distribution. All objects remain dynamic, no welds.
        placements = {
            "red_cube": [0.22, -0.055],
            "green_cube": [0.32, -0.13],
            "blue_cube": [0.32, 0.05],
            "yellow_cube": [0.12, -0.15],
        }
        for name, xy in placements.items():
            a = self.model.jnt_qposadr[self.model.body(name).jntadr[0]]
            self.data.qpos[a : a + 3] = [
                *(np.array(xy) + self.rng.uniform(-0.012, 0.012, 2)),
                0.015,
            ]
            yaw = self.rng.uniform(-0.15, 0.15)
            self.data.qpos[a + 3 : a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.model.body_pos[self.model.body("box").id] = [
            0.20 + self.rng.uniform(-0.008, 0.008),
            0.12 + self.rng.uniform(-0.008, 0.008),
            0,
        ]
        mj.mj_forward(self.model, self.data)
        if self.live is not None:
            self.live.bind(self)
        if self.telemetry is not None:
            self.telemetry.model_changed(self, "scene_reset")
        self.advance(150)
        return self.robot_state()

    def advance(self, n):
        import time

        for _ in range(int(n)):
            if self.steps >= self.max_steps:
                raise RuntimeError("simulation_step_budget_exceeded")
            if time.monotonic() > self.deadline:
                raise TimeoutError("execution_wall_time_exceeded")
            if self.transition_recorder is not None:
                self.transition_recorder.before_step(self)
            if self.telemetry is not None:
                self.telemetry.before_step(self)
            mj.mj_step(self.model, self.data)
            self.steps += 1
            if self.transition_recorder is not None:
                self.transition_recorder.after_step(self)
            if self.telemetry is not None:
                self.telemetry.after_step(self)
            for c in self.data.contact:
                if c.dist < -0.001:
                    ids = (int(c.geom1), int(c.geom2))
                    table = self.model.geom("table").id
                    if table in ids:
                        other = ids[1] if ids[0] == table else ids[0]
                        if self.model.geom_bodyid[other] not in [
                            self.model.body(x).id
                            for x in [
                                "red_cube",
                                "green_cube",
                                "blue_cube",
                                "yellow_cube",
                            ]
                        ]:
                            event = {
                                "kind": "table_penetration",
                                "step": self.steps,
                                "depth_m": float(-c.dist),
                                "geom": other,
                            }
                            self.events.append(event)
                            raise RuntimeError(f"table_penetration: {event}")
            if self.frame_callback and self.steps % 40 == 0:
                self.frame_callback(self)
            if self.live is not None:
                self.live.tick(self)

        self.sync()

    def sync(self):
        # mj_step integrates qpos after computing transforms. Canonicalize derived
        # fields at the new qpos without changing any saved integration variables.
        state = self.integration_state()
        mj.mj_forward(self.model, self.data)
        mj.mj_setState(self.model, self.data, state, STATE)

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (6,) or not np.all(np.isfinite(action)):
            raise ValueError("action must be six finite joint targets in radians")
        if np.any(action < self.limits[:, 0]) or np.any(action > self.limits[:, 1]):
            raise ValueError("joint_limit_violation")
        self.data.ctrl[self.aids] = action
        self.advance(7)
        return self.robot_state()

    def ee(self):
        return self.data.site_xpos[self.site].copy()

    def base_transform(self):
        return self.data.xpos[self.base], self.data.xmat[self.base].reshape(3, 3)

    def world_to_base(self, xyz):
        p, r = self.base_transform()
        return (np.asarray(xyz) - p) @ r

    def robot_state(self):
        opening = (self.data.qpos[self.qadr[5]] - self.limits[5, 0]) / np.ptp(
            self.limits[5]
        )
        return {
            "joint_names": JOINTS,
            "qpos_rad": self.data.qpos[self.qadr].tolist(),
            "qvel_rad_s": self.data.qvel[self.dadr].tolist(),
            "commands_rad": self.data.ctrl[self.aids].tolist(),
            "ee_xyz_base_m": self.world_to_base(self.ee()).tolist(),
            "gripper_opening": float(opening),
            "sim_time": float(self.data.time),
        }

    def render(self, camera="top", depth=False):
        self.sync()
        name = {"wrist": "wrist_cam"}.get(camera, camera)
        if name not in ("top", "wrist_cam", "front"):
            raise ValueError("unknown camera")
        self.renderer.update_scene(
            self.data, camera=name, scene_option=self.render_option
        )
        if depth:
            self.renderer.enable_depth_rendering()
        try:
            return self.renderer.render().copy()
        finally:
            self.renderer.disable_depth_rendering()

    def images(self, folder, prefix=""):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        paths = {}
        for name in ["top", "wrist"]:
            path = folder / f"{prefix}{name}.png"
            Image.fromarray(self.render(name)).save(path)
            paths[name] = str(path)
        return paths

    def integration_state(self):
        state = np.empty(mj.mj_stateSize(self.model, STATE))
        mj.mj_getState(self.model, self.data, state, STATE)
        return state

    def fingerprint(self):
        h = hashlib.sha256(self.integration_state().tobytes())
        for arr in (
            self.model.body_pos,
            self.model.body_quat,
            self.model.cam_pos,
            self.model.cam_quat,
            self.model.cam_fovy,
        ):
            h.update(arr.tobytes())
        return h.hexdigest()

    def save_snapshot(self, path, *, task, failure, attempted_action, observed_failure):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        mj.mj_saveModel(self.model, str(path / "model.mjb"), None)
        np.savez_compressed(path / "state.npz", integration=self.integration_state())
        meta = {
            "schema": 1,
            "state_spec": int(STATE),
            "mujoco_version": mj.__version__,
            "asset_revision": REVISION,
            "seed": self.seed,
            "task": task,
            "failure": failure,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "steps": self.steps,
            "rng_state": self.rng.bit_generator.state,
            "robot": self.robot_state(),
            "attempted_action": attempted_action,
            "observed_failure": observed_failure,
            "fingerprint": self.fingerprint(),
            "model_sha256": hashlib.sha256(
                (path / "model.mjb").read_bytes()
            ).hexdigest(),
        }
        self.images(path)
        write_json(path / "metadata.json", meta)
        return meta

    def restore_snapshot(self, path):
        path = Path(path)
        meta = json.loads((path / "metadata.json").read_text())
        if (
            meta["mujoco_version"] != mj.__version__
            or meta["asset_revision"] != REVISION
            or meta["state_spec"] != int(STATE)
        ):
            raise ValueError("snapshot_version_mismatch")
        if (
            hashlib.sha256((path / "model.mjb").read_bytes()).hexdigest()
            != meta["model_sha256"]
        ):
            raise ValueError("snapshot_model_integrity_mismatch")
        self.renderer.close()
        self.model = mj.MjModel.from_binary_path(str(path / "model.mjb"))
        self._init_data()
        with np.load(path / "state.npz", allow_pickle=False) as arrays:
            state = arrays["integration"].copy()
        mj.mj_setState(self.model, self.data, state, STATE)
        mj.mj_forward(self.model, self.data)
        # Forward computes derived transforms but may update solver warmstart; retain exact integration state.
        mj.mj_setState(self.model, self.data, state, STATE)
        self.steps = meta["steps"]
        self.seed = meta["seed"]
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = meta["rng_state"]
        self.events = []
        if self.fingerprint() != meta["fingerprint"]:
            raise ValueError("snapshot_state_integrity_mismatch")
        if self.live is not None:
            self.live.bind(self)
        if self.telemetry is not None:
            self.telemetry.model_changed(
                self, "snapshot_restored", fingerprint=meta["fingerprint"]
            )
        return meta

    def verify_task_success(self, stable_steps=160):
        red = self.model.body("red_cube").id
        box = self.model.body("box").id
        geom = int(self.model.body_geomadr[red])
        corners = np.array(
            [
                [x, y, z]
                for x in [-0.015, 0.015]
                for y in [-0.015, 0.015]
                for z in [-0.015, 0.015]
            ]
        )
        history = []
        start = self.data.xpos[red].copy()
        for _ in range(stable_steps):
            self.advance(1)
            rotation = self.data.xmat[box].reshape(3, 3)
            vertices = (
                corners @ self.data.xmat[red].reshape(3, 3).T
                + self.data.xpos[red]
                - self.data.xpos[box]
            ) @ rotation
            inside = bool(
                np.all(np.abs(vertices[:, :2]) < 0.0455)
                and np.min(vertices[:, 2]) > 0.002
                and np.max(vertices[:, 2]) < 0.036
            )
            contact = any(
                geom in [c.geom1, c.geom2]
                and self.model.geom_bodyid[c.geom2 if c.geom1 == geom else c.geom1]
                not in [0, box]
                for c in self.data.contact
            )
            a = self.model.jnt_dofadr[self.model.body_jntadr[red]]
            speed = float(np.linalg.norm(self.data.qvel[a : a + 6]))
            released = bool(
                self.robot_state()["gripper_opening"] > 0.45 and not contact
            )
            history.append({"inside": inside, "released": released, "speed": speed})
        success = all(
            h["inside"] and h["released"] and h["speed"] < 0.03 for h in history
        )
        return {
            "success": success,
            "red_inside_entire_window": all(h["inside"] for h in history),
            "released_entire_window": all(h["released"] for h in history),
            "stable_steps": stable_steps,
            "stable_seconds": stable_steps * self.model.opt.timestep,
            "max_speed": max(h["speed"] for h in history),
            "displacement_m": float(np.linalg.norm(self.data.xpos[red] - start)),
            "red_xyz_world_m": self.data.xpos[red].tolist(),
            "limits": "Only red cube in this box, open gripper, all eight cube corners inside; no real hardware validation.",
        }
