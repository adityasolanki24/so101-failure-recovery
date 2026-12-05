"""The Isaac SO-101 blocks scene: table, robot, three 2 cm blocks, a bowl disc, overhead and wrist cameras.

Same frame and keys as the MuJoCo `so101-blocks` scene (src/physical_ai/so101.py on volo-so101): robot base at the
origin, table top at z = 0, state and actions are 6 joint angles in rad (shoulder_pan .. gripper).
Isaac imports stay inside methods so scenario discovery runs on a laptop without Isaac.
"""
from __future__ import annotations

import math

import numpy as np

from . import kinematics as K
from .layouts import BLOCK, BOWL_RADIUS, COLOURS, layout

ALIASES = {  # USD DOF names seen in SO-101 conversions (Antioch's starter uses the same table)
    "shoulder_pan": ("shoulder_pan", "Rotation"),
    "shoulder_lift": ("shoulder_lift", "Pitch"),
    "elbow_flex": ("elbow_flex", "Elbow"),
    "wrist_flex": ("wrist_flex", "Wrist_Pitch"),
    "wrist_roll": ("wrist_roll", "Wrist_Roll"),
    "gripper": ("gripper", "Jaw"),
}
LINK_ALIASES = {name: (name, f"{name}_link") for name in K.LINKS}
LINK_ALIASES["gripper"] = ("gripper", "gripper_link", "Fixed_Jaw", "fixed_jaw")
OPEN, CLOSED = 0.75, -0.13   # gripper rad; VoLo normalises aperture on this range
OVERHEAD_POS = (0.2, 0.0, 0.62)
OVERHEAD_FOVY_DEG = 46.0
BLOCK_MU = (1.5, 1.3)          # static, dynamic
BLOCK_MASS = 0.009


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])


def quat_yaw(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class IsaacSO101:
    def __init__(self, layout_id: int = 0, *, image_size=(480, 640), hz: float = 25.0, physics_hz: float = 150.0,
                 robot_asset: str = "robots/so101-follower", robot_version: str = "v2"):
        self.layout = layout(layout_id)
        self.h, self.w = image_size
        self.hz, self.physics_hz = hz, physics_hz
        self.substeps = max(1, round(physics_hz / hz))
        self.robot_asset, self.robot_version = robot_asset, robot_version
        self.ticks = 0
        self.last_cmd = None
        self.annotators = {}
        self.products = []
        self.link_paths = {}
        self._fresh_frame = False

    # ------------------------------------------------------------------ build
    def build(self) -> None:
        import antioch
        from isaacsim.core.api.materials import PhysicsMaterial
        from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid, VisualCylinder
        from isaacsim.core.experimental.prims import Articulation
        from pxr import Usd, UsdLux, UsdPhysics

        self.world = world = antioch.world()
        self.stage = stage = antioch.stage()
        try:
            world.scene.add_default_ground_plane(z_position=-0.75)
        except TypeError:
            world.scene.add_ground_plane()
        UsdLux.DomeLight.Define(stage, "/World/DomeLight").CreateIntensityAttr(900)
        sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
        sun.CreateIntensityAttr(2500)
        sun.CreateAngleAttr(1.0)

        table_mat = PhysicsMaterial("/World/Materials/table", static_friction=1.15, dynamic_friction=1.0,
                                    restitution=0.0)
        world.scene.add(FixedCuboid(prim_path="/World/table", name="table", position=np.array([0.18, 0, -0.018]),
                                    scale=np.array([0.78, 0.70, 0.036]), size=1.0,
                                    color=np.array([0.28, 0.33, 0.40]), physics_material=table_mat))
        self.blocks, self.block_mats = {}, {}
        for name, (x, y, yaw) in self.layout.blocks.items():
            block_mat = self.block_mats[name] = PhysicsMaterial(
                f"/World/Materials/{name}", static_friction=BLOCK_MU[0], dynamic_friction=BLOCK_MU[1], restitution=0.0)
            self.blocks[name] = world.scene.add(DynamicCuboid(
                prim_path=f"/World/{name}", name=name, position=np.array([x, y, BLOCK / 2 + 1e-4]),
                orientation=yaw_quat(yaw), size=BLOCK, mass=BLOCK_MASS, color=np.array(COLOURS[name]),
                physics_material=block_mat))
        bx, by = self.layout.bowl
        self.bowl = world.scene.add(VisualCylinder(prim_path="/World/bowl", name="bowl",
                                                   position=np.array([bx, by, 0.0006]), radius=BOWL_RADIUS,
                                                   height=0.001, color=np.array([0.93, 0.93, 0.88])))
        antioch.load_asset(self.robot_asset, prim_path="/World/so101", version=self.robot_version)
        world.reset()

        roots = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath("/World/so101"))
                 if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        if len(roots) != 1:
            raise ValueError(f"expected one articulation root, found {roots}")
        self.robot = Articulation(roots[0])
        self.dof_names = list(self.robot.dof_names)
        self.idx = []
        for joint in K.JOINTS:
            hits = [self.dof_names.index(n) for n in ALIASES[joint] if n in self.dof_names]
            if len(hits) != 1:
                raise ValueError(f"no unique DOF for {joint}: {self.dof_names}")
            self.idx.append(hits[0])
        lo, hi = (a.numpy()[0, self.idx] for a in self.robot.get_dof_limits())
        self.lower, self.upper = np.asarray(lo, float), np.asarray(hi, float)
        try:
            self.max_effort = np.asarray(self.robot.get_dof_max_efforts().numpy()[0, self.idx], float)
        except Exception:  # noqa: BLE001 - API differs across Isaac builds; load then reads zeros
            self.max_effort = None

        bodies = {p.GetName(): str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath("/World/so101"))
                  if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        self.rigid_bodies = sorted(bodies)
        for link, names in LINK_ALIASES.items():
            for n in names:
                if n in bodies:
                    self.link_paths[link] = bodies[n]
                    break
        if "gripper" not in self.link_paths:
            raise ValueError(f"cannot find the gripper link among {self.rigid_bodies}")

        self.set_joints(K.HOME)
        self._make_cameras()
        for _ in range(int(0.5 * self.physics_hz)):     # let blocks settle
            world.step(render=False)
        self.start_pos = {n: self.block_pose(n)[0] for n in self.blocks}

    def _camera(self, path: str, fovy_deg: float):
        from pxr import UsdGeom

        cam = UsdGeom.Camera.Define(self.stage, path)
        focal = 1.8  # USD tenths-of-unit lens; apertures set for the vertical FOV at this aspect
        vap = 2 * focal * math.tan(math.radians(fovy_deg) / 2)
        cam.CreateFocalLengthAttr(focal)
        cam.CreateVerticalApertureAttr(vap)
        cam.CreateHorizontalApertureAttr(vap * self.w / self.h)
        cam.CreateClippingRangeAttr((0.005, 50.0))
        return cam

    def _make_cameras(self) -> None:
        import omni.replicator.core as rep
        from pxr import Gf, UsdGeom

        rep.orchestrator.set_capture_on_play(False)
        overhead = self._camera("/World/overhead_cam", OVERHEAD_FOVY_DEG)
        # MuJoCo overhead: xyaxes = (0,-1,0),(1,0,0): looks straight down, image up = world +x.
        m = Gf.Matrix4d(0, -1, 0, 0,  1, 0, 0, 0,  0, 0, 1, 0,  *OVERHEAD_POS, 1)
        UsdGeom.Xformable(overhead).AddTransformOp().Set(m)
        wrist_path = self.link_paths["gripper"] + "/wrist_cam"
        wrist = self._camera(wrist_path, K.WRIST_CAM_FOVY_DEG)
        w, x, y, z = K.WRIST_CAM_QUAT
        xf = UsdGeom.Xformable(wrist)
        xf.AddTranslateOp().Set(Gf.Vec3d(*K.WRIST_CAM_POS))
        xf.AddOrientOp().Set(Gf.Quatf(float(w), float(x), float(y), float(z)))
        self.camera_paths = {"overhead": "/World/overhead_cam", "wrist": wrist_path}
        for key, path in self.camera_paths.items():
            product = rep.create.render_product(path, (self.w, self.h))
            ann = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
            ann.attach([product])
            self.products.append(product)
            self.annotators[key] = ann

    def apply_layout(self, layout_id: int) -> None:
        """Move blocks and bowl to another fixed layout, send the arm home and let things settle."""
        self.layout = layout(layout_id)
        for name, (x, y, yaw) in self.layout.blocks.items():
            self.blocks[name].set_world_pose(np.array([x, y, BLOCK / 2 + 1e-4]), yaw_quat(yaw))
            self.blocks[name].set_linear_velocity(np.zeros(3))
            self.blocks[name].set_angular_velocity(np.zeros(3))
        bx, by = self.layout.bowl
        self.bowl.set_world_pose(np.array([bx, by, 0.0006]))
        self.set_joints(K.HOME)
        for _ in range(int(0.5 * self.physics_hz)):
            self.world.step(render=False)
        self.ticks = 0
        self.start_pos = {n: self.block_pose(n)[0] for n in self.blocks}

    # ------------------------------------------------------------------ state
    def q(self) -> np.ndarray:
        return self.robot.get_dof_positions().numpy()[0, self.idx].astype(float)

    def qd(self) -> np.ndarray:
        return self.robot.get_dof_velocities().numpy()[0, self.idx].astype(float)

    def set_joints(self, q) -> None:
        q = np.clip(np.asarray(q, float), self.lower, self.upper)
        self.robot.set_dof_positions([q], dof_indices=self.idx)
        self.robot.set_dof_velocities(np.zeros((1, 6)), dof_indices=self.idx)
        self.robot.set_dof_position_targets([q], dof_indices=self.idx)
        self.last_cmd = q

    def block_pose(self, name):
        pos, quat = self.blocks[name].get_world_pose()
        return np.asarray(pos, float), quat_yaw(np.asarray(quat, float))

    def link_pose(self, link):
        from isaacsim.core.experimental.prims import XformPrim

        pos, quat = XformPrim(self.link_paths[link]).get_world_poses()
        return pos.numpy()[0].astype(float), quat.numpy()[0].astype(float)

    def load(self) -> np.ndarray:
        """Joint effort / effort limit, -1..1 (VoLo's `load`); zeros if this Isaac build cannot report efforts."""
        if self.max_effort is None:
            return np.zeros(6)
        for getter in ("get_dof_projected_joint_forces", "get_measured_joint_efforts", "get_dof_efforts"):
            fn = getattr(self.robot, getter, None)
            if fn is None:
                continue
            try:
                e = np.asarray(fn().numpy()[0, self.idx], float)
            except Exception:  # noqa: BLE001
                continue
            return np.clip(e / np.maximum(self.max_effort, 1e-6), -1, 1)
        return np.zeros(6)

    def tool_pos(self) -> np.ndarray:
        return K.tool_pose(self.q())[0]

    def telemetry(self) -> dict:
        q = self.q()
        cmd = self.last_cmd if self.last_cmd is not None else q
        span = OPEN - CLOSED
        return {"t": self.ticks / self.hz, "q": q.tolist(), "qd": self.qd().tolist(), "cmd": list(map(float, cmd)),
                "load": self.load().tolist(),
                "aperture": float(np.clip((q[5] - CLOSED) / span, 0, 1)),
                "cmd_aperture": float(np.clip((cmd[5] - CLOSED) / span, 0, 1))}

    def truth(self) -> dict:
        out = {n: {"pos": self.block_pose(n)[0].tolist(), "yaw": self.block_pose(n)[1]} for n in self.blocks}
        out["bowl"] = {"pos": [*self.layout.bowl, 0.0], "radius": BOWL_RADIUS}
        out["tool"] = {"pos": self.tool_pos().tolist()}
        # VoLo BlocksSim names: object_pos (task object), target_region, objects, tool_pos
        out["object_pos"] = out[self.layout.target]["pos"]
        out["target_region"] = {"center": [*self.layout.bowl, 0.0], "radius": BOWL_RADIUS, "name": "bowl"}
        out["objects"] = sorted(self.blocks)
        out["tool_pos"] = out["tool"]["pos"]
        out["target"] = self.layout.target
        return out

    # ------------------------------------------------------------------ fault hooks (free sim arm only)
    def set_friction(self, name: str, mu: float | None = None, scale: float | None = None) -> None:
        """Set one block's friction: absolute `mu` (static = dynamic) or `scale` x default; scale=1 restores."""
        mat = self.block_mats[name]
        st, dy = (mu, mu) if mu is not None else (BLOCK_MU[0] * (scale or 1.0), BLOCK_MU[1] * (scale or 1.0))
        mat.set_static_friction(float(st))
        mat.set_dynamic_friction(float(dy))

    def push(self, name: str, force, duration: float = 0.05) -> None:
        """Apply `force` (N, world xyz) to a block for `duration` s as a velocity change; VoLo's `force` fault."""
        dv = np.asarray(force, float).reshape(3) * duration / BLOCK_MASS
        v = np.asarray(self.blocks[name].get_linear_velocity(), float)
        self.blocks[name].set_linear_velocity(v + dv)

    # ------------------------------------------------------------------ act / sense
    def step(self, action) -> None:
        """Hold one absolute 6-D joint target (rad) for one control period."""
        a = np.asarray(action, float).reshape(6)
        if not np.all(np.isfinite(a)):
            raise ValueError("non-finite action")
        a = np.clip(a, self.lower, self.upper)
        self.robot.set_dof_position_targets([a], dof_indices=self.idx)
        self.last_cmd = a
        for i in range(self.substeps):
            self.world.step(render=(i == self.substeps - 1))
        self.ticks += 1
        self._fresh_frame = True

    def frames(self) -> dict:
        if not self._fresh_frame:
            self.world.render()
        out = {}
        for key, ann in self.annotators.items():
            data = None
            for _ in range(20):
                data = np.asarray(ann.get_data())
                if data.ndim == 3 and data.shape[0] == self.h and data.shape[1] == self.w and data.size:
                    break
                self.world.render()
            out[key] = data[..., :3].astype(np.uint8).copy() if data is not None and data.ndim == 3 else \
                np.zeros((self.h, self.w, 3), np.uint8)
        self._fresh_frame = False
        return out

    def observation(self, images: bool = True) -> dict:
        obs = {"observation.state": self.q().astype(np.float32)}
        if images:
            f = self.frames()
            obs["observation.images.overhead"] = f["overhead"]
            obs["observation.images.wrist"] = f["wrist"]
        return obs

    def meta(self) -> dict:
        return {"robot_type": "so101_follower", "joints": list(K.JOINTS), "units": "rad (URDF zero)",
                "action": "absolute joint position targets, 6-D, rad", "hz": self.hz,
                "image_keys": ["observation.images.overhead", "observation.images.wrist"],
                "image_shape": [self.h, self.w, 3], "state_key": "observation.state",
                "lower": self.lower.tolist(), "upper": self.upper.tolist(), "layout_id": self.layout.layout_id,
                "split": self.layout.split, "task": self.layout.task, "dof_names": self.dof_names,
                "gripper_open_rad": OPEN, "gripper_closed_rad": CLOSED}

    def close(self) -> None:
        for key, ann in self.annotators.items():
            try:
                ann.detach()
            except Exception:  # noqa: BLE001 - best effort teardown
                pass
        for p in self.products:
            try:
                p.destroy()
            except Exception:  # noqa: BLE001
                pass
