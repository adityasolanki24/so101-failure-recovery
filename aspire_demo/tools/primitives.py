"""Five public capabilities. Object localization uses rendered RGB-D, never object state."""

import time
from pathlib import Path

# env initializes the chosen rendering backend before importing MuJoCo.
from env.world import write_json

# isort: split
import mujoco as mj
import numpy as np

CONTRACT = """Only these five tool functions exist:
observe(cameras=["top", "wrist"]) -> camera names and image metadata; harness records RGB images.
localize_object(prompt) -> {xyz: [x,y,z], surface_z, yaw_deg, source, pixels, K, T_base_camera}. Supports "red cube" and "green box". Coordinates are metres in robot base frame. xyz is object centre (cube top surface minus known half size 0.015 m); box xyz is floor centre. Uses only RGB mask and rendered depth. Raises if not visible.
move_to_pose(xyz, yaw_deg=0) -> requested/reached positions, IK residual, tracking error. xyz is gripperframe centre in metres. Grasp from above: site X points downward; closing axis has yaw_deg measured from base +X towards +Y. Five arm joints do not support arbitrary 6D poses. Motion is interpolated; raise on unreachable goals, tracking >12mm or table penetration. Use clearance z=0.08 (higher vertical poses may be unreachable) when travelling laterally, and cube centre z+0.006 for grasp; gripper fingertips extend ~5mm below site. Clear box walls before opening.
set_gripper(opening) -> state; opening=1.0 open, 0.0 closed. No artificial attachment: friction and contact only. Close, then lift; release above box floor and retreat before verifying.
get_robot_state() -> joint positions/velocities/commands in radians, ee_xyz_base_m, opening, sim_time. No object ground truth.
Write a top-level Python program using assignments, list/tuple/dict literals, indexing, arithmetic (+,-,*,/), comparisons, if, for over range(<=100), and calls above or range/min/max/abs/len/round. No imports, attributes, functions, while, exceptions, filesystem, network, print or hardware. No entry function. Re-localize cube and box each run. Never reset. Stop after release and retreat. Return ONLY JSON with string fields "diagnosis" and "code". Ground truth is unavailable to your program."""


class RobotTools:
    def __init__(self, world, log_dir=None, max_calls=60):
        self.world = world
        self.log_dir = Path(log_dir) if log_dir else None
        self.max_calls = max_calls
        self.calls = 0
        self.trace = []
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            write_json(self.log_dir / "trace.json", [])

    def call(self, name, args, kwargs):
        telemetry = getattr(self.world, "telemetry", None)
        call_id = telemetry.new_call_id() if telemetry is not None else None
        if telemetry is not None:
            telemetry.tool("tool_call", name, call_id, {"args": args, "kwargs": kwargs})
        if name not in [
            "observe",
            "localize_object",
            "move_to_pose",
            "set_gripper",
            "get_robot_state",
        ]:
            if telemetry is not None:
                telemetry.tool(
                    "tool_error", name, call_id, {"error": "unavailable_tool"}
                )
            raise ValueError("unavailable_tool")
        self.calls += 1
        if self.calls > self.max_calls:
            if telemetry is not None:
                telemetry.tool(
                    "tool_error", name, call_id, {"error": "tool_call_budget_exceeded"}
                )
            raise RuntimeError("tool_call_budget_exceeded")
        before = self.world.robot_state()
        item = {
            "index": self.calls,
            "tool": name,
            "args": args,
            "kwargs": kwargs,
            "before": before,
            "requested_pose": args[0]
            if name == "move_to_pose" and args
            else kwargs.get("xyz"),
        }
        if self.log_dir:
            item["images_before"] = self.world.images(
                self.log_dir / f"call_{self.calls:03d}", "before_"
            )
        started = time.monotonic()
        try:
            result = getattr(self, name)(*args, **kwargs)
            item["response"] = result
            return result
        except Exception as e:
            item["error"] = {"type": type(e).__name__, "message": str(e)}
            raise
        finally:
            item["duration_s"] = time.monotonic() - started
            item["after"] = self.world.robot_state()
            item["reached_pose"] = item["after"]["ee_xyz_base_m"]
            item["events"] = self.world.events.copy()
            if self.log_dir:
                item["images_after"] = self.world.images(
                    self.log_dir / f"call_{self.calls:03d}", "after_"
                )
            self.trace.append(item)
            if telemetry is not None:
                telemetry.tool("tool_result", name, call_id, item)
            if self.log_dir:
                write_json(self.log_dir / "trace.json", self.trace)

    def get_robot_state(self):
        return self.world.robot_state()

    def observe(self, cameras=None):
        cameras = cameras or ["top", "wrist"]
        if len(cameras) > 2 or any(c not in ["top", "wrist"] for c in cameras):
            raise ValueError("cameras must be top and/or wrist")
        return {
            "cameras": cameras,
            "image_size": [self.world.width, self.world.height],
            "sim_time": float(self.world.data.time),
        }

    def localize_object(self, prompt):
        prompt = prompt.lower()
        is_cube = "red" in prompt and "cube" in prompt
        is_box = "box" in prompt
        if not (is_cube or is_box):
            raise ValueError("supported prompts: red cube, green box")
        w = self.world
        # Both image and depth are observed at the current physical state.
        camera = "top"
        rgb = w.render(camera).astype(float)
        r, g, b = rgb.transpose(2, 0, 1)
        mask = (
            ((r > 40) & (r > g * 1.7) & (r > b * 1.7))
            if is_cube
            else ((g > 45) & (g > r * 1.3) & (g > b * 1.15))
        )
        if is_cube and mask.sum() < 12:
            camera = "wrist"
            rgb = w.render(camera).astype(float)
            r, g, b = rgb.transpose(2, 0, 1)
            mask = (r > 40) & (r > g * 1.7) & (r > b * 1.7)
        depth = w.render(camera, depth=True)
        # Reject antialiased colour edges: their depth can belong to an occluding robot surface.
        interior = mask.copy()
        for dy, dx in [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-2, 0),
            (2, 0),
            (0, -2),
            (0, 2),
        ]:
            interior &= np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
        mask = interior
        # Connected components distinguish the green cube from the much larger green box.
        components = []
        unseen = set(map(tuple, np.argwhere(mask)))
        while unseen:
            point = unseen.pop()
            stack, comp = [point], [point]
            while stack:
                y, x = stack.pop()
                for q in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if q in unseen:
                        unseen.remove(q)
                        stack.append(q)
                        comp.append(q)
            if len(comp) >= 12:
                components.append(np.asarray(comp))
        if not components:
            raise RuntimeError("object_not_visible")
        pixels = max(components, key=len)
        ys, xs = pixels.T
        cam = w.model.camera("wrist_cam" if camera == "wrist" else "top").id
        focal = w.height / (2 * np.tan(np.deg2rad(w.model.cam_fovy[cam]) / 2))
        K = np.array(
            [[focal, 0, (w.width - 1) / 2], [0, focal, (w.height - 1) / 2], [0, 0, 1]]
        )
        z = depth[ys, xs]
        # MuJoCo/OpenGL: camera +X right, +Y up, -Z forward. Convert RGB pixels to optical axes.
        optical = np.column_stack(
            ((xs - K[0, 2]) * z / focal, (ys - K[1, 2]) * z / focal, z)
        )
        Rwc = w.data.cam_xmat[cam].reshape(3, 3) @ np.diag([1, -1, -1])
        points_world = optical @ Rwc.T + w.data.cam_xpos[cam]
        pbase, rbase = w.base_transform()
        points = (points_world - pbase) @ rbase
        if is_cube:
            top = points[points[:, 2] >= np.quantile(points[:, 2], 0.95) - 0.001]
            xyz = (top.min(axis=0) + top.max(axis=0)) / 2
            surface_z = float(xyz[2])
            xyz[2] -= 0.015  # declared 3cm cube prior, not simulator truth
            xy = top[:, :2] - np.mean(top[:, :2], axis=0)
            cov = xy.T @ xy
            _, vectors = np.linalg.eigh(cov)
            # A square's PCA axis is ambiguous; yaw 0 handles small seeded rotations.
            yaw = 0.0
        else:
            xyz = (points.min(axis=0) + points.max(axis=0)) / 2
            surface_z = float(np.quantile(points[:, 2], 0.15))
            xyz[2] = surface_z
            yaw = 0.0
        T = np.eye(4)
        T[:3, :3] = rbase.T @ Rwc
        T[:3, 3] = (w.data.cam_xpos[cam] - pbase) @ rbase
        return {
            "xyz": xyz.tolist(),
            "surface_z": surface_z,
            "yaw_deg": yaw,
            "source": camera + "_RGB_color_mask_and_metric_depth",
            "pixels": len(pixels),
            "K": K.tolist(),
            "T_base_camera": T.tolist(),
            "prior": "cube side 0.03 m; small yaw distribution",
        }

    def solve_ik(self, xyz, yaw_deg=0):
        w = self.world
        xyz = np.asarray(xyz, dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all() or not np.isfinite(yaw_deg):
            raise ValueError("pose must be finite xyz and yaw")
        if xyz[2] < 0.012:
            raise ValueError("target_too_close_to_table")
        bp, br = w.base_transform()
        target = bp + br @ xyz
        angle = np.deg2rad(yaw_deg)
        # Site X = approach downward, site Z = finger closing direction.
        xaxis = br @ np.array([0.0, 0.0, -1.0])
        zaxis = br @ np.array([np.cos(angle), np.sin(angle), 0.0])
        scratch = mj.MjData(w.model)
        scratch.qpos[:] = w.data.qpos
        jp, jr = np.zeros((3, w.model.nv)), np.zeros((3, w.model.nv))
        best = None
        seeds = [
            w.data.qpos[w.qadr[:5]].copy(),
            np.deg2rad([0, -20, 40, 60, 0]),
            np.deg2rad([0, -60, 60, 35, 0]),
        ]
        for seed in seeds:
            scratch.qpos[w.qadr[:5]] = seed
            for _ in range(200):
                mj.mj_forward(w.model, scratch)
                R = scratch.site_xmat[w.site].reshape(3, 3)
                ep = target - scratch.site_xpos[w.site]
                er = 0.5 * (np.cross(R[:, 0], xaxis) + np.cross(R[:, 2], zaxis))
                err = np.r_[ep, 0.07 * er]
                orientation_error = max(
                    np.linalg.norm(R[:, 0] - xaxis), np.linalg.norm(R[:, 2] - zaxis)
                )
                score = np.linalg.norm(ep) + 0.07 * orientation_error
                if best is None or score < best[0]:
                    best = (
                        score,
                        scratch.qpos[w.qadr[:5]].copy(),
                        float(np.linalg.norm(ep)),
                        float(orientation_error),
                    )
                if np.linalg.norm(ep) < 0.0005 and orientation_error < 0.015:
                    break
                mj.mj_jacSite(w.model, scratch, jp, jr, w.site)
                J = np.vstack((jp[:, w.dadr[:5]], 0.07 * jr[:, w.dadr[:5]]))
                dq = J.T @ np.linalg.solve(J @ J.T + 0.002**2 * np.eye(6), err)
                scratch.qpos[w.qadr[:5]] = np.clip(
                    scratch.qpos[w.qadr[:5]] + np.clip(dq, -0.12, 0.12),
                    w.limits[:5, 0] + 0.001,
                    w.limits[:5, 1] - 0.001,
                )
            if best[2] < 0.001 and best[3] < 0.03:
                break
        if best[2] > 0.004 or best[3] > 0.1:
            event = {
                "kind": "unreachable_target",
                "requested": xyz.tolist(),
                "position_residual_m": best[2],
                "orientation_residual": best[3],
            }
            w.events.append(event)
            raise RuntimeError(f"unreachable_target: {event}")
        return best[1], {
            "ik_position_error_m": best[2],
            "ik_orientation_error": best[3],
        }

    def move_to_pose(self, xyz, yaw_deg=0):
        w = self.world
        q, info = self.solve_ik(xyz, yaw_deg)
        start = w.data.ctrl[w.aids[:5]].copy()
        n = max(100, int(np.max(np.abs(q - start)) / 0.0025))
        for t in np.linspace(0, 1, int(np.ceil(n / w.control_steps))):
            u = 3 * t * t - 2 * t * t * t
            w.data.ctrl[w.aids[:5]] = start + (q - start) * u
            w.advance(w.control_steps)
        w.advance(100)
        reached = w.world_to_base(w.ee())
        error = float(np.linalg.norm(reached - np.asarray(xyz)))
        if error > 0.012:
            w.events.append({"kind": "poor_tracking", "error_m": error})
            raise RuntimeError(f"poor_tracking: {error:.6f} m")
        return {
            "requested_xyz": list(xyz),
            "reached_xyz": reached.tolist(),
            "tracking_error_m": error,
            **info,
        }

    def set_gripper(self, opening):
        if (
            not isinstance(opening, (int, float))
            or not np.isfinite(opening)
            or not 0 <= opening <= 1
        ):
            raise ValueError("opening must be in [0,1]")
        w = self.world
        start = float(w.data.ctrl[w.aids[5]])
        target = w.limits[5, 0] + float(opening) * np.ptp(w.limits[5])
        for t in np.linspace(0, 1, 200 // w.control_steps):
            w.data.ctrl[w.aids[5]] = start + (target - start) * t
            w.advance(w.control_steps)
        w.advance(80)
        return w.robot_state()
