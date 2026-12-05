"""Execute a generated ASPIRE program in the frozen SO-101 development scene."""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
from cap_harness import registry, runtime
from physical_ai.control import end_effector_pose
from physical_ai.perception import back_project
from so101_recovery.volo.backend import JOINTS
from so101_recovery.volo.learned_client import LEGACY_PROFILE, unit_profile_metadata
from so101_recovery.volo.pick_gate import GATE, GATE_SHA, LAYOUTS, PickScene, PickScore, digest
from so101_recovery.volo.teacher_off_eval import HEIGHT, HZ, WIDTH, read_result, sha

ASPIRE = "fa00f0ef2bc1d91d594b9aa502c22133c9f538f7"
BASE = "sha256:04a1e21e24989cd7a80ba978dc6203462c37c0b8074dd815ec5d8a3e8f7bd3e2"
PROGRAM = Path(__file__).with_name("pick_red.cap.py")


def write_json(path, value):
    # ASPIRE returns immutable mapping proxies for nested tool argument summaries.
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=dict) + "\n", encoding="utf8")


def module_hash(module):
    return hashlib.sha256(Path(module.__file__).read_text(encoding="utf8").encode()).hexdigest()


def qualifying_miss(directory, layout_id):
    if LAYOUTS[layout_id]["split"] != "development":
        raise ValueError("Only previously missed development layouts are eligible")
    settings = json.loads((directory / "run.json").read_text())
    if settings["policy"].get("artifact_identity") != BASE or settings["gate"] != GATE:
        raise ValueError("Requires the pinned learned base checkpoint and frozen pick gate")
    for field in ("unit_profile", "unit_profile_sha256"):
        if settings["policy"].get(field) != unit_profile_metadata(LEGACY_PROFILE)[field]:
            raise ValueError(f"Corrective examples require the verified {LEGACY_PROFILE} conversion")
    contract = settings["contract"]
    if contract["teacher"] != "disabled" or contract["control_hz"] != HZ or contract["camera"]["rgb_hw"] != [HEIGHT, WIDTH]:
        raise ValueError("Baseline has a different observation or control contract")
    row = read_result(directory, layout_id, digest(settings))
    if row["success"] or row["model_queries"] < 1 or row["teacher_actions"] != 0:
        raise ValueError("Requires a real teacher-off miss")
    return row, settings


class TeachingSession:
    def __init__(self, sim, stage):
        self.sim = sim
        self.stage = stage
        self.score = PickScore(float(sim.object_pos("red_block")[2]))
        self.rows = {name: [] for name in (
            "observation.state", "requested_action", "action", "observation_time_s", "action_end_time_s")}
        self.frame_hashes = []
        self.localizations = []
        self.physics = []
        for camera in ("overhead", "wrist"):
            (stage / camera).mkdir()

    def localize_object(self, name):
        """Find the red top face from the rendered overhead RGB-D sensor and its calibration."""
        if name != "red block":
            raise ValueError("This station's detector recognizes the red block")
        view = self.sim.env.camera_observation(WIDTH, HEIGHT, camera="overhead")
        r, g, b = view["rgb"].astype(np.int16).transpose(2, 0, 1)
        mask = ((r > 75) & (r > 1.8 * g) & (r > 1.8 * b)).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n < 2:
            raise ValueError("No visible red block in overhead camera")
        component = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        v, u = np.nonzero(labels == component)
        if len(v) < 50:
            raise ValueError("Too few red pixels to localize the block")
        xyz = back_project(np.stack([u, v], axis=1), view["depth"][v, u], view["intrinsics"], view["world_from_camera"])
        height = np.quantile(xyz[:, 2], 0.9)
        top = xyz[xyz[:, 2] >= height - 0.001]
        center = np.median(top, axis=0)
        extent = np.ptp(top[:, :2], axis=0)
        if np.min(extent) < 0.012:
            raise ValueError("Red top face remains occluded")
        result = {"top_center_m": center.tolist(), "visible_extent_xy_m": extent.tolist(), "pixels": len(v)}
        self.localizations.append({"time_s": float(self.sim.env.data.time), **result})
        return result

    def move_to_pose(self, position, gripper_rad, seconds):
        """Move the top-down jaw midpoint in metres with a bounded differential IK servo."""
        position = np.array(position, dtype=float)
        if (position.shape != (3,) or not np.isfinite(position).all()
                or not np.all((position >= [0.1, -0.20, 0.005]) & (position <= [0.33, 0.20, 0.20]))
                or not -0.17453 <= gripper_rad <= 1.74533 or not 0 < seconds <= 2.5):
            raise ValueError("Cartesian command exceeds the SO-101 simulation workspace or rate limit")
        sim = self.sim
        ticks = round(seconds * HZ)
        start = sim.tool_pos()
        for i in range(ticks):
            if self.score.reason or sim.ticks >= round(GATE["horizon_s"] * HZ):
                break
            alpha = min(1., (i + 1) / max(1, int(0.72 * ticks)))
            goal = start + alpha * (position - start)
            action = end_effector_pose(sim.env, goal, gripper=gripper_rad, tool_z=[0, 0, 1], max_delta=0.06)
            self.record_step(action)
        return {"tool_xyz_m": sim.tool_pos().tolist(), "time_s": float(sim.env.data.time)}

    def record_step(self, action):
        sim = self.sim
        obs = sim.observation()
        tick = sim.ticks
        digests = {}
        for camera in ("overhead", "wrist"):
            image = obs[f"observation.images.{camera}"]
            if image.dtype != np.uint8 or image.shape != (HEIGHT, WIDTH, 3):
                raise ValueError("Unexpected camera format")
            relative = f"{camera}/frame_{tick:06d}.png"
            ok, encoded = cv2.imencode(".png", image[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise IOError(f"Failed to encode {relative}")
            (self.stage / relative).write_bytes(encoded.tobytes())
            digests[relative] = hashlib.sha256(image.tobytes()).hexdigest()
        self.frame_hashes.append(digests)
        self.rows["observation.state"].append(obs["observation.state"])
        self.rows["requested_action"].append(np.array(action, dtype=np.float64, copy=True))
        self.rows["observation_time_s"].append(float(sim.env.data.time))
        self.physics.extend(sim.step(action, self.score))
        self.rows["action"].append(sim.env.data.ctrl.copy())
        self.rows["action_end_time_s"].append(float(sim.env.data.time))

    def finish(self):
        np.savez_compressed(self.stage / "transitions.npz", **{k: np.asarray(v) for k, v in self.rows.items()})
        np.save(self.stage / "physics.npy", np.array(self.physics, dtype=np.float64))
        write_json(self.stage / "rgb_sha256.json", self.frame_hashes)
        with np.load(self.stage / "transitions.npz", allow_pickle=False) as saved:
            for key, array in self.rows.items():
                np.testing.assert_array_equal(saved[key], array)
            if len(self.frame_hashes):
                np.testing.assert_array_equal(saved["action_end_time_s"][:-1], saved["observation_time_s"][1:])
                if np.any(saved["action_end_time_s"] <= saved["observation_time_s"]):
                    raise ValueError("Each action must follow its observation")
        for pair in self.frame_hashes:
            for relative, expected in pair.items():
                rgb = cv2.imread(str(self.stage / relative), cv2.IMREAD_COLOR)[:, :, ::-1]
                if hashlib.sha256(rgb.tobytes()).hexdigest() != expected:
                    raise ValueError(f"Reopened RGB pixels differ for {relative}")


def execute(baseline_dir, layout_id, output, program=PROGRAM):
    row, settings = qualifying_miss(baseline_dir, layout_id)
    hashes = {"runtime": module_hash(runtime), "registry": module_hash(registry)}
    if hashes != {"runtime": "afc71d2d9c693666b9171dfc5c6e82d5e921050c0a4f0f94f8542816a760f1fa",
                  "registry": "2523f7466d298b3227cf2a6bdd62c3381f599793cc9e4e398c5ca9bd60321850"}:
        raise ValueError("Install the pinned ASPIRE runtime from teacher/requirements.txt")
    output.mkdir(exist_ok=True, parents=True)
    accepted = output / "accepted" / f"layout-{layout_id}"
    if accepted.exists():
        raise FileExistsError(accepted)
    sim = PickScene(layout_id, hz=HZ, width=WIDTH, height=HEIGHT)
    try:
        initial = hashlib.sha256(sim.integration_state().astype("<f8").tobytes()).hexdigest()
        if initial != row["initial_state_sha256"]:
            raise ValueError("Teacher initial simulator state differs from the base-policy attempt")
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            stage = Path(tmp) / f"layout-{layout_id}"
            stage.mkdir()
            shutil.copyfile(program, stage / "program.py")
            session = TeachingSession(sim, stage)
            tools = registry.ToolRegistry(public_extension_allowlist=[])
            for method in (session.localize_object, session.move_to_pose):
                tools.register(method, layer="embodiment", capability="so101_sim", public=True)
            result = runtime.ProgramExecutor(tools).execute_program(program.read_text(encoding="utf8"))
            approved = result.ok and session.score.reason == "lifted_and_held"
            trace = [{"index": c.index, "tool": c.tool, "ok": c.ok, "duration_s": c.duration_s,
                      "inputs_summary": dict(c.inputs_summary), "error": c.error_message} for c in result.calls]
            write_json(stage / "aspire_trace.json", {"calls": trace, "localizations": session.localizations,
                       "error": str(result.error) if result.error else None})
            session.finish()
            files = ["program.py", "aspire_trace.json", "transitions.npz", "physics.npy", "rgb_sha256.json"]
            manifest = {
                "schema": "so101.aspire_pick.v1", "layout_id": layout_id, "split": row["split"], "approved": approved,
                "approval": "independent MuJoCo first-attempt physics verdict", "start": "baseline_initial_state",
                "initial_state_sha256": initial, "gate_sha256": GATE_SHA, "instruction": GATE["instruction"],
                "hz": HZ, "ticks": len(session.frame_hashes), "joint_order": list(JOINTS), "units": "absolute radians",
                "cameras": {"overhead": "camera_0", "wrist": "camera_1"}, "camera_shape_rgb": [HEIGHT, WIDTH, 3],
                "rgb_hash_layout": "SHA-256 of decoded RGB uint8 HWC bytes per transition",
                "physics_columns": settings["contract"]["physics_sample_order"],
                "teacher": {"framework": "NVlabs/ASPIRE", "revision": ASPIRE, "backend": "Codex",
                            "runtime": "cap_harness.runtime.ProgramExecutor", "runtime_source_sha256": hashes,
                            "skill": ".claude/skills/iterative-debugging/skills/grasp.md",
                            "embodiment": "SO-101 MuJoCo RGB-D color localizer and differential IK",
                            "adapter_sha256": sha(Path(__file__)), "agent_program_sha256": sha(program)},
                "baseline": {"policy": settings["policy"], **row},
                "verdict": {"reason": session.score.reason or "program_ended_without_hold", "lift_m": session.score.max_lift_m,
                            "hold_s": session.score.longest_hold_s},
                "sha256": {f: sha(stage / f) for f in files},
            }
            write_json(stage / "manifest.json", manifest)
            destination = accepted if approved else output / "rejected" / f"layout-{layout_id}-{sha(program)[:12]}"
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                raise FileExistsError(destination)
            stage.rename(destination)
            print(destination, manifest["verdict"], flush=True)
            return approved
    finally:
        sim.env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layout", type=int, required=True, choices=range(7))
    parser.add_argument("--program", type=lambda p: Path(p).resolve(),
                        choices=[PROGRAM, Path(__file__).with_name("corner_grasp.cap.py")],
                        default=PROGRAM, help="Path to one of the reviewed ASPIRE programs")
    args = parser.parse_args()
    raise SystemExit(0 if execute(args.baseline, args.layout, args.output, args.program) else 1)
