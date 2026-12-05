"""Record a reproducible SO-101 missed grasp and package its evidence for Alloy."""
import argparse
import base64
import json
from pathlib import Path
from time import time_ns

import cv2
import numpy as np
from mcap.writer import Writer

from physical_ai.evaluation import run_episode
from physical_ai.policies import ScriptedPolicy
from physical_ai.so101 import SO101_JOINTS


# End of closing and end of lifting in ScriptedPolicy._act_so101_pick.
CLOSED_STEP, LIFT_END_STEP = 90, 122
OFFSET_M = 0.030


class OffsetPick(ScriptedPolicy):
    def reset(self, observation, info):
        super().reset(observation, info)
        self.pick[1] += OFFSET_M


def encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def channel(writer, topic, name, properties):
    schema = {"title": name, "type": "object", "properties": properties,
              "required": list(properties)}
    schema_id = writer.register_schema(name, "jsonschema", encode(schema))
    return writer.register_channel(topic, "json", schema_id)


def lift_verdict(tool_z, block_z):
    tool_rise = float(tool_z[-1] - tool_z[CLOSED_STEP])
    block_rise = float(block_z[CLOSED_STEP:].max() - block_z[CLOSED_STEP])
    outcome = "missed_grasp" if tool_rise > .020 and block_rise < .005 else "inconclusive"
    return outcome, tool_rise, block_rise


def record(folder, seed):
    folder.mkdir(parents=True, exist_ok=False)
    origin_ns = time_ns()
    raw = folder / "recording"
    run = run_episode("so101-pick", seed, LIFT_END_STEP, output=raw, video=True,
                      policy_factory=OffsetPick)
    if run["steps"] != LIFT_END_STEP:
        raise RuntimeError("The scripted pick ended before the lift checkpoint.")
    package = folder / "alloy"
    package.mkdir()
    episode = folder.name
    text = {"type": "string"}
    number = {"type": "number"}
    integer = {"type": "integer"}
    vector = {"type": "array", "items": number}
    with np.load(raw / "trajectory.npz", allow_pickle=False) as data, (package / f"{episode}.mcap").open("xb") as stream:
        # A state is logged at reset and after each action. An action shares the
        # timestamp of the state on which the controller chose that action.
        joints = np.vstack((data["observation_qpos"][0], data["next_qpos"]))
        velocities = np.vstack((data["observation_qvel"][0], data["next_qvel"]))
        tool = np.vstack((data["observation_ee_pose"][0], data["next_ee_pose"]))
        actions, frames = data["actions"], data["rgb"]
        frame_index = {int(step): i for i, step in enumerate(data["frame_steps"])}
        outcome, tool_rise, block_rise = lift_verdict(tool[:, 2], joints[:, 8])
        writer = Writer(stream)
        writer.start()
        state = channel(writer, "/so101/state", "so101.State", {
            "step": integer, "sim_s": number, "joints_rad": vector, "velocity_rad_s": vector,
            "tool_xyz_m": vector, "block_xyz_m": vector, "tool_z_m": number, "block_z_m": number})
        action = channel(writer, "/so101/action", "so101.Action", {
            "step": integer, "target_rad": vector})
        camera = channel(writer, "/so101/camera/overview", "foxglove.CompressedImage", {
            "timestamp": {"type": "object", "properties": {"sec": integer, "nsec": integer}},
            "frame_id": text, "format": text, "data": {"type": "string", "contentEncoding": "base64"}})
        event = channel(writer, "/so101/outcome", "so101.Outcome", {
            "step": integer, "sim_s": number, "subtask": text, "outcome": text,
            "tool_rise_m": number, "max_block_rise_m": number})
        for step, qpos in enumerate(joints):
            sim_s = step / run["control_hz"]
            stamp = origin_ns + round(sim_s * 1e9)
            sample = {"step": step, "sim_s": sim_s, "joints_rad": qpos[:6].tolist(),
                      "velocity_rad_s": velocities[step, :6].tolist(),
                      "tool_xyz_m": tool[step, :3].tolist(), "block_xyz_m": qpos[6:9].tolist(),
                      "tool_z_m": tool[step, 2], "block_z_m": qpos[8]}
            writer.add_message(state, stamp, encode(sample), stamp, sequence=step)
            if step < len(actions):
                command = {"step": step, "target_rad": actions[step].tolist()}
                writer.add_message(action, stamp, encode(command), stamp, sequence=step)
            if step in frame_index:
                bgr = cv2.cvtColor(frames[frame_index[step]], cv2.COLOR_RGB2BGR)
                ok, jpeg = cv2.imencode(".jpg", bgr)
                if not ok:
                    raise RuntimeError(f"Could not encode overview frame at step {step}")
                sec, nsec = divmod(stamp, 1_000_000_000)
                image = {"timestamp": {"sec": sec, "nsec": nsec}, "frame_id": "overview",
                         "format": "jpeg", "data": base64.b64encode(jpeg).decode("ascii")}
                writer.add_message(camera, stamp, encode(image), stamp, sequence=frame_index[step])
        result = {"step": step, "sim_s": sim_s, "subtask": "grasp_and_lift", "outcome": outcome,
                  "tool_rise_m": tool_rise, "max_block_rise_m": block_rise}
        writer.add_message(event, stamp, encode(result), stamp)
        writer.finish()
    metadata = {"episode_id": episode, "source": "mujoco_simulation", "scene": run["scene"],
                "policy": "scripted_offset_pick", "seed": seed, "mujoco_version": run["mujoco_version"],
                "injected_y_offset_m": OFFSET_M, "control_hz": run["control_hz"],
                "joint_order": list(SO101_JOINTS), "outcome": outcome,
                "training_approved": False}
    (package / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="New episode directory")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(record(args.folder, args.seed), indent=2))
