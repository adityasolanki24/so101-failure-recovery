"""Export the verified teacher-controlled interval from a supervised MuJoCo episode."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
from mcap.writer import Writer

from so101_recovery.volo.backend import JOINTS
from so101_recovery.volo.episode_log import read_mcap


def write_review(manifest, arrays, output):
    """Index the verified interval in Alloy while preserving the source episode byte for byte."""
    base = {"episode_id": manifest["episode_id"], "source_mcap_sha256": manifest["source_mcap_sha256"]}
    reference = {name: {"type": "string"} for name in base}
    numbers = {"type": "array", "items": {"type": "number"}}
    topics = {
        "outcome": {**reference, "first_failure": {"type": "string"}, "quality_check": {"type": "string"},
                    "subgoal": {"type": "string"}, "teacher_ticks": {"type": "integer"},
                    "start_s": {"type": "number"}, "end_s": {"type": "number"},
                    "block_lift_m": {"type": "number"}, "goal_ok": {"type": "boolean"}},
        "teacher_action": {**reference, "tick": {"type": "integer"}, "joints_rad": numbers,
                           "applied_action_rad": numbers, "observation_ns": {"type": "integer"},
                           "action_end_ns": {"type": "integer"}},
    }
    ns = arrays["action_end_time_ns"]
    with output.open("xb") as f:
        writer = Writer(f)
        writer.start(library="so101-recovery")
        channels = {}
        for topic, properties in topics.items():
            schema = {"type": "object", "properties": properties}
            sid = writer.register_schema(f"so101.review.{topic}", "jsonschema", json.dumps(schema).encode())
            channels[topic] = writer.register_channel(f"/so101/review/{topic}", "json", sid)
        for i, (obs, end) in enumerate(zip(arrays["observation_time_ns"], ns, strict=True)):
            row = {**base, "tick": i, "observation_ns": int(obs), "action_end_ns": int(end),
                   "joints_rad": arrays["observation.state"][i].tolist(), "applied_action_rad": arrays["action"][i].tolist()}
            writer.add_message(channels["teacher_action"], int(end), json.dumps(row).encode(), int(end), sequence=i)
        outcome = {**base, "first_failure": manifest["first_failure"], "quality_check": manifest["review"],
                   "goal_ok": manifest["goal_ok"], "subgoal": manifest["instruction"], "teacher_ticks": manifest["ticks"],
                   "start_s": manifest["observed_start_s"], "end_s": manifest["control_end_s"],
                   "block_lift_m": manifest["block_lift_m"]}
        writer.add_message(channels["outcome"], int(ns[-1]), json.dumps(outcome).encode(), int(ns[-1]))
        writer.finish()


def export(episode, destination):
    meta = json.loads((episode / "metadata.json").read_text())
    if not (meta.get("sim") and meta.get("execution") == "supervised" and meta.get("goal_ok")
            and meta.get("first_failure") == "missed_grasp" and meta.get("rescued_steps") == 1):
        raise ValueError("Expected a supervised simulation with a verified rescued grasp and final placement")
    states, events = [], []
    images = {"overhead": {}, "wrist": {}}
    recording = episode / "episode.mcap"
    for topic, stamp, data in read_mcap(recording, ["/so101/joint_states", "/volo/step", "/camera/overhead", "/camera/wrist"]):
        if topic == "/so101/joint_states":
            states.append((stamp, data))
        elif topic == "/volo/step":
            events.append(data)
        else:
            images[topic.rsplit("/", 1)[1]][stamp] = data["data"]
    if not any(e.get("status") == "handoff" and e.get("route") == "teacher" for e in events):
        raise ValueError("Missing proxy handoff")
    indices = [i for i, (_, s) in enumerate(states) if s["policy"] == "agent"]
    if not indices or indices[0] == 0 or indices != list(range(indices[0], indices[-1] + 1)):
        raise ValueError("Expected one contiguous teacher segment with an observed start state")
    step = states[indices[0]][1]["step"]
    recovered = [e for e in events if e.get("status") == "rescue_ok" and e.get("index") == step]
    if len(recovered) != 1 or any(states[i][1]["step"] != step for i in indices):
        raise ValueError("Teacher interval has no unique successful step")
    first_state, last_state = states[indices[0]-1][1], states[indices[-1]][1]
    lift = last_state["red_xyz_m"][2] - first_state["red_xyz_m"][2]
    if lift < .03:
        raise ValueError("Block did not remain lifted at the end of teacher control")
    # A telemetry tick stores the post-action state and the command just applied. Pair that
    # command with the two images and joint positions from the immediately preceding tick.
    arrays = {"observation.state": np.array([states[i-1][1]["q"] for i in indices], dtype=np.float32),
              "action": np.array([states[i][1]["cmd"] for i in indices], dtype=np.float32),
              "observation_time_ns": np.array([states[i-1][0] for i in indices], dtype=np.int64),
              "action_end_time_ns": np.array([states[i][0] for i in indices], dtype=np.int64)}
    for name, snapshots in images.items():
        rgb = []
        for stamp in arrays["observation_time_ns"]:
            jpeg = cv2.imdecode(np.frombuffer(base64.b64decode(snapshots[int(stamp)]), np.uint8), cv2.IMREAD_COLOR)
            rgb.append(cv2.cvtColor(jpeg, cv2.COLOR_BGR2RGB))
        arrays[f"observation.images.{name}"] = np.stack(rgb)
    # The recorder converts simulation seconds to integer nanoseconds at each tick.
    intervals = arrays["action_end_time_ns"] - arrays["observation_time_ns"]
    if np.any(np.abs(intervals - 40_000_000) > 1):
        raise ValueError("Expected synchronized 25 Hz control data")
    manifest = {"schema": "so101.sim_verified_rescue.v1", "source": "mujoco_scripted_teacher",
                "first_failure": meta["first_failure"], "goal_ok": meta["goal_ok"],
                "run_id": meta["run_id"], "episode_id": meta["episode_id"], "instruction": recovered[0]["instruction"],
                "episode_ref": f"so101/episodes/{meta['run_id']}/{meta['episode_id']}", "step": step,
                "review": "passed simulated handoff, lift and final bowl placement", "ticks": len(indices),
                "observed_start_s": first_state["t"], "control_end_s": last_state["t"], "block_lift_m": lift,
                "hz": 25, "joint_order": list(JOINTS), "action_units": "absolute joint targets in radians",
                "source_mcap_sha256": hashlib.sha256(recording.read_bytes()).hexdigest()}
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staging = Path(tmp) / "segment"
        staging.mkdir()
        np.savez_compressed(staging / "teacher.npz", **arrays)
        write_review(manifest, arrays, staging / "review.mcap")
        (staging / "training_metadata.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(destination)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.episode, args.destination), indent=2))
