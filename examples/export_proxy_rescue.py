"""Export the verified teacher-controlled interval from a supervised MuJoCo episode."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from so101_recovery.volo.backend import JOINTS
from so101_recovery.volo.episode_log import read_mcap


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
        (staging / "training_metadata.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(destination)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.episode, args.destination), indent=2))
