"""Export the approved live intervention and a measured hold as one independent native LeRobot episode."""
import argparse
import gc
import hashlib
import json
import shutil
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from export_pick_demos import sha_file
from so101_recovery.volo.learned_client import IMAGE_SHAPE, JOINTS, SEMANTICS, SERVER_CAMERAS, to_model_units, unit_profile_metadata

V3 = "sha256:539008dd5a7d2a9fe2a2277c62557e58d3288af1aaa6847b789777213b6fb2b2"
BASE = "sha256:04a1e21e24989cd7a80ba978dc6203462c37c0b8074dd815ec5d8a3e8f7bd3e2"
REPO = "local/so101-live-aspire-v3-development-recovery-v1"


def load_manifest(folder):
    data = json.loads((folder / "manifest.json").read_bytes())
    for name, expected in data["sha256"].items():
        if sha_file(folder / name) != expected:
            raise ValueError(f"Source checksum differs: {folder / name}")
    return data


def export(source, hold, output, aspire, repo_id=REPO, grid_boundary=None):
    live, tail = load_manifest(source), load_manifest(hold)
    original = json.loads((source / "v3_metadata.json").read_bytes())
    auth = json.loads((source / "authorship.json").read_bytes())
    response = json.loads((source / "response.json").read_bytes())
    events = [json.loads(line) for line in (source / "codex_events.jsonl").read_bytes().splitlines()]
    produced = [json.loads(e["item"]["text"]) for e in events if e["type"] == "item.completed" and e["item"]["type"] == "agent_message"]
    if (not live["verdict"]["success"] or live["source"]["policy"] != V3 or live["split"] != "development"
            or live["layout_id"] != 2 or original["success"] or original["mcap_sha256"] != sha_file(source / "v3_episode.mcap")
            or original["final_state_sha256"] != sha_file(source / "v3_final_state.npz")
            or produced != [response] or response["program"] != (source / "program.py").read_text(encoding="utf8")
            or events[-1]["type"] != "turn.completed" or auth["returncode"] != 0
            or tail["source_manifest_sha256"] != sha_file(source / "manifest.json") or tail["gate_sha256"] != live["gate_sha256"]
            or tail["ticks"] != 40 or not tail["bilateral_all_samples"] or tail["min_lift_m"] < .030):
        raise ValueError("Live intervention, model authorship or stable hold failed validation")
    with np.load(source / "transitions.npz", allow_pickle=False) as record, np.load(hold / "transitions.npz", allow_pickle=False) as extra:
        take = float(record["observation_time_s"][0])
        first_end = float(record["action_end_time_s"][0])
        if (not np.isclose(take, original["duration_s"]) or not 0 < first_end - take <= .0700000001
                or record["action_end_time_s"][-1] != extra["observation_time_s"][0]
                or not np.all(extra["action"] == record["action"][-1])):
            raise ValueError("Takeover interval or hold boundary differs from original records")
        def combine(name):
            return np.concatenate([record[name][1:], extra[name]])
        q = to_model_units(combine("observation.state"))
        a = to_model_units(combine("action"))
        t, e = combine("observation_time_s"), combine("action_end_time_s")
        omitted = {k: record[k][0].copy() for k in record.files}
    hold_start = live["teacher_ticks"] - 1
    boundary = None
    if grid_boundary is not None:
        boundary = json.loads((grid_boundary/"manifest.json").read_bytes())
        if (boundary["source_manifest_sha256"] != sha_file(source/"manifest.json")
                or boundary["hold_manifest_sha256"] != sha_file(hold/"manifest.json")
                or boundary["raw_hold_start_s"] != t[hold_start] or boundary["raw_hold_end_s"] != e[hold_start]
                or any(sha_file(grid_boundary/k) != h for k, h in boundary["file_sha256"].items())
                or not t[hold_start] < boundary["time_s"] < e[hold_start]
                or not np.array_equal(a[hold_start-1], a[hold_start])):
            raise ValueError("The measured control-grid observation does not match this held target")
        t[hold_start] = e[hold_start-1] = boundary["time_s"]
        q[hold_start] = to_model_units(np.load(grid_boundary/"joints.npy", allow_pickle=False))
    n = len(t)
    if (len(q) != n or len(a) != n or n != live["teacher_ticks"] - 1 + 40 or first_end != t[0]
            or not np.array_equal(t[1:], e[:-1]) or not np.all((e - t >= .030 - 1e-10) & (e - t <= .035 + 1e-10))):
        raise ValueError("Live learning anchors are inconsistent with nominal 30 Hz control")
    held_physics = np.load(hold / "physics.npy", allow_pickle=False)
    if (len(held_physics) != tail["physics_samples"] or not np.all(held_physics[:, 2:4] == 1)
            or not np.isclose(held_physics[:, 1].min() - original["initial_red_xyz_m"][2], tail["min_lift_m"])):
        raise ValueError("Post-success contact or height changed")
    pixels = json.loads((source / "rgb_sha256.json").read_bytes())[1:] + json.loads((hold / "rgb_sha256.json").read_bytes())
    if boundary is not None:
        pixels[hold_start] = {f"{cam}/frame_{hold_start+1:06d}.png": h for cam, h in boundary["rgb_sha256"].items()}
    if len(pixels) != n or output.exists():
        raise ValueError("Invalid image count or destination already exists")
    joints = {"dtype": "float32", "shape": (6,), "names": list(JOINTS)}
    clock = {"dtype": "float64", "shape": (1,), "names": ["seconds"]}
    features = {"observation.state": joints, "action": joints, "observation.sim_time_s": clock, "action_end_sim_time_s": clock}
    for cam in SERVER_CAMERAS:
        features[cam] = {"dtype": "image", "shape": IMAGE_SHAPE, "names": ["height", "width", "channels"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "dataset"
        ds = LeRobotDataset.create(repo_id, fps=30, root=root, robot_type="so101_follower", features=features, use_videos=False)
        buf = ds.create_episode_buffer()
        buf.update({"size": n, "observation.state": q, "action": a, "observation.sim_time_s": t[:, None],
                    "action_end_sim_time_s": e[:, None], "frame_index": np.arange(n), "timestamp": np.arange(n)/30,
                    "task": ["pick up the red block"] * n})
        for cam, feature in zip(("overhead", "wrist"), SERVER_CAMERAS, strict=True):
            buf[feature] = [str(((source if i + 1 < live["teacher_ticks"] else hold) / cam / f"frame_{i+1:06d}.png").resolve()) for i in range(n)]
            if boundary is not None:
                buf[feature][hold_start] = str((grid_boundary/f"{cam}.png").resolve())
        ds.save_episode(episode_data=buf)
        ds.finalize()
        del ds
        gc.collect()
        i = 0
        for shard in sorted((root / "data").rglob("*.parquet")):
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=8):
                for row in batch.to_pylist():
                    if row["frame_index"] != i or row["episode_index"] != 0 or not np.isclose(row["timestamp"], i/30):
                        raise ValueError(f"Serialized nominal learning clock changed at frame {i}")
                    np.testing.assert_array_equal(np.asarray(row["observation.sim_time_s"]).reshape(-1), [t[i]])
                    np.testing.assert_array_equal(np.asarray(row["action_end_sim_time_s"]).reshape(-1), [e[i]])
                    np.testing.assert_array_equal(row["observation.state"], q[i])
                    np.testing.assert_array_equal(row["action"], a[i])
                    for cam, feature in zip(("overhead", "wrist"), SERVER_CAMERAS, strict=True):
                        with Image.open(BytesIO(row[feature]["bytes"])) as image:
                            if (image.mode != "RGB" or image.size != (640,480) or hashlib.sha256(image.tobytes()).hexdigest()
                                    != pixels[i][f"{cam}/frame_{i+1:06d}.png"]):
                                raise ValueError("Serialized camera frame differs from original source")
                    i += 1
        reopened = LeRobotDataset(repo_id, root=root, download_videos=False)
        if i != n or len(reopened) != n or reopened.num_episodes != 1:
            raise ValueError("Incomplete standalone LeRobot episode")
        del reopened
        gc.collect()
        evidence = root / "meta" / "evidence"
        evidence.mkdir()
        for name in ("authorship.json","codex_events.jsonl","response.json","prompt.txt","program.py","aspire_trace.json",
                     "v3_metadata.json","v3_episode.mcap","v3_final_state.npz","failure_overhead.png","failure_wrist.png",
                     "manifest.json","rgb_sha256.json","physics.npy","transitions.npz","aspire_grasp.md"):
            shutil.copyfile(source / name, evidence / name)
        for name in ("manifest.json", "rgb_sha256.json", "first_training_state.npy", "post_success_start.npz", "physics.npy", "transitions.npz"):
            shutil.copyfile(hold / name, evidence / ("hold_" + name))
        for name, expected in auth["image_sha256"].items():
            if sha_file(source / name) != expected:
                raise ValueError("Original model input image changed")
            shutil.copyfile(source / name, evidence / name)
        for name in ("LICENSE", "NOTICE"):
            shutil.copyfile(aspire / name, evidence / ("ASPIRE_" + name))
        if boundary is not None:
            shutil.copytree(grid_boundary, evidence/"measured_grid_boundary")
        np.savez(evidence / "omitted_takeover_transition.npz", **omitted)
        item = {"episode_index": 0, "source_kind": "live_codex_aspire_recovery", "layout_id": 2, "split": "development",
                "source_policy_artifact": V3, "source_mcap_sha256": original["mcap_sha256"],
                "source_takeover_snapshot_sha256": original["final_state_sha256"], "offset_s": float(t[0]),
                "failed_policy_takeover_s": take, "source_tick_offset": 1, "frames": n,
                "approved_raw_controls": live["teacher_ticks"], "omitted_takeover_controls": 1,
                "omitted_duration_s": first_end - take, "approved_recovery_training_controls": live["teacher_ticks"]-1,
                "frames_before_hold": live["teacher_ticks"]-1, "measured_hold_controls": 40,
                "full_40_action_anchors": n - 39, "end_s": float(e[-1]), "hold_min_lift_m": tail["min_lift_m"],
                "initial_state_sha256": tail["first_training_integration_sha256"], "teacher_manifest_sha256": sha_file(source/"manifest.json"),
                "hold_manifest_sha256": sha_file(hold/"manifest.json"), "model_authorship_sha256": sha_file(source/"authorship.json"),
                "program_sha256": sha_file(source/"program.py")}
        if boundary is not None:
            item["measured_grid_boundary"] = {"training_frame": hold_start, "time_s": boundary["time_s"],
                                              "manifest_sha256": sha_file(grid_boundary/"manifest.json")}
        provenance = {"schema": "so101.groot_training_sources.v2", "release": repo_id, "standalone": True, "included_in_v4": False,
                      "baseline_artifact": BASE, "intervened_student_artifact": V3, "gate_sha256": live["gate_sha256"],
                      "joint_semantics": SEMANTICS, **unit_profile_metadata(), "camera_order": ["overhead","wrist"],
                      "timebase": "timestamp is the nominal LeRobot 30 Hz index. observation.sim_time_s and action_end_sim_time_s are measured absolute MuJoCo times.",
                      "sources": [item]}
        (root/"meta"/"teaching_sources.json").write_text(json.dumps(provenance, indent=2)+"\n")
        root.rename(output)
        print(json.dumps(item), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "hold", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--aspire", type=Path, default=Path("outputs/aspire-source"))
    cli.add_argument("--repo-id", default=REPO, help="Dataset identity written into this independently exported lesson")
    cli.add_argument("--grid-boundary", type=Path, help="Verified observation sampled inside a constant gripper hold")
    args = cli.parse_args()
    export(args.source, args.hold, args.output, args.aspire, args.repo_id, args.grid_boundary)
