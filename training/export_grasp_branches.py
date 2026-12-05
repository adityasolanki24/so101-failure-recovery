"""Pack three recorded V5-state regrasp demonstrations after hosted Alloy verification."""
import argparse
import gc
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from export_pick_demos import sha_file
from so101_recovery.volo.learned_client import IMAGE_SHAPE, JOINTS, SEMANTICS, SERVER_CAMERAS, to_model_units, unit_profile_metadata

V5 = "sha256:b9e3285787df2da04e976b7b5d59b1f205f647ce6725e47dc8875592f7c1970f"
BASE = "sha256:04a1e21e24989cd7a80ba978dc6203462c37c0b8074dd815ec5d8a3e8f7bd3e2"
REPO = "local/so101-v5-camera-regrasp-three"


def approved(source, receipt):
    m = json.loads((source / "manifest.json").read_bytes())
    r = json.loads(receipt.read_bytes())
    if (m["schema"] != "so101.grasp_branch_demo.v1" or m["source_policy"] != V5 or
            not m["verdict"]["success"] or m["split"] != "development" or
            r["outcome"]["source_manifest_sha256"] != sha_file(source / "manifest.json") or
            r["outcome"]["base_mcap_sha256"] != m["source"]["source_mcap_sha256"] or
            r["outcome"]["program_sha256"] != m["sha256"]["program.py"] or
            not r["outcome"]["success"] or r["outcome"]["first_pick"] or
            set(r["topic_counts"].values()) != {m["teacher_ticks"]}):
        raise ValueError("Hosted review does not verify the successful branch and its source")
    if any(sha_file(source / name) != pin for name, pin in m["sha256"].items()):
        raise ValueError("An approved source file changed")
    return m, r


def export(sources, receipts, destination):
    joints = {"dtype": "float32", "shape": (6,), "names": list(JOINTS)}
    clock = {"dtype": "float64", "shape": (1,), "names": ["seconds"]}
    features = {"observation.state": joints, "action": joints, "observation.sim_time_s": clock, "action_end_sim_time_s": clock}
    for cam in SERVER_CAMERAS:
        features[cam] = {"dtype": "image", "shape": IMAGE_SHAPE, "names": ["height", "width", "channels"]}
    if destination.exists():
        raise FileExistsError(destination)
    entries, expected = [], []
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / "dataset"
        ds = LeRobotDataset.create(REPO, fps=30, root=root, robot_type="so101_follower", features=features, use_videos=False)
        for slot in (1, 2, 3):
            source = sources / f"trial-{slot}"
            m, r = approved(source, receipts / f"trial-{slot}.json")
            if m["slot"] != slot:
                raise ValueError("Unexpected source slot")
            with np.load(source / "transitions.npz") as trace:
                # The first takeover command starts at a 5 ms contact sample, between control boundaries.
                t, end = trace["observation_time_s"][1:], trace["action_end_time_s"][1:]
                q, a = to_model_units(trace["observation.state"][1:]), to_model_units(trace["action"][1:])
            n = m["teacher_ticks"] - 1
            np.testing.assert_array_equal(t[1:], end[:-1])
            if len(t) != n or any(np.abs(t - np.round(t * 30) / 30) > .002501) or not np.all((end > t) & (end - t <= .035001)):
                raise ValueError("Training windows depart from the measured 30 Hz grid")
            rgb = json.loads((source / "rgb_sha256.json").read_bytes())[1:]
            buf = ds.create_episode_buffer()
            buf.update({"size": n, "frame_index": np.arange(n), "timestamp": np.arange(n)/30,
                        "observation.state": q, "action": a, "observation.sim_time_s": t[:,None],
                        "action_end_sim_time_s": end[:,None], "task": ["pick up the red block"]*n})
            for cam, feature in zip(("overhead","wrist"), SERVER_CAMERAS, strict=True):
                buf[feature] = [str((source / cam / f"frame_{i+1:06d}.png").resolve()) for i in range(n)]
            ds.save_episode(episode_data=buf)
            expected.append((q, a, t, end, rgb))
            entries.append({"episode_index": slot-1, "source_kind": "verified_v5_camera_regrasp", "layout_id": 2,
                            "split": "development", "frames": n, "source_policy": V5, "initial_observation_time_s": t[0],
                            "source_mcap_sha256": m["source"]["source_mcap_sha256"], "takeover_state_sha256": m["source"]["integration_sha256"],
                            "program_sha256": m["sha256"]["program.py"], "source_manifest_sha256": sha_file(source/"manifest.json"),
                            "alloy_file_id": r["file_id"], "alloy_inspect": r["inspect"], "omitted_takeover_controls": 1,
                            "approved_teacher_controls": m["teacher_ticks"]})
        ds.finalize()
        del ds
        gc.collect()
        seen = [0]*3
        for shard in sorted((root/"data").rglob("*.parquet")):
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=8):
                for row in batch.to_pylist():
                    episode, i = row["episode_index"], row["frame_index"]
                    q, a, t, end, rgb = expected[episode]
                    if i != seen[episode] or not np.isclose(row["timestamp"], i/30):
                        raise ValueError("Training frame sequence changed")
                    for name, value in (("observation.state", q[i]), ("action", a[i]),
                                        ("observation.sim_time_s", [t[i]]), ("action_end_sim_time_s", [end[i]])):
                        np.testing.assert_array_equal(np.asarray(row[name]).reshape(-1), value)
                    for cam, feature in zip(("overhead","wrist"), SERVER_CAMERAS, strict=True):
                        with Image.open(BytesIO(row[feature]["bytes"])) as frame:
                            if frame.mode != "RGB" or hashlib.sha256(frame.tobytes()).hexdigest() != rgb[i][f"{cam}/frame_{i+1:06d}.png"]:
                                raise ValueError("Serialized training image differs from the recorded sensor")
                    seen[episode] += 1
        if seen != [entry["frames"] for entry in entries]:
            raise ValueError("A branch is incomplete")
        dataset = LeRobotDataset(REPO, root=root, download_videos=False)
        if len(dataset) != sum(seen) or dataset.num_episodes != 3:
            raise ValueError("Unexpected native LeRobot dataset dimensions")
        del dataset
        gc.collect()
        provenance = {"schema": "so101.groot_training_sources.v2", "release": REPO, "baseline_artifact": BASE,
                      "intervened_student_artifact": V5, "gate_sha256": m["gate_sha256"], "joint_semantics": SEMANTICS,
                      **unit_profile_metadata(), "camera_order": ["overhead","wrist"], "sources": entries}
        (root / "meta/teaching_sources.json").write_text(json.dumps(provenance, indent=2)+"\n", encoding="utf8")
        root.rename(destination)
    return {"episodes": len(seen), "frames": sum(seen), "source_manifest_sha256": sha_file(destination/"meta/teaching_sources.json")}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("sources","receipts","destination"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    print(json.dumps(export(args.sources,args.receipts,args.destination),indent=2))
