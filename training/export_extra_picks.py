"""Write a separate 12-episode LeRobot dataset from original and pre-contact ASPIRE runs."""
import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from export_pick_demos import sha_file
from so101_recovery.volo.learned_client import (
    IMAGE_SHAPE, JOINTS, LEGACY_PROFILE, SEMANTICS, SERVER_CAMERAS, to_model_units, unit_profile_metadata,
)

LAYOUTS = (0, 1, 2, 3, 4, 6)
REPO_ID = "local/so101-aspire-first-pick"
BASE = "sha256:04a1e21e24989cd7a80ba978dc6203462c37c0b8074dd815ec5d8a3e8f7bd3e2"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_source(root, layout, kind, baseline, run, gate, profile, episode_index):
    folder = root / f"layout-{layout}"
    manifest = json.loads((folder / "manifest.json").read_text())
    parent = baseline / f"layout-{layout}"
    original = json.loads((parent / "metadata.json").read_text())
    branch = kind == "pre_contact_correction"
    schema = "so101.aspire_precontact.v1" if branch else "so101.aspire_pick.v1"
    start_kind = "baseline_precontact_state" if branch else "baseline_initial_state"
    if (manifest["schema"] != schema or manifest["start"] != start_kind or manifest["approved"] is not True
            or manifest["split"] != "development" or manifest["layout_id"] != layout
            or manifest["gate_sha256"] != digest(gate) or manifest["hz"] != 30
            or manifest["instruction"] != gate["instruction"] or manifest["verdict"]["reason"] != "lifted_and_held"
            or original["success"] or original["teacher_actions"] or original["run_sha256"] != digest(run)
            or original["unit_profile_sha256"] != profile["unit_profile_sha256"]
            or original["mcap_sha256"] != sha_file(parent / "episode.mcap")
            or manifest["initial_state_sha256"] != original["initial_state_sha256"]
            or manifest["baseline"] != {"policy": run["policy"], **original}):
        raise ValueError(f"Source lineage or pick verdict failed for {folder}")
    for filename, expected in manifest["sha256"].items():
        if sha_file(folder / filename) != expected:
            raise ValueError(f"Changed source file {folder / filename}")
    offset = manifest.get("source_tick_offset", 0)
    initial_state = original["initial_state_sha256"]
    if branch:
        if offset not in (15, 30, 45):
            raise ValueError("Unexpected pre-contact offset")
        with np.load(folder / "precontact_state.npz", allow_pickle=False) as snapshot:
            initial_state = hashlib.sha256(snapshot["state"].astype("<f8").tobytes()).hexdigest()
            if (initial_state != manifest["offset_integration_state_sha256"] or int(snapshot["ticks"]) != offset
                    or int(snapshot["layout_id"]) != layout):
                raise ValueError("Pre-contact integration state differs from the recorded starting state")
    with np.load(folder / "transitions.npz", allow_pickle=False) as rows:
        n = manifest["ticks"]
        start, end = rows["observation_time_s"], rows["action_end_time_s"]
        if (n <= 0 or start.shape != (n,) or end.shape != (n,) or not np.all(np.isfinite(start))
                or not np.all(np.isfinite(end)) or not np.array_equal(start[1:], end[:-1]) or not np.all(end > start)
                or np.any(np.abs(start - (np.arange(n) + offset) / 30) > .00251) or end[-1] > gate["horizon_s"] + 1e-8):
            raise ValueError("Source clocks are misaligned or exceeded the original horizon")
        states = to_model_units(rows["observation.state"], profile=LEGACY_PROFILE)
        actions = to_model_units(rows["action"], profile=LEGACY_PROFILE)
        start_s = float(start[0])
    pixels = json.loads((folder / "rgb_sha256.json").read_text())
    if states.shape != (n, 6) or actions.shape != (n, 6) or len(pixels) != n:
        raise ValueError("Missing source transitions")
    metadata = {"episode_index": episode_index, "layout_id": layout, "source_kind": kind, "frames": n,
                "source_tick_offset": offset, "offset_s": start_s, "initial_state_sha256": initial_state,
                "baseline_initial_state_sha256": original["initial_state_sha256"],
                "baseline_mcap_sha256": original["mcap_sha256"], "teacher_manifest_sha256": sha_file(folder / "manifest.json"),
                "transitions_sha256": sha_file(folder / "transitions.npz")}
    if branch:
        metadata["source_snapshot_sha256"] = manifest["branch_snapshot_sha256"]
    return folder, states, actions, pixels, metadata


def audit(root, episodes):
    seen = [0] * len(episodes)
    cols = ["episode_index", "frame_index", "observation.state", "action", *SERVER_CAMERAS]
    for path in sorted((root / "data").rglob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=12, columns=cols):
            for row in batch.to_pylist():
                e, i = row["episode_index"], row["frame_index"]
                _, states, actions, pixels, info = episodes[e]
                if seen[e] != i:
                    raise ValueError("Missing, shuffled or repeated frame")
                np.testing.assert_array_equal(row["observation.state"], states[i])
                np.testing.assert_array_equal(row["action"], actions[i])
                for camera, feature in zip(("overhead", "wrist"), SERVER_CAMERAS):
                    name = f"{camera}/frame_{i + info['source_tick_offset']:06d}.png"
                    with Image.open(BytesIO(row[feature]["bytes"])) as img:
                        if hashlib.sha256(img.convert("RGB").tobytes()).hexdigest() != pixels[i][name]:
                            raise ValueError(f"Saved {feature} pixels differ at episode {e}, frame {i}")
                seen[e] += 1
    if seen != [e[-1]["frames"] for e in episodes]:
        raise ValueError("Incomplete LeRobot dataset")


def export(first, extras, baseline, output, gate_path):
    if output.exists():
        raise FileExistsError(output)
    gate = json.loads(gate_path.read_text())
    run = json.loads((baseline / "run.json").read_text())
    profile = unit_profile_metadata(LEGACY_PROFILE)
    if (run["gate"] != gate or run["policy"]["artifact_identity"] != BASE
            or any(run["contract"].get(k) != v or run["policy"].get(k) != v for k, v in profile.items())
            or any(gate["layouts"][i]["split"] != "development" for i in LAYOUTS)):
        raise ValueError("Requires the calibrated teacher-off baseline and original gate")
    episodes = []
    for folder, kind in [(first, "first_attempt"), (extras, "pre_contact_correction")]:
        for layout in LAYOUTS:
            episodes.append(read_source(folder, layout, kind, baseline, run, gate, profile, len(episodes)))
    if len({e[-1]["transitions_sha256"] for e in episodes}) != len(episodes):
        raise ValueError("Duplicate source episode")
    joints = {"dtype": "float32", "shape": (6,), "names": list(JOINTS)}
    features = {"action": joints, "observation.state": joints}
    for key in SERVER_CAMERAS:
        features[key] = {"dtype": "image", "shape": IMAGE_SHAPE, "names": ["height", "width", "channels"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "dataset"
        dataset = LeRobotDataset.create(REPO_ID, fps=30, root=root, robot_type="so101_follower",
                                        features=features, use_videos=False, image_writer_threads=4)
        for folder, states, actions, pixels, source in episodes:
            for i in range(source["frames"]):
                frame = {"observation.state": states[i], "action": actions[i], "task": gate["instruction"]}
                for camera, feature in zip(("overhead", "wrist"), SERVER_CAMERAS):
                    name = f"{camera}/frame_{source['source_tick_offset'] + i:06d}.png"
                    with Image.open(folder / name) as img:
                        if img.mode != "RGB" or img.size != (IMAGE_SHAPE[1], IMAGE_SHAPE[0]):
                            raise ValueError(f"Source camera format differs for {name}")
                        arr = np.array(img)
                    if hashlib.sha256(arr.tobytes()).hexdigest() != pixels[i][name]:
                        raise ValueError(f"Source RGB digest differs for {name}")
                    frame[feature] = arr
                dataset.add_frame(frame)
            dataset.save_episode()
            print(source["source_kind"], folder.name, source["frames"], flush=True)
        dataset.finalize()
        del dataset
        audit(root, episodes)
        sources = [e[-1] for e in episodes]
        provenance = {"schema": "so101.groot_training_sources.v2", "gate_sha256": digest(gate),
                      "baseline_run_sha256": digest(run), "baseline_artifact": BASE, **profile,
                      "joint_semantics": SEMANTICS, "camera_order": ["overhead", "wrist"], "sources": sources}
        (root / "meta" / "teaching_sources.json").write_text(json.dumps(provenance, indent=2) + "\n")
        saved = LeRobotDataset(REPO_ID, root=root)
        if saved.num_episodes != len(episodes) or len(saved) != sum(s["frames"] for s in sources):
            raise ValueError("LeRobot reopen failed")
        del saved
        root.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "extras", "baseline", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--gate", type=Path, default=Path("src/so101_recovery/volo/pick_gate.json"))
    args = parser.parse_args()
    export(args.first, args.extras, args.baseline, args.output, args.gate)
