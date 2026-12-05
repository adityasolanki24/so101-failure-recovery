"""Pack approved first-attempt development demonstrations in GR00T's native units."""
import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
import numpy as np
import pyarrow.parquet as pq
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from so101_recovery.volo.learned_client import (
    IMAGE_SHAPE, JOINTS, LEGACY_PROFILE, SEMANTICS, SERVER_CAMERAS, to_model_units, unit_profile_metadata,
)


def sha_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def audit_saved_data(root, accepted, sources):
    """Compare saved Parquet rows with each original transition, including decoded pixels."""
    expected = {}
    for source in sources:
        base = accepted / f"layout-{source['layout_id']}"
        with np.load(base / "transitions.npz", allow_pickle=False) as z:
            expected[source["episode_index"]] = (
                to_model_units(z["observation.state"], profile=LEGACY_PROFILE),
                to_model_units(z["action"], profile=LEGACY_PROFILE),
                json.loads((base / "rgb_sha256.json").read_text()),
            )
    seen = {index: 0 for index in expected}
    columns = ["episode_index", "frame_index", "observation.state", "action", *SERVER_CAMERAS]
    for file in sorted((root / "data").rglob("*.parquet")):
        for batch in pq.ParquetFile(file).iter_batches(batch_size=16, columns=columns):
            for row in batch.to_pylist():
                index, tick = row["episode_index"], row["frame_index"]
                state, action, hashes = expected[index]
                if tick != seen[index]:
                    raise ValueError(f"Unexpected saved frame at episode {index}, tick {tick}")
                np.testing.assert_array_equal(row["observation.state"], state[tick])
                np.testing.assert_array_equal(row["action"], action[tick])
                for name, key in zip(("overhead", "wrist"), SERVER_CAMERAS, strict=True):
                    with Image.open(BytesIO(row[key]["bytes"])) as img:
                        actual = hashlib.sha256(img.convert("RGB").tobytes()).hexdigest()
                    if actual != hashes[tick][f"{name}/frame_{tick:06d}.png"]:
                        raise ValueError(f"Saved {name} image changed at episode {index}, tick {tick}")
                seen[index] += 1
    if any(seen[index] != len(state) for index, (state, _, _) in expected.items()):
        raise ValueError("Incomplete saved episode")


def export(accepted, before, gate_path, output, layouts=None):
    if output.exists():
        raise FileExistsError(output)
    gate = json.loads(gate_path.read_text())
    gate_hash = hashlib.sha256(json.dumps(gate, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    run = json.loads((before / "run.json").read_text())
    profile = unit_profile_metadata(LEGACY_PROFILE)
    run_hash = hashlib.sha256(json.dumps(run, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if run["gate"] != gate or any(run["contract"].get(k) != v or run["policy"].get(k) != v for k, v in profile.items()):
        raise ValueError("The source baseline must use the frozen gate and calibrated checkpoint joint frame")
    development = {s["id"] for s in gate["layouts"] if s["split"] == "development"}
    entries = sorted(accepted.glob("*/manifest.json"))
    if layouts is not None:
        if len(set(layouts)) != len(layouts) or not set(layouts) <= development:
            raise ValueError("Select unique development layout IDs")
        entries = [accepted / f"layout-{i}" / "manifest.json" for i in layouts]
    if not entries:
        raise ValueError("No approved teacher trajectories found")
    joints_feature = {"dtype": "float32", "shape": (6,), "names": list(JOINTS)}
    features = {"action": joints_feature, "observation.state": joints_feature}
    for key in SERVER_CAMERAS:
        features[key] = {"dtype": "image", "shape": IMAGE_SHAPE, "names": ["height", "width", "channels"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "dataset"
        dataset = LeRobotDataset.create("local/so101-aspire-first-pick", fps=30, root=root, features=features,
                                        robot_type="so101_follower", use_videos=False)
        sources = []
        for meta in entries:
            manifest = json.loads(meta.read_text())
            layout = manifest["layout_id"]
            if not (manifest["approved"] is True and layout in development and manifest["split"] == "development"
                    and manifest["start"] == "baseline_initial_state" and manifest["gate_sha256"] == gate_hash
                    and manifest["hz"] == 30 and manifest["instruction"] == gate["instruction"]):
                raise ValueError(f"Ineligible source {meta}")
            original = json.loads((before / f"layout-{layout}" / "metadata.json").read_text())
            if (original["success"] or original["teacher_actions"] != 0 or original["layout_id"] != layout
                    or original["run_sha256"] != run_hash or original.get("unit_profile_sha256") != profile["unit_profile_sha256"]
                    or manifest["baseline"]["policy"] != run["policy"]
                    or manifest["baseline"]["mcap_sha256"] != original["mcap_sha256"]
                    or sha_file(before / f"layout-{layout}" / "episode.mcap") != original["mcap_sha256"]
                    or manifest["initial_state_sha256"] != original["initial_state_sha256"]
                    or manifest["verdict"]["reason"] != "lifted_and_held"):
                raise ValueError(f"No genuine teacher-off miss for layout {layout}")
            archive = meta.parent / "transitions.npz"
            for filename in ("transitions.npz", "rgb_sha256.json", "physics.npy", "program.py", "aspire_trace.json"):
                if sha_file(meta.parent / filename) != manifest["sha256"][filename]:
                    raise ValueError(f"Teaching source changed: {filename}")
            pixels = json.loads((meta.parent / "rgb_sha256.json").read_text())
            with np.load(archive, allow_pickle=False) as arrays:
                joint = to_model_units(arrays["observation.state"], profile=LEGACY_PROFILE)
                action = to_model_units(arrays["action"], profile=LEGACY_PROFILE)
                n = manifest["ticks"]
                if n <= 0 or len(pixels) != n or joint.shape != (n, 6) or action.shape != joint.shape:
                    raise ValueError(f"Invalid controls {archive}")
                start, end = arrays["observation_time_s"], arrays["action_end_time_s"]
                # The judge may end the final action on a 5 ms physics substep.
                if (start.shape != (n,) or end.shape != (n,) or not np.isfinite(start).all()
                        or not np.isfinite(end).all() or not np.allclose(start[1:], end[:-1], rtol=0, atol=1e-6)
                        or np.any(np.abs(start - np.arange(n)/30) > .00251)
                        or not (0 < end[-1] - start[-1] <= .035001)):
                    raise ValueError("Observation and applied-action times are not aligned at 30 Hz")
                for i in range(n):
                    frame = {"observation.state": joint[i], "action": action[i], "task": manifest["instruction"]}
                    for name, key in zip(("overhead", "wrist"), SERVER_CAMERAS, strict=True):
                        view = f"{name}/frame_{i:06d}.png"
                        with Image.open(meta.parent / view) as img:
                            if img.mode != "RGB" or img.size != (IMAGE_SHAPE[1], IMAGE_SHAPE[0]):
                                raise ValueError("Camera frame does not match the checkpoint contract")
                            frame[key] = np.array(img)
                            if hashlib.sha256(frame[key].tobytes()).hexdigest() != pixels[i][view]:
                                raise ValueError(f"Unmatched RGB observation: {view}")
                    dataset.add_frame(frame)
                dataset.save_episode()
            sources.append({"episode_index": len(sources), "layout_id": layout, "frames": n,
                            "initial_state_sha256": original["initial_state_sha256"],
                            "baseline_mcap_sha256": original["mcap_sha256"],
                            "teacher_manifest_sha256": sha_file(meta), "transitions_sha256": sha_file(archive)})
        dataset.finalize()
        del dataset
        saved = LeRobotDataset("local/so101-aspire-first-pick", root=root)
        if len(saved) != sum(s["frames"] for s in sources) or saved.num_episodes != len(sources):
            raise ValueError("Saved dataset does not contain every selected episode")
        del saved
        audit_saved_data(root, accepted, sources)
        provenance = {"schema": "so101.groot_training_sources.v2", "gate_sha256": gate_hash,
                      "baseline_run_sha256": run_hash, "baseline_artifact": run["policy"]["artifact_identity"], **profile,
                      "joint_semantics": SEMANTICS, "camera_order": ["overhead", "wrist"], "sources": sources}
        (root / "meta" / "teaching_sources.json").write_text(json.dumps(provenance, indent=2) + "\n")
        root.rename(output)
    return provenance


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("accepted", type=Path)
    p.add_argument("before", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--gate", type=Path, default=Path("src/so101_recovery/volo/pick_gate.json"))
    p.add_argument("--layouts", type=int, nargs="+")
    args = p.parse_args()
    print(json.dumps(export(args.accepted, args.before, args.gate, args.output, args.layouts), indent=2))
