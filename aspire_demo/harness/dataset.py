"""Write and reopen genuine LeRobot v3 datasets using the pinned official SDK."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from env.world import CONTROL_FPS, JOINTS, write_json

from .library import grounded_motion_sources
from .recording import sha256


def dataset_class():
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise RuntimeError(
            "LeRobot export requires the dataset extra. Run "
            "uv sync --frozen --extra test --extra dataset, or install requirements-dataset.txt"
        ) from exc
    return LeRobotDataset


def read_recording(directory, split):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if (
        manifest["schema"] != "so101.recovery_transitions.v1"
        or manifest["split"] != split
        or manifest["joint_order"] != JOINTS
        or manifest["fps"] != CONTROL_FPS
        or manifest["physical_success"] is not True
        or not manifest["complete_control_periods"]
        or manifest["frames"] < 2
    ):
        raise ValueError(
            "Only successful, complete recordings with the requested split are eligible"
        )
    if split not in ("train", "validation", "manual"):
        raise ValueError("Unknown dataset split")
    expected_source = "manual" if split == "manual" else "llm_generated"
    if manifest["provenance"] != expected_source:
        raise ValueError("Manual or unknown sources cannot enter an LLM dataset")
    result_path = directory.parent / "result.json"
    result = json.loads(result_path.read_text())
    start = json.loads((directory.parent / "start.json").read_text())
    filename = manifest.get("policy_filename") or (
        "manual_policy.py"
        if (directory.parent / "manual_policy.py").exists()
        else "generated_policy.py"
    )
    if filename not in ("manual_policy.py", "generated_policy.py"):
        raise ValueError("Unknown source policy filename")
    policy = directory.parent / filename
    if (
        not result["success"]
        or not result["execution"]["completed"]
        or not result["physical_result"]["success"]
        or not start["exact_match"]
        or start["reset_called"]
        or start["actual_fingerprint"] != manifest["snapshot_fingerprint"]
        or result["start_fingerprint"] != manifest["snapshot_fingerprint"]
        or sha256(result_path) != manifest["result_sha256"]
        or sha256(policy) != manifest["policy_sha256"]
        or sha256(directory / "transitions.npz") != manifest["transitions_sha256"]
    ):
        raise ValueError("Recording provenance or source integrity mismatch")
    if split != "manual" and not {"red_cube", "box"} <= grounded_motion_sources(
        policy.read_text()
    ):
        raise ValueError("Training sources must use perception-based motion")
    with np.load(directory / "transitions.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    n = manifest["frames"]
    starts, ends = arrays["observation_time_s"], arrays["action_end_time_s"]
    if (
        arrays["state"].shape != (n, 6)
        or arrays["action"].shape != (n, 6)
        or starts.shape != (n,)
        or ends.shape != (n,)
        or len(manifest["image_sha256"]) != n
        or not all(np.isfinite(a).all() for a in arrays.values())
        or not np.allclose(
            starts, starts[0] + np.arange(n) / CONTROL_FPS, rtol=0, atol=1e-8
        )
        or not np.allclose(ends - starts, 1 / CONTROL_FPS, rtol=0, atol=1e-8)
        or not np.isclose(starts[0], manifest["initial_sim_time_s"], rtol=0, atol=1e-8)
    ):
        raise ValueError(
            "Observation/action arrays are not aligned at the declared control frequency"
        )
    for i in range(n):
        for camera in ("top", "wrist"):
            name = f"{camera}/frame_{i:06d}.png"
            if sha256(directory / name) != manifest["image_sha256"][i][name]:
                raise ValueError(f"Camera integrity mismatch: {name}")
            with Image.open(directory / name) as img:
                if (
                    img.mode != "RGB"
                    or list(np.asarray(img).shape) != manifest["image_shape"]
                ):
                    raise ValueError("Camera shape/mode mismatch")
    return manifest, arrays


def frame_at(directory, manifest, arrays, i):
    frame = {
        "observation.state": arrays["state"][i],
        "action": arrays["action"][i],
        "task": manifest["task"],
    }
    for camera in ("top", "wrist"):
        with Image.open(Path(directory) / camera / f"frame_{i:06d}.png") as img:
            frame[f"observation.images.{camera}"] = np.array(img)
    return frame


def export_recordings(
    recordings,
    output,
    *,
    split,
    repo_id="local/so101-aspire-recovery",
    alloy_receipt=None,
):
    if split == "train" and (
        not isinstance(alloy_receipt, dict)
        or alloy_receipt.get("schema") != "so101.alloy_ingestion_receipt.v1"
        or not alloy_receipt.get("file_id")
        or not alloy_receipt.get("recording_sha256")
    ):
        raise ValueError("Training export requires a verified Alloy admission receipt")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Dataset already exists; choose a new output: {output}")
    if not recordings:
        raise ValueError("No eligible demonstrations selected")
    sources = [(Path(p), *read_recording(p, split)) for p in recordings]
    if len({p.resolve() for p, _, _ in sources}) != len(sources):
        raise ValueError("The same recording was selected more than once")
    shape = sources[0][1]["image_shape"]
    if any(m["image_shape"] != shape for _, m, _ in sources):
        raise ValueError("All cameras must have the same declared shape")
    joints = {"dtype": "float32", "shape": (6,), "names": JOINTS}
    features = {"observation.state": joints.copy(), "action": joints.copy()}
    for camera in ("top", "wrist"):
        features[f"observation.images.{camera}"] = {
            "dtype": "image",
            "shape": tuple(shape),
            "names": ["height", "width", "channels"],
        }
    cls = dataset_class()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".lerobot-export-", dir=output.parent) as temp:
        root = Path(temp) / "dataset"
        writer = cls.create(
            repo_id=repo_id,
            root=root,
            fps=CONTROL_FPS,
            features=features,
            robot_type="so101_follower",
            use_videos=False,
            video_backend="pyav",
        )
        try:
            for directory, manifest, arrays in sources:
                for i in range(manifest["frames"]):
                    writer.add_frame(frame_at(directory, manifest, arrays, i))
                writer.save_episode()
        finally:
            writer.finalize()
        saved = cls(repo_id, root=root, video_backend="pyav")
        if saved.num_episodes != len(sources) or len(saved) != sum(
            m["frames"] for _, m, _ in sources
        ):
            raise ValueError("LeRobot round-trip lost episodes or frames")
        index = 0
        for directory, manifest, arrays in sources:
            for i in range(manifest["frames"]):
                expected = frame_at(directory, manifest, arrays, i)
                actual = saved[index]
                assert actual["task"] == expected.pop("task")
                for key, value in expected.items():
                    decoded = actual[key].numpy()
                    if ".images." in key:
                        decoded = np.rint(decoded.transpose(1, 2, 0) * 255).astype(
                            np.uint8
                        )
                    np.testing.assert_array_equal(decoded, value)
                if not np.isclose(
                    actual["timestamp"].item(), i / CONTROL_FPS, atol=1e-5
                ):
                    raise ValueError("LeRobot timestamp mismatch")
                index += 1
        info = json.loads((root / "meta/info.json").read_text())
        if info["codebase_version"] != "v3.0":
            raise ValueError("Expected LeRobot dataset v3.0")
        write_json(
            root / "meta/recovery_sources.json",
            {
                "schema": "so101.lerobot_recovery_sources.v1",
                "split": split,
                "training_eligible": split == "train",
                "simulation_only": True,
                "state_units": "radians, including gripper",
                "action_semantics": sources[0][1]["action_semantics"],
                "joint_order": JOINTS,
                "fps": CONTROL_FPS,
                "alloy_receipt": alloy_receipt,
                "sources": [
                    {
                        "episode_index": i,
                        "recording": str(p.resolve()),
                        "manifest_sha256": sha256(p / "manifest.json"),
                        **m,
                    }
                    for i, (p, m, _) in enumerate(sources)
                ],
            },
        )
        del saved, writer
        root.rename(output)
    return {
        "root": str(output),
        "split": split,
        "episodes": len(sources),
        "frames": index,
        "format": "LeRobot v3.0",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "recordings",
        nargs="+",
        type=Path,
        help="Recorded attempt trajectory directories",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--split", choices=("train", "validation", "manual"), required=True
    )
    args = parser.parse_args()
    print(
        json.dumps(
            export_recordings(args.recordings, args.output, split=args.split), indent=2
        )
    )


if __name__ == "__main__":
    main()
