"""Materialize a source-only checkerboard of 16 complete auxiliary demonstrations."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

from prepare_relative_groot import PRIMARY_SPLIT, PROFILE

INDICES = (16, 17, 18, 19, 24, 25, 26, 27, 32, 33, 34, 35, 40, 41, 42, 43)
PARENT = "4e97aebe96e8ad2125a2cbf46d128a2109cf15860bbb8dff9861a55d18ebd724"
NUMBER_ROWS = 2834


def manifest(source):
    raw = (source / "meta/teaching_sources.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PARENT:
        raise ValueError("Expected the publicized 112-episode archive")
    full = json.loads(raw)
    picks = [row for row in full["sources"] if row["source_kind"] == "auxiliary_synthetic_expert_first_attempt"
             and row["split"] == "auxiliary_training" and row["scene"]["index"] < 32
             and sum(row["scene"]["grid_cell"]) % 2 == 0]
    if tuple(r["episode_index"] for r in picks) != INDICES or sum(r["frames"] for r in picks) != NUMBER_ROWS:
        raise ValueError("The frozen 16-source manifest differs")
    return {"schema": "so101.pi05_pilot16.v1", "parent_manifest_sha256": PARENT,
            "unit_profile_sha256": PROFILE, "joint_names": full["joint_names"], "control_hz": 30,
            "split": "auxiliary_training", "selection": "Original 4x8 training draw, even sum of grid indices",
            "auxiliary_experts": {"split_sha256": PRIMARY_SPLIT}, "source_episode_indices": list(INDICES),
            "sources": [{**r, "parent_episode_index": r["episode_index"], "episode_index": i} for i, r in enumerate(picks)]}


def stage(root, source):
    import pyarrow.parquet as pq
    from lerobot.datasets.dataset_tools import split_dataset
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    meta = manifest(source)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "data"
    if path.exists():
        raise FileExistsError(path)
    native = LeRobotDataset("local/so101-aspire-first-pick", root=source)
    split = split_dataset(native, {"data": list(INDICES)}, output_dir=root)["data"]
    if split.meta.total_episodes != 16 or split.meta.total_frames != NUMBER_ROWS:
        raise ValueError("Dataset split produced unexpected counts")
    cols = ["episode_index", "frame_index", "observation.state", "action"]
    def values(dataset, selected):
        parts = {}
        for path in sorted((dataset / "data").rglob("*.parquet")):
            for batch in pq.ParquetFile(path).iter_batches(columns=cols):
                for row in batch.to_pylist():
                    ep = row["episode_index"]
                    if ep in selected:
                        parts.setdefault(ep, []).append((row["frame_index"], row["observation.state"], row["action"]))
        return [sorted(parts[ep]) for ep in selected]
    original = values(source, INDICES)
    actual = values(path, range(16))
    if actual != original or [len(x) for x in actual] != [row["frames"] for row in meta["sources"]]:
        raise ValueError("Native subset joint rows differ from their prespecified demonstrations")
    stats_path = path / "meta/stats.json"
    stats = json.loads(stats_path.read_bytes())
    for k, j in (("observation.state", 1), ("action", 2)):
        x = np.asarray([row[j] for episode in actual for row in episode], dtype=np.float32)
        for percentile in (1, 10, 50, 90, 99):
            stats[k][f"q{percentile:02}"] = np.quantile(x, percentile / 100, axis=0).astype(np.float32).tolist()
    stats_path.write_text(json.dumps(stats, indent=2) + "\n")
    (path / "meta/teaching_sources.json").write_text(json.dumps(meta, indent=2) + "\n")
    shutil.copyfile(source / "meta/aux_split.json", path / "meta/aux_split.json")
    # The pilot's physical dataset and processors are independent. Only the immutable
    # pretrained weights and tokenizer model share storage with the full-data arm.
    for name in ("base/config.json", "base/model.safetensors", "tokenizer/tokenizer.model"):
        dest = root / name
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            os.link(root.parent / name, dest)
    print("Pilot verified: 16 episodes, 2,834 frames, 2,050 full K50 anchors", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    stage(args.root.resolve(), args.source.resolve())
