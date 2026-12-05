"""Append auxiliary expert picks to a verified copy of the original V3 LeRobot dataset."""
import argparse
import gc
import hashlib
import json
import shutil
import tarfile
import time
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from datasets import config as hf_config
from PIL import Image
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from export_pick_demos import sha_file
from so101_recovery.volo.learned_client import LEGACY_PROFILE, SERVER_CAMERAS, to_model_units, unit_profile_metadata

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "teacher" / "aux_split.json"
SPLIT_SHA = "19179da97aa1418ed4d6c7565657228458f07bfaaa2c6c80d25b66d97b58ddf2"
V3_TAR = "c360667d5de7617717b682a2e1c92609edd460d9b073b60aea8f6e99888150dd"
EXPANSION_SHA = "116720178dd45995d5df90bf1fadfce6ffa023e662be1dc88d5cfad93b851470"
REPO = "local/so101-aspire-first-pick"


@contextmanager
def temporary_dataset_cache(directory):
    previous = hf_config.HF_DATASETS_CACHE
    try:
        hf_config.HF_DATASETS_CACHE = directory
        yield
    finally:
        hf_config.HF_DATASETS_CACHE = previous


def verify_parent(archive, source, expected_archive):
    if sha_file(archive) != expected_archive:
        raise ValueError("Parent training input differs from its published archive")
    verified = {}
    with tarfile.open(archive, "r|gz") as tar:
        for item in tar:
            if item.isdir():
                continue
            name = Path(item.name).relative_to(source.name)
            if not item.isfile() or ".." in name.parts:
                raise ValueError("Unexpected parent archive member")
            expected = hashlib.file_digest(tar.extractfile(item), "sha256").hexdigest()
            if sha_file(source / name) != expected:
                raise ValueError(f"Parent differs from its released archive: {name}")
            verified[name] = expected
    if {p.relative_to(source) for p in source.rglob("*") if p.is_file()} != set(verified):
        raise ValueError("Unpublished files in parent dataset")
    return verified


def read_aux(folder, seed, index, episode, gate_sha, split_sha):
    m = json.loads((folder / "manifest.json").read_bytes())
    if (m["schema"] != "so101.auxiliary_expert.v1" or m["source_kind"] != "auxiliary_synthetic_expert_first_attempt"
            or m["matched_prior_miss"] is not False or m["split"] != "auxiliary_training"
            or m["scene"]["seed"] != seed or m["scene"]["index"] != index or m["scene"]["id"] != 10000 + index
            or not m["approved"] or m["split_sha256"] != split_sha or m["gate_sha256"] != gate_sha
            or m["model_conversion"] != unit_profile_metadata(LEGACY_PROFILE) or m["hz"] != 30 or m["dt_s"] != .005
            or m["verdict"]["reason"] != "lifted_and_held" or m["ticks_after_success"] != 40):
        raise ValueError(f"Wrong source, sampling split, units or pick verdict: {folder}")
    replay = m["independent_replay"]
    if replay["verified_hold_ticks"] != 40 or replay["gate_tick"] + 40 != m["ticks"]:
        raise ValueError("Missing verified post-success hold")
    for filename, expected in m["sha256"].items():
        if sha_file(folder / filename) != expected:
            raise ValueError(f"Changed auxiliary source file {folder / filename}")
    n = m["ticks"]
    with np.load(folder / "initial_state.npz", allow_pickle=False) as snap:
        if (int(snap["ticks"]) != 0 or int(snap["layout_id"]) != m["scene"]["id"]
                or hashlib.sha256(snap["state"].astype("<f8").tobytes()).hexdigest() != m["initial_state_sha256"]):
            raise ValueError("Incorrect starting state")
    with np.load(folder / "transitions.npz", allow_pickle=False) as rows:
        q = to_model_units(rows["observation.state"], profile=LEGACY_PROFILE)
        a = to_model_units(rows["action"], profile=LEGACY_PROFILE)
        t, end = rows["observation_time_s"], rows["action_end_time_s"]
        if (q.shape != (n, 6) or a.shape != (n, 6) or not np.isfinite(q).all() or not np.isfinite(a).all()
                or t.shape != (n,) or end.shape != t.shape or t[0] != 0 or not np.array_equal(t[1:], end[:-1])
                or not np.all(end > t) or not np.all(np.abs(t - np.arange(n)/30) < .00251)
                or end[replay["gate_tick"]-1] > 8.00001 or not np.all(a[-40:] == a[-41])):
            raise ValueError("Invalid auxiliary state, controls or timing")
    p = np.load(folder / "physics.npy", allow_pickle=False)
    if p.shape != (replay["physics_samples"], 5) or not np.allclose(np.diff(p[:, 0]), .005, atol=1e-10, rtol=0):
        raise ValueError("Missing synchronized physics samples")
    pixels = json.loads((folder / "rgb_sha256.json").read_bytes())
    if len(pixels) != n:
        raise ValueError("Incomplete source imagery")
    item = {"episode_index": episode, "layout_id": m["scene"]["id"], "seed": seed, "source_kind": m["source_kind"],
            "sampling_draw": 1 + index // 32,
            "split": m["split"], "split_sha256": split_sha, "matched_prior_miss": False, "source_tick_offset": 0, "offset_s": 0.0,
            "frames": n, "frames_before_hold": replay["gate_tick"], "post_success_hold_ticks": 40,
            "initial_state_sha256": m["initial_state_sha256"], "teacher_manifest_sha256": sha_file(folder / "manifest.json"),
            "transitions_sha256": m["sha256"]["transitions.npz"], "source_snapshot_sha256": m["sha256"]["initial_state.npz"],
            "program_sha256": m["teacher"]["program_sha256"], "scene": m["scene"]}
    return q, a, pixels, item


def audit_aux(root, parents, episodes, parent_count, parent_frames):
    seen = [0] * len(episodes)
    columns = ["index", "frame_index", "episode_index", "observation.state", "action", *SERVER_CAMERAS]
    total = parent_frames
    for file in sorted((root / "data").rglob("*.parquet")):
        if file.relative_to(root) in parents:
            continue
        for batch in pq.ParquetFile(file).iter_batches(batch_size=8, columns=columns):
            for row in batch.to_pylist():
                e, i = row["episode_index"] - parent_count, row["frame_index"]
                if not 0 <= e < len(seen) or seen[e] != i or row["index"] != total:
                    raise ValueError("Non-contiguous frame or episode index")
                q, a, px, _ = episodes[e]
                np.testing.assert_array_equal(q[i], row["observation.state"])
                np.testing.assert_array_equal(a[i], row["action"])
                for cam, feature in zip(("overhead", "wrist"), SERVER_CAMERAS, strict=True):
                    with Image.open(BytesIO(row[feature]["bytes"])) as image:
                        if (image.mode != "RGB" or image.size != (640, 480) or hashlib.sha256(image.tobytes()).hexdigest()
                                != px[i][f"{cam}/frame_{i:06d}.png"]):
                            raise ValueError("Saved training pixels differ from the recorded observation")
                seen[e] += 1
                total += 1
    if seen != [len(e[0]) for e in episodes]:
        raise ValueError("Missing auxiliary episodes")
    return total


def reopen_verified_episodes(root, lengths, scratch):
    """Read every episode through LeRobot while bounding its temporary Arrow cache."""
    total = sum(lengths)
    for begin in range(0, len(lengths), 8):
        selection = list(range(begin, min(begin + 8, len(lengths))))
        with TemporaryDirectory(dir=scratch) as cache, temporary_dataset_cache(Path(cache)):
            reader = LeRobotDataset(REPO, root=root, episodes=selection, download_videos=False)
            if (reader.meta.total_episodes != len(lengths) or reader.meta.total_frames != total
                    or len(reader) != sum(lengths[i] for i in selection)
                    or {int(i) for i in reader.hf_dataset.unique("episode_index")} != set(selection)):
                raise ValueError("Native LeRobot episode selection differs from source provenance")
            del reader
            gc.collect()


def export(original, parent_archive, recordings, output, wait, expansion_receipt=None):
    if output.exists():
        raise FileExistsError(output)
    if hashlib.sha256(SPLIT.read_text(encoding="utf8").encode()).hexdigest() != SPLIT_SHA:
        raise ValueError("Training and reserved evaluation seeds differ from the frozen file")
    seeds, start, split_sha, expected_archive = json.loads(SPLIT.read_bytes())["train"], 0, SPLIT_SHA, V3_TAR
    split_file = SPLIT
    if expansion_receipt is not None:
        receipt = json.loads(expansion_receipt.read_bytes())
        split_file = SPLIT.with_name("aux_expansion_split.json")
        raw = split_file.read_text(encoding="utf8").encode()
        if (hashlib.sha256(raw).hexdigest() != EXPANSION_SHA or receipt["parent_archive_sha256"] != V3_TAR
                or receipt["split_sha256"] != SPLIT_SHA or receipt["attempted"] != 32):
            raise ValueError("Expansion requires a verified primary auxiliary release")
        spec = json.loads(raw)
        seeds, start, split_sha = spec["second_draw"] + spec["third_draw"], 32, EXPANSION_SHA
        expected_archive = receipt["dataset_sha256"]
    parent_files = verify_parent(parent_archive, original, expected_archive)
    parent = json.loads((original / "meta" / "teaching_sources.json").read_bytes())
    num_parent = len(parent["sources"])
    num_frames = sum(s["frames"] for s in parent["sources"])
    if parent["unit_profile_sha256"] != unit_profile_metadata()["unit_profile_sha256"]:
        raise ValueError("Parent joint conversion differs")
    if expansion_receipt is None and (num_parent != 16 or num_frames != 3050):
        raise ValueError("Unexpected original V3 source lineage")
    if expansion_receipt is not None and (num_parent != receipt["all_episodes"] or num_frames != receipt["all_rows"]
            or parent["auxiliary_experts"]["split_sha256"] != SPLIT_SHA):
        raise ValueError("Unexpected primary auxiliary source lineage")
    output.parent.mkdir(exist_ok=True, parents=True)
    episodes, rejects = [], []
    stop = time.monotonic() + wait
    with TemporaryDirectory(dir=output.parent) as tmp, temporary_dataset_cache(Path(tmp) / "hf-cache"):
        root = Path(tmp) / "dataset"
        shutil.copytree(original, root)
        # The recording API derives absolute append offsets from the complete parent metadata.
        # Keep one input episode open during appends; reopen the full result after the pixel audit.
        writer = LeRobotDataset(REPO, root=root, episodes=[0], download_videos=False)
        for i, seed in enumerate(seeds, start=start):
            name = f"scene-{i:03d}"
            accepted, rejected = [recordings / state / name for state in ("accepted", "rejected")]
            while not accepted.exists() and not rejected.exists() and time.monotonic() < stop:
                time.sleep(2)
            if accepted.exists() == rejected.exists():
                raise ValueError(f"Expected one finalized first attempt on seed {seed}")
            if rejected.exists():
                m = json.loads((rejected / "manifest.json").read_bytes())
                if m["approved"] or m["scene"]["seed"] != seed or m["split_sha256"] != split_sha:
                    raise ValueError("Invalid rejected recording")
                rejects.append({"seed": seed, "scene_index": i, "reason": m["verdict"]["reason"],
                                "teacher_manifest_sha256": sha_file(rejected / "manifest.json")})
                continue
            episode = read_aux(accepted, seed, i, num_parent + len(episodes), parent["gate_sha256"], split_sha)
            q, a, pixels, item = episode
            # LeRobot accepts recorded image paths directly in an episode. Its stats and Parquet
            # image writer read the real PNGs; audit_aux checks the embedded RGB bytes on disk.
            n = len(q)
            buffer = writer.create_episode_buffer()
            buffer.update({"observation.state": q, "action": a, "size": n,
                           "task": ["pick up the red block"] * n, "frame_index": np.arange(n),
                           "timestamp": np.arange(n, dtype=np.float64) / 30})
            for cam, feature in zip(("overhead", "wrist"), SERVER_CAMERAS, strict=True):
                buffer[feature] = [str((accepted / cam / f"frame_{j:06d}.png").resolve()) for j in range(n)]
            writer.save_episode(episode_data=buffer)
            episodes.append(episode)
            print("Saved", accepted.name, item["frames"], flush=True)
        writer.finalize()
        del writer
        gc.collect()
        for name, expected in parent_files.items():
            if (name.parts[0] == "data" or name.parts[:2] == ("meta", "episodes")) and sha_file(root / name) != expected:
                raise ValueError(f"Appending changed an existing training episode: {name}")
        rows = audit_aux(root, parent_files, episodes, num_parent, num_frames)
        lengths = [s["frames"] for s in parent["sources"]] + [len(e[0]) for e in episodes]
        if sum(lengths) != rows:
            raise ValueError("Mismatch between serialized rows and source episode lengths")
        reopen_verified_episodes(root, lengths, tmp)
        parent["sources"] += [e[-1] for e in episodes]
        if "auxiliary_experts" in parent:
            parent.setdefault("earlier_auxiliary_cohorts", []).append(parent["auxiliary_experts"])
        parent["auxiliary_experts"] = {"parent_archive_sha256": expected_archive, "split_sha256": split_sha,
                    "matched_prior_miss": False, "attempts": len(seeds), "accepted": len(episodes), "rejected": rejects,
                    "source_rows": rows - num_frames, "untouched_evaluation_seed_count": 32}
        (root / "meta" / "teaching_sources.json").write_text(json.dumps(parent, indent=2) + "\n")
        shutil.copyfile(split_file, root / "meta" / split_file.name)
        root.rename(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("original", "parent_archive", "recordings", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--wait-seconds", type=int, default=0, help="Allow in-progress collection to finish")
    cli.add_argument("--expansion-receipt", type=Path, help="Extend the verified 32-scene release with two further draws")
    args = cli.parse_args()
    export(args.original, args.parent_archive, args.recordings, args.output, args.wait_seconds, args.expansion_receipt)
