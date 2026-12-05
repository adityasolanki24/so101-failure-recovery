"""Rescore public physics traces with NumPy. No simulator, robot or cloud credentials required."""

import argparse
import hashlib
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GATE = json.loads((ROOT / "src/so101_recovery/volo/pick_gate.json").read_bytes())
ARCHIVES = ROOT / "docs/evidence/continual-research-archives.json"
COLORS = ("red", "green", "blue")


def held(t, height, fixed, moving, aperture, initial):
    np.testing.assert_allclose(np.diff(t), 0.005, rtol=0, atol=1e-12)
    closed = np.maximum.accumulate(aperture < GATE["closed_cmd_aperture"])
    reopened = np.maximum.accumulate(closed & (aperture > GATE["reopened_cmd_aperture"]))
    contact = (fixed > 0) & (moving > 0) & (height - initial >= GATE["lift_m"]) & ~reopened
    # Pad with zeros to find every uninterrupted run, including those ending at the last sample.
    edges = np.diff(np.r_[0, contact.astype(int), 0])
    duration = t[np.flatnonzero(edges == -1) - 1] - t[np.flatnonzero(edges == 1)]
    return bool(np.any(duration + 1e-10 >= GATE["continuous_bilateral_jaw_contact_s"]))


def audit(archive):
    records = json.loads(ARCHIVES.read_bytes())["archives"]
    record = next((r for r in records if r["run"] == archive.stem), None)
    if record is None:
        raise ValueError(f"Unknown public archive {archive.name}")
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != record["sha256"]:
            raise ValueError("ZIP checksum differs from the published receipt")
    groups = defaultdict(dict)
    with zipfile.ZipFile(archive) as data:
        for filename in sorted(data.namelist()):
            path = PurePosixPath(filename)
            if path.name != "result.json":
                continue
            row = json.loads(data.read(filename))
            split = path.parts[1]
            if split not in ("blind", "fit-check", "earlier", "transfer"):
                continue
            trace = data.read(str(path.with_name("trace.npz")))
            if hashlib.sha256(trace).hexdigest() != row["trace_sha256"] or row["teacher_actions"] != 0:
                raise ValueError(f"Invalid teacher-off trace {path}")
            with np.load(io.BytesIO(trace), allow_pickle=False) as npz:
                samples = npz["physics"].T
            if split == "blind":
                arm, scene = path.parts[2:4]
                if arm.isdigit():
                    arm, scene = scene, arm
                target = row["target"]
                i = 2 + 3 * COLORS.index(target)
                success = held(samples[0], *samples[i : i + 3], samples[1], row["initial_height_m"][target])
            else:
                arm, scene, target = row["arm"], str(row["index"]), "red"
                success = held(*samples, row["original_z"])
            if success != row["success"] or (scene, target) in groups[split, arm]:
                raise ValueError(f"Unexpected physical verdict or duplicate trial at {path}")
            groups[split, arm][scene, target] = success
    for (split, arm), outcomes in sorted(groups.items()):
        scenes = {scene for scene, _ in outcomes}
        colors = COLORS if split == "blind" else ("red",)
        if len(outcomes) != len(scenes) * len(colors):
            raise ValueError(f"Incomplete layout at {split}/{arm}")
        counts = {c: sum(outcomes[s, c] for s in scenes) for c in colors}
        all_pass = sum(all(outcomes[s, c] for c in colors) for s in scenes)
        print(f"{archive.stem} {split}/{arm}   {counts}   all targets {all_pass}/{len(scenes)}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archives", type=Path, nargs="+", help="Downloaded release ZIP files")
    for item in cli.parse_args().archives:
        audit(item)
