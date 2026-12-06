"""Verify lessons from the initial fine-detail policy's own misses and fit three controlled updates."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from matched_frames import MatchedRenderer
from prepare_vlm_readout import observations, scene_spec, visible_label
from vlm_patch_refinement import network, patch_projection, patch_samples, train_head
from vlm_spatial_readout import execute_motor

from so101_recovery.volo.pick_gate import GATE, LAYOUTS, PickScene, PickScore


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def teach(row, motor, renderer, out):
    layout = row["layout"]
    spec = scene_spec("test", layout - 67000)
    LAYOUTS[layout] = spec
    sim = PickScene(layout, hz=30, width=640, height=480)
    try:
        score = PickScore(float(sim.object_pos(GATE["target"])[2]))
        views = observations(sim, motor["clear"], score, renderer)
        state_hash = hashlib.sha256(sim.integration_state().tobytes()).hexdigest()
        hashes = {key: hashlib.sha256(views[key].tobytes()).hexdigest() for key in ("front", "wrist")}
        if state_hash != row["query_state_sha256"] or hashes != row["query_rgb_sha256"]:
            raise ValueError(f"Teacher input differs from student on layout {layout}")
        labels = np.array([visible_label(rgb) for rgb in views["front"]])
        target = labels[labels[:, 2].argmax()]
        if target[2] >= 200:
            execute_motor(sim, score, motor, target[:2])
        verified = score.reason == "lifted_and_held"
        if verified:
            np.savez_compressed(out / f"lesson-{layout}.npz", **views, labels=labels, layout=layout)
        return {
            "layout": layout,
            "student_success": row["arms"]["refined_initial"]["success"],
            "verified": verified,
            "target": target.tolist(),
            "max_lift_m": score.max_lift_m,
            "longest_hold_s": score.longest_hold_s,
            "query_state_sha256": state_hash,
            "query_rgb_sha256": hashes,
        }
    finally:
        sim.env.close()


def acquire(pilot, motor_file, out):
    source = pilot / "trials.json"
    rows = json.loads(source.read_text())
    if [r["layout"] for r in rows] != list(range(67128, 67192)):
        raise ValueError("Expected the 64 completed acquisition layouts")
    failed = [r for r in rows if not r["arms"]["refined_initial"]["success"]]
    if len(failed) != 11:
        raise ValueError("The registered acquisition cohort had 11 actual misses")
    records = {}
    random_group = []
    order = np.random.default_rng(4102).permutation(len(rows)).tolist()
    with np.load(motor_file) as motor, MatchedRenderer() as renderer:
        for row in failed:
            records[row["layout"]] = teach(row, motor, renderer, out)
        own = [r["layout"] for r in failed if records[r["layout"]]["verified"]]
        if not own:
            raise ValueError("No physically verified own-miss lessons")
        for idx in order:
            row = rows[idx]
            layout = row["layout"]
            if layout not in records:
                records[layout] = teach(row, motor, renderer, out)
            if records[layout]["verified"]:
                random_group.append(layout)
            if len(random_group) == len(own):
                break
    if len(random_group) != len(own):
        raise ValueError("Insufficient verified random scenes")
    return {
        "source_trial_sha256": digest(source),
        "initial_student_picks": 64 - len(failed),
        "cohort_size": 64,
        "own_misses": own,
        "random_new": random_group,
        "random_layout_order": [rows[i]["layout"] for i in order],
        "teacher_checks": list(records.values()),
    }


def matched_indices(labels, reference, generator):
    indices = torch.empty(len(reference), dtype=torch.long)
    for value in (0, 1):
        ids = torch.where(labels[:, 0] == value)[0]
        slots = torch.where(reference[:, 0] == value)[0]
        draws = []
        for _ in range((len(slots) + len(ids) - 1) // len(ids)):
            draws.append(ids[torch.randperm(len(ids), generator=generator)])
        if len(slots):
            indices[slots] = torch.cat(draws)[: len(slots)]
    return indices


def run(checkpoint, source, pilot, motor_file, out):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    receipt = acquire(pilot, motor_file, out)
    (out / "teaching.json").write_text(json.dumps(receipt, indent=2) + "\n")
    projection = patch_projection(checkpoint)
    original, labels = patch_samples(sorted(source.glob("train-*.npz"))[:32], projection)
    validation, vy = patch_samples(sorted(source.glob("validation-*.npz")), projection)

    def samples(key):
        return patch_samples([out / f"lesson-{layout}.npz" for layout in receipt[key]], projection)

    new, targets = samples("own_misses")
    random_x, random_y = samples("random_new")
    shutil.copyfile(pilot / "initial.pt", out / "initial.pt")
    saved = torch.load(out / "initial.pt", weights_only=True)
    center, axes = saved["center"], saved["axes"]
    val = (validation - center) @ axes
    groups = (
        ("old-replay", original, labels, 32),
        ("random-new", random_x, random_y, 32 + len(receipt["random_new"])),
        ("own-misses", new, targets, 32 + len(receipt["own_misses"])),
    )
    for key, data, y, n in groups:
        if key != "own-misses":
            order = matched_indices(y, targets, torch.Generator().manual_seed(4102))
            data, y = data[order], y[order]
        model = network(axes.shape[1])
        model.load_state_dict(saved["state"])
        torch.manual_seed(4102)
        train_head(
            model,
            (torch.cat((original, data)) - center) @ axes,
            torch.cat((labels, y)),
            val,
            vy,
            center,
            axes,
            n,
            out / f"{key}.pt",
        )
    receipt.update(
        seed=4102,
        base_rows=len(original),
        extra_rows=len(new),
        extra_foreground_rows=int(targets[:, 0].sum()),
        epochs=80,
        steps_per_arm=80 * ((len(original) + len(new) + 255) // 256),
        weights={k: digest(out / f"{k}.pt") for k in ("initial", *(row[0] for row in groups))},
    )
    (out / "training.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "source", "pilot", "motor_file", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
