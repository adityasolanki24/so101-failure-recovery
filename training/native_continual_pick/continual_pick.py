"""Run two further teacher-off acquisition, correction and native weight refitting rounds."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from eval_native_decoder import run as evaluate
from native_decoder_fit import label_rows
from native_decoder_lessons import OFFSETS, scene
from native_decoder_takeovers import collect
from native_pair_model import load_parent
from native_residual_study import record
from native_workcell_decoder import fit
from run_tracker import publish

BANKS = {"confirm_a": 252000, "confirm_b": 253000}
TRAIN_COUNT = 48
HELD = {74000 + i for i in range(192) if i % 8 == 1}
SOURCE_HASH = "97d8346d3c940a9e2d1f4085c2e6437c8c8b5f598699ac4428869c3896053e8a"


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(root, out):
    source = root / "mass-study"
    checkpoint = root / "checkpoint"
    out.mkdir(parents=True, exist_ok=True)
    if sha(source / "round2.pt") != SOURCE_HASH:
        raise ValueError("Unexpected starting checkpoint")
    new_models = out / "weights"
    new_models.mkdir(exist_ok=True)
    paths = [source / "round1.pt", source / "round2.pt"]
    route = torch.load(source / "routing.pt", weights_only=True)
    robot = torch.load(paths[-1], weights_only=True)["robot"]
    init = {"robot": robot, "deployment": route}
    history = torch.load(source / "original.features", weights_only=True) + torch.load(
        source / "new.features", weights_only=True
    )
    replay_pool = [r for r in history if r[0] not in HELD and len(r[2]) == 40]
    if not replay_pool or not route["residual_channels"]["mass_normalization"]:
        raise ValueError("Wrong historic fit")
    all_rows = list(history)
    replay_rows = list(history)
    rng = np.random.default_rng(8049)
    publish(
        out,
        "setup",
        "complete",
        "Identified the published R2 weights",
        starting_delta=SOURCE_HASH,
    )
    runtime = load_parent(checkpoint)
    for round_id, offset in ((3, 250000), (4, 251000)):
        stage = out / f"round{round_id}"
        spec = stage / "layouts"
        split = f"native-continual-pick-v1/acq-{round_id}"
        OFFSETS[split] = offset
        write(
            spec / "second.json",
            {
                "lessons": [
                    {"geometry": row, "layout": row["id"]}
                    for row in (scene(split, i) for i in range(TRAIN_COUNT))
                ]
            },
        )
        parent = paths[-1]
        visit = stage / "acquisition" / parent.stem
        if not (visit / "actions.npz").exists():
            publish(
                out,
                "rollout",
                "running",
                f"Screening fresh picks with {parent.stem}",
                round_id=round_id,
            )
            evaluate(
                checkpoint,
                stage / "acquisition",
                "acquisition",
                TRAIN_COUNT,
                [parent],
                spec,
                snapshots=True,
                runtime=runtime,
            )
        receipt = read(visit / "trials.json")
        if (
            receipt["checkpoint"] != sha(parent)
            or len(receipt["trials"]) != TRAIN_COUNT
        ):
            raise ValueError("Wrong native acquisition checkpoint")
        misses = {r["layout"] for r in receipt["trials"] if not r["success"]}
        fixes = stage / "takeovers"
        if not (fixes / "verified.json").exists():
            publish(
                out,
                "teacher",
                "running",
                f"Restoring failed states for round {round_id}",
                round_id=round_id,
                misses=len(misses),
            )
            collect(visit, spec, fixes)
        verified = read(fixes / "verified.json")
        taught = {r["layout"] for r in verified["lessons"] if r.get("stride4_verified")}
        if not taught or not taught <= misses or verified["checkpoint"] != sha(parent):
            raise ValueError("Missing or mismatched verified corrections")
        cache = stage / "added.features"
        if not cache.exists():
            rows = record(runtime, label_rows(fixes, "verified", 4, False), route)
            torch.save(rows, cache)
        rows = torch.load(cache, weights_only=True)
        if (
            len(rows) != len(taught)
            or {r[0] for r in rows} != taught
            or any(len(r[2]) != 40 for r in rows)
        ):
            raise ValueError("Supervised windows do not match the admitted states")
        all_rows.extend(rows)
        for _ in rows:
            replay_rows.append(replay_pool[int(rng.integers(len(replay_pool)))])
        current = new_models / f"round{round_id}.pt"
        control = new_models / f"replay{round_id}.pt"
        for file, bank in ((current, all_rows), (control, replay_rows)):
            if not file.with_suffix(".json").exists():
                fit(
                    checkpoint,
                    bank,
                    HELD,
                    init,
                    file,
                    file.stem,
                    taught if file == current else set(),
                )
        paths.append(current)
        write(
            stage / "receipt.json",
            {
                "parent": sha(parent),
                "starting_successes": TRAIN_COUNT - len(misses),
                "attempts": TRAIN_COUNT,
                "misses": sorted(misses),
                "taught": sorted(taught),
                "added_knots": 40 * len(rows),
                "updated": sha(current),
                "replay": sha(control),
            },
        )
        publish(
            out,
            "train",
            "complete",
            f"Froze native {current.stem} and its replay control",
            round_id=round_id,
            corrections=len(taught),
            added_knots=40 * len(rows),
            weights=sha(current),
        )
    candidates = paths + [new_models / "replay4.pt"]
    write(out / "frozen.json", {p.stem: sha(p) for p in candidates})
    for bank, offset in BANKS.items():
        name = "native-continual-pick-v1/" + bank
        OFFSETS[name] = offset
        for model in candidates:
            folder = out / bank
            if not (folder / model.stem / "actions.npz").exists():
                evaluate(checkpoint, folder, name, 32, [model], spec, runtime=runtime)
            publish(
                out,
                "evaluate",
                "running",
                f"Scored {model.stem} on {bank}",
                round_id=5,
                successes=sum(
                    r["success"]
                    for r in read(folder / model.stem / "trials.json")["trials"]
                ),
                total=32,
            )
    for round_id, models in ((3, paths[2:]), (4, paths[3:])):
        stage = out / f"round{round_id}"
        for model in models:
            if not (stage / "revisit" / model.stem / "actions.npz").exists():
                evaluate(
                    checkpoint,
                    stage / "revisit",
                    "acquisition",
                    TRAIN_COUNT,
                    [model],
                    stage / "layouts",
                    runtime=runtime,
                )
    write(
        out / "evaluated.json",
        {"models": [p.stem for p in candidates], "banks": list(BANKS)},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    main(a.root, a.out)
