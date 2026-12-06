"""Run teacher-off acquisition, verified retraining and fresh paired native decoder trials."""

import argparse
import json
import shutil
import statistics
from pathlib import Path

import torch
from eval_native_decoder import run as evaluate
from native_decoder_fit import select_state, train
from native_decoder_takeovers import collect
from native_multistep_decoder import run as train_four
from native_pair_model import load_parent


def choose_pilot(pilot):
    choices = []
    for file in sorted(pilot.glob("*/trials.json")):
        rows = json.loads(file.read_bytes())["trials"]
        if len(rows) != 16:
            raise ValueError("Incomplete clock pilot")
        choices.append(
            (
                -sum(r["success"] for r in rows),
                -statistics.median(r["max_lift_m"] for r in rows),
                file.parent.name,
            )
        )
    if len(choices) != 4:
        raise ValueError("Expected four completed clock candidates")
    return min(choices)[2]


def run(checkpoint, data, out, branch, first, pilot):
    out.mkdir(parents=True, exist_ok=True)
    runtime = load_parent(checkpoint)
    layer = select_state(runtime[0])
    head = runtime[0]._groot_model.action_head
    base_steps = head.num_inference_timesteps
    w = layer.W[:, :, :6].detach().clone()
    b = layer.b[:, :6].detach().clone()

    def reset():
        with torch.no_grad():
            layer.W[:, :, :6].copy_(w)
            layer.b[:, :6].copy_(b)
            head.num_inference_timesteps = base_steps

    if branch == "four":
        first = out / "first"
        name = "native4"
        if not (first / f"{name}.json").exists():
            train_four(checkpoint, data, first, runtime=runtime)
            reset()
    else:
        name = choose_pilot(pilot)
    prior = first / f"{name}.pt"
    acquisition = out / "acquisition"
    run_dir = acquisition / name
    if not (run_dir / "actions.npz").exists():
        evaluate(checkpoint, acquisition, "acquisition", 24, [prior], data, snapshots=True, runtime=runtime)
        reset()
    takeovers = out / "takeovers"
    if not (takeovers / "verified.json").exists():
        collect(run_dir, data, takeovers)
    sources = [("round1", prior)]
    for stage in ("second", "replay") if branch == "four" else ("second",):
        update = out / stage
        if not (update / f"{name}.json").exists():
            if branch == "four":
                train_four(
                    checkpoint,
                    data,
                    update,
                    prior,
                    run_dir / "trials.json",
                    takeovers,
                    runtime=runtime,
                    replay_only=stage == "replay",
                )
            else:
                train(
                    checkpoint,
                    data,
                    update,
                    "second",
                    prior,
                    run_dir / "trials.json",
                    takeovers,
                    runtime=runtime,
                )
            reset()
        sources.append(("round2" if stage == "second" else "replay", update / f"{name}.pt"))
    export = out / "weights"
    export.mkdir(exist_ok=True)
    paths = []
    for label, path in sources:
        dest = export / f"{label}.pt"
        shutil.copyfile(path, dest)
        shutil.copyfile(path.with_suffix(".json"), dest.with_suffix(".json"))
        paths.append(dest)
    for split in ("test", "repeat"):
        if not all((out / split / p.stem / "actions.npz").is_file() for p in paths):
            evaluate(checkpoint, out / split, split, 32, paths, data, controls=True, runtime=runtime)
            reset()


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "data", "out"):
        args.add_argument(key, type=Path)
    args.add_argument("--branch", choices=("single", "four"), required=True)
    args.add_argument("--first", type=Path)
    args.add_argument("--pilot", type=Path)
    run(**vars(args.parse_args()))
