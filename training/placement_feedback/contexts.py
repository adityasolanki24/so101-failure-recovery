"""Collect the real push and native placement opening shared by all experimental arms."""

import argparse
import json
from pathlib import Path

import numpy as np
from continual_tasks import COLORS, TaskScore, geometry, instruction, new_scene
from landmark_experiment import write
from landmark_policy import execute
from native_pair_model import PARENT_SHA
from run_tracker import publish
from transfer_so101 import Monitor, Native


def files(root, bank, split, i, color):
    return root / "contexts" / bank / split / f"{i}-{color}.npz"


def other(color):
    return COLORS[1 - COLORS.index(color)]


def read(path):
    return json.loads(path.read_bytes())


def layout(cfg, bank, split, i):
    return geometry("/".join([cfg["study"], bank, split]), i)


def advance(sim, actions, judge):
    for action in actions:
        sim.step(action, judge)


def main(config, out, prior, checkpoint):
    cfg = read(config)
    out.mkdir(exist_ok=True, parents=True)
    publish(
        out, "setup", "running", "Loading the verified native V3 checkpoint", round_id=0
    )
    native = Native(checkpoint, PARENT_SHA)
    head = read(prior / "sequential/misses-push.json")
    for split, n in cfg["layouts"].items():
        for i in range(n):
            for bank in cfg["banks"]:
                for color in COLORS:
                    path = files(out, bank, split, i, color)
                    if path.exists():
                        continue
                    path.parent.mkdir(exist_ok=True, parents=True)
                    sim = new_scene(layout(cfg, bank, split, i))
                    first = other(color)
                    try:
                        gate = Monitor(TaskScore(sim, "push", first), False)
                        native.model.reset()
                        prompt = instruction("push", first)
                        prefix = native.act(sim.observation(), prompt)
                        actions = []
                        for command in prefix:
                            sim.step(command, gate)
                            actions.append(sim.env.data.ctrl.copy())
                        execute(head, prompt, sim, gate, cfg["stage_ticks"], actions)
                        place = native.act(
                            sim.observation(), instruction("place", color)
                        )
                        with path.with_suffix(".part").open("wb") as f:
                            np.savez_compressed(
                                f,
                                push=actions,
                                place=place,
                                initial_place=sim.integration_state(),
                                push_success=gate.judge.metrics()["success"],
                            )
                        path.with_suffix(".part").replace(path)
                    finally:
                        sim.env.close()
            publish(
                out,
                "rollout",
                "running",
                f"Collecting shared push trajectories for {split}",
                round_id=0,
                done=i + 1,
                total=n,
                unit="layout pairs",
            )
        write(out / (split + "-ready.json"), {"layouts_per_bank": n})
    print("All contexts saved", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("config", "out", "prior", "checkpoint"):
        p.add_argument(k, type=Path)
    main(**vars(p.parse_args()))
