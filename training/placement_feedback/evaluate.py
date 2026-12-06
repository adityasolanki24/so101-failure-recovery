"""Evaluate frozen placements and complete every episode with the original GR00T hybrid pickup."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from contexts import advance, files, layout, other, read
from continual_tasks import COLORS, TaskScore, instruction, new_scene
from controller import Stage, digest, finish, rollout
from landmark_experiment import write
from landmark_policy import execute
from native_pair_model import PARENT_SHA
from run_tracker import publish
from train import wait
from transfer_so101 import Monitor, Native, retained


def score_dir(out, bank, i, color):
    return out / "test" / bank / f"{i}-{color}"


def place_tests(cfg, out, prior, bank):
    model_dir = out / "models" / bank
    wait(model_dir / "frozen.json")
    frozen = read(model_dir / "frozen.json")["weights"]
    models = {"legacy": read(prior / "sequential/misses-place.json")}
    for arm, sha in frozen.items():
        path = model_dir / (arm + ".json")
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError("Changed weights")
        models[arm] = read(path)
    for i in range(cfg["layouts"]["test"]):
        for color in COLORS:
            wait(files(out, bank, "test", i, color))
            dest = score_dir(out, bank, i, color)
            dest.mkdir(exist_ok=True, parents=True)
            for arm in cfg["arms"]:
                path = dest / (arm + ".json")
                if path.is_file():
                    continue
                result, commands, state = rollout(
                    cfg,
                    out,
                    bank,
                    "test",
                    i,
                    color,
                    arm,
                    models[arm.split("-")[0]],
                )
                if commands.shape != (cfg["stage_ticks"], 6):
                    raise ValueError("Invalid stage length")
                np.savez_compressed(path.with_suffix(".npz"), actions=commands)
                write(path, dict(result, end=digest(state)))
        publish(
            out,
            "evaluate",
            "running",
            f"Matched post-push placement, bank {bank}",
            round_id=4,
            done=i + 1,
            total=cfg["layouts"]["test"],
            unit="held-out layouts",
        )
    print("Placement complete", bank, flush=True)


def replay(cfg, out, prior, native, pick_model, bank, i, color, arm, cache):
    directory = score_dir(out, bank, i, color)
    path = directory / (arm + ".json")
    case = read(path)
    with np.load(path.with_suffix(".npz")) as z:
        placement = z["actions"]
    with np.load(files(out, bank, "test", i, color)) as z:
        push = z["push"]
        shared = z["initial_place"]
    sim = new_scene(layout(cfg, bank, "test", i))
    a = other(color)
    try:
        home = {n: sim.object_pos(n).copy() for n in sim.objects}
        judge = Monitor(TaskScore(sim, "push", a), False)
        advance(sim, push, judge)
        pushed = judge.judge.metrics()["success"]
        if not np.array_equal(sim.integration_state(), shared):
            raise ValueError("Push replay mismatch")
        origins = {n: sim.object_pos(n).copy() for n in sim.objects}
        gate = Stage(sim, color)
        advance(sim, placement, gate)
        actual = finish(sim, home, origins, gate, pushed, color)
        if (
            any(case[k] != v for k, v in actual.items())
            or digest(sim.integration_state()) != case["end"]
        ):
            raise ValueError("Held-out placement replay mismatch")
        last = {n: sim.object_pos(n).copy() for n in sim.objects}
        pick = Monitor(TaskScore(sim, "pick", a), False)
        if case["end"] in cache:
            actions = cache[case["end"]]
            advance(sim, actions, pick)
        else:
            prompt = instruction("pick", a)
            native.model.reset()
            actions = []
            for command in native.act(sim.observation(), prompt):
                sim.step(command, pick)
                actions.append(sim.env.data.ctrl.copy())
            execute(pick_model, prompt, sim, pick, 3 * cfg["stage_ticks"], actions)
            cache[case["end"]] = actions
        held = retained(sim, "pick", a, last)
        placed = retained(sim, "place", color, origins)
        total = bool(
            pushed
            and actual["place"]["success"]
            and pick.judge.metrics()["success"]
            and held
            and placed
        )
        if len(actions) != cfg["stage_ticks"]:
            raise ValueError("Incomplete final pickup")
        controls = np.stack(actions)
        np.savez_compressed(directory / (arm + "-pick.npz"), actions=controls)
        return dict(
            case,
            pick=pick.judge.metrics(),
            held=held,
            bowl=placed,
            chain=total,
            pick_actions_sha256=digest(controls),
            end_state=digest(sim.integration_state()),
        )
    finally:
        sim.env.close()


def chains(cfg, out, prior, checkpoint):
    pick_model = read(prior / "sequential/misses-pick.json")
    native = Native(checkpoint, PARENT_SHA)
    for i in range(cfg["layouts"]["test"]):
        for bank in cfg["banks"]:
            for color in COLORS:
                directory = score_dir(out, bank, i, color)
                cache = {}
                for arm in cfg["arms"]:
                    wait(directory / (arm + ".json"))
                    receipt = directory / (arm + "-final.json")
                    if receipt.exists():
                        continue
                    write(
                        receipt,
                        replay(
                            cfg,
                            out,
                            prior,
                            native,
                            pick_model,
                            bank,
                            i,
                            color,
                            arm,
                            cache,
                        ),
                    )
        publish(
            out,
            "verify",
            "running",
            "Replayed push and placement, then executed native pickup",
            round_id=5,
            done=i + 1,
            total=cfg["layouts"]["test"],
            unit="pairs of held-out layouts",
        )
    print("All chains complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("config", "out", "prior", "checkpoint"):
        p.add_argument(k, type=Path)
    p.add_argument("mode", choices=("a", "b", "chains"))
    a = p.parse_args()
    cfg = read(a.config)
    if a.mode == "chains":
        chains(cfg, a.out, a.prior, a.checkpoint)
    else:
        place_tests(cfg, a.out, a.prior, a.mode)
