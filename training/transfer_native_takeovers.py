"""Separate teacher actions from failed prefixes and test native weights from identical handoff states."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from continual_tasks import COLORS, TASKS, TaskScore, geometry, instruction, new_scene
from landmark_policy import execute
from native_decoder_fit import apply, select_state
from native_pair_model import PARENT_SHA
from run_tracker import publish
from transfer_native_fit import fit_banks
from transfer_so101 import CAMERAS, Monitor, Native


def fit(prior, out, prefix):
    banks = []
    for group in ("sequential", "sequential-repeat"):
        rows = []
        for stage in json.loads((prior / group / "stages.json").read_bytes()):
            for label in stage["lessons"]["misses"]:
                meta = json.loads((prior / "lessons" / (label + ".json")).read_bytes())
                if not meta["verified"] or not meta["snapshot"]:
                    raise ValueError("Expected a verified native takeover")
                for row in torch.load(
                    out / "features" / (label + ".pt"), weights_only=True
                ):
                    if row["tick"] >= prefix:
                        rows.append(
                            dict(
                                row, task=meta["task"], color=meta["color"], label=label
                            )
                        )
        banks.append(rows)
    fit_banks(banks, "suffix", out)


def hash_array(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def shared_prefix(native, layout, task, color, folder, key, prefix):
    path = folder / (key + "-start.npz")
    if not path.is_file():
        sim = new_scene(layout)
        try:
            native.model.reset()
            prompt = instruction(task, color)
            actions = native.act(sim.observation(), prompt)
            if len(actions) != prefix:
                raise ValueError("Unexpected native prefix length")
            observer = Monitor(TaskScore(sim, task, color), False)
            for a in actions:
                sim.step(a, observer)
            obs = sim.observation()
            np.savez_compressed(
                path,
                prefix=actions,
                state=sim.integration_state(),
                **{c: obs[c] for c in CAMERAS},
            )
        finally:
            sim.env.close()
    with np.load(path) as z:
        return z["prefix"], z["state"], {c: z[c] for c in CAMERAS}


def trial(native, head, task, color, arm, layout, start, deadline):
    actions, state, cameras = start
    commands = []
    sim = new_scene(layout)
    prompt = instruction(task, color)
    try:
        judge = TaskScore(sim, task, color)
        observer = Monitor(judge, False)
        for a in actions:
            sim.step(a, observer)
            commands.append(sim.env.data.ctrl.copy())
        if not np.array_equal(sim.integration_state(), state):
            raise ValueError("Takeover states differ")
        observer.allow_stop = True
        native.model.reset()
        if arm == "hybrid":
            execute(head, prompt, sim, observer, deadline, commands)
        else:
            while sim.ticks < deadline and not observer.reason:
                obs = sim.observation()
                if sim.ticks == len(actions):
                    obs.update(cameras)
                for a in native.act(obs, prompt):
                    sim.step(a, observer)
                    commands.append(sim.env.data.ctrl.copy())
                    if observer.reason or sim.ticks >= deadline:
                        break
        result = judge.metrics()
    finally:
        sim.env.close()
    sim = new_scene(layout)
    try:
        judge = TaskScore(sim, task, color)
        observer = Monitor(judge, False)
        for a in commands:
            sim.step(a, observer)
        if judge.metrics() != result:
            raise ValueError("Takeover commands failed independent replay")
    finally:
        sim.env.close()
    return commands, result


def evaluate(prior, out, protocol, native, original=None):
    plan = json.loads(protocol.read_bytes())
    cfg = plan["native_takeover_control"]
    if not (out / "suffix.pt").is_file():
        fit(prior, out, cfg["prefix"])
    packs = {
        a: torch.load(out / (a + ".pt"), weights_only=True)
        for a in ("misses", "suffix")
    }
    robot = packs["suffix"]["robot"]
    layer = select_state(native.model)
    if original is None:
        original = (
            layer.W[robot, :, :6].detach().clone(),
            layer.b[robot, :6].detach().clone(),
        )
    parent = dict(
        packs["suffix"],
        weight=torch.zeros_like(original[0]),
        bias=torch.zeros_like(original[1]),
    )
    folder = out / "native-takeover"
    folder.mkdir(exist_ok=True)
    rows = []
    for i in range(cfg["layouts"]):
        layout = geometry(plan["study"] + cfg["split"], i)
        for task in TASKS:
            head = json.loads(
                (prior / "sequential" / f"misses-{task}.json").read_bytes()
            )
            for color in COLORS:
                key = f"{i}-{task}-{color}"
                apply(native.model, parent, original)
                native.head.num_inference_timesteps = native.steps
                start = shared_prefix(
                    native, layout, task, color, folder, key, cfg["prefix"]
                )
                for arm in cfg["arms"]:
                    receipt = folder / (key + "-" + arm + ".json")
                    if receipt.is_file():
                        rows.append(json.loads(receipt.read_bytes()))
                        continue
                    apply(native.model, packs.get(arm, parent), original)
                    commands, metrics = trial(
                        native,
                        head,
                        task,
                        color,
                        arm,
                        layout,
                        start,
                        plan["so101"]["phase_ticks"],
                    )
                    np.savez_compressed(
                        receipt.with_suffix(".npz"), actions=np.stack(commands)
                    )
                    row = dict(
                        layout=layout["id"],
                        task=task,
                        color=color,
                        arm=arm,
                        prefix=hash_array(start[0]),
                        handoff=hash_array(start[1]),
                        cameras=[hash_array(start[2][c]) for c in CAMERAS],
                        **metrics,
                    )
                    receipt.write_text(json.dumps(row))
                    rows.append(row)
        publish(
            out,
            "evaluate",
            "running",
            "Native action after identical 40-command histories",
            round_id=4,
            done=i + 1,
            total=cfg["layouts"],
            unit="new layouts",
        )
    counts = {a: sum(r["success"] for r in rows if r["arm"] == a) for a in cfg["arms"]}
    for i in range(0, len(rows), len(cfg["arms"])):
        group = rows[i : i + len(cfg["arms"])]
        if {r["arm"] for r in group} != set(cfg["arms"]) or len(
            {(r["handoff"], tuple(r["cameras"]), r["prefix"]) for r in group}
        ) != 1:
            raise ValueError("Bad paired trial")
    receipt = json.loads((out / "suffix.json").read_bytes())
    if (
        receipt["sha256"]
        != hashlib.sha256((out / "suffix.pt").read_bytes()).hexdigest()
    ):
        raise ValueError("Changed correction-only weights")
    (out / "takeover-audit.json").write_text(
        json.dumps(
            {
                "counts": counts,
                "rows": rows,
                "suffix": receipt,
                "audited_replays": len(rows),
            }
        )
    )
    print("Native matched handoffs", counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("prior", "checkpoint", "out", "protocol"):
        p.add_argument(k, type=Path)
    p.add_argument("--fit-only", action="store_true")
    args = p.parse_args()
    if args.fit_only:
        fit(
            args.prior,
            args.out,
            json.loads(args.protocol.read_bytes())["native_takeover_control"]["prefix"],
        )
    else:
        evaluate(
            args.prior, args.out, args.protocol, Native(args.checkpoint, PARENT_SHA)
        )
