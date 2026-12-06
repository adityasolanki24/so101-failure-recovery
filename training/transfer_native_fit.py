"""Fit the six native GR00T motor outputs to replay-verified old lessons and spatial contrasts."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from continual_tasks import TaskScore, instruction, new_scene
from native_decoder_fit import encode
from native_pair_data import window
from native_pair_model import PARENT_SHA, load_parent
from run_tracker import publish

from so101_recovery.volo.learned_client import CAMERAS, to_model_units


def examples(prior, label):
    folder = prior / "lessons"
    lesson = json.loads((folder / (label + ".json")).read_bytes())
    if not lesson["verified"]:
        raise ValueError("Unverified teacher episode")
    with np.load(folder / (label + ".npz")) as data:
        actions = data["actions"]
    if lesson["snapshot"]:
        path = prior / "native" / lesson["snapshot"].replace("-prefix.npz", ".npz")
        with np.load(path) as data:
            actions = np.concatenate([data["actions"][:40], actions])
    sim = new_scene(lesson["geometry"])
    task, color = lesson["task"], lesson["color"]
    judge = TaskScore(sim, task, color)
    prompt = instruction(task, color)
    try:
        for t, action in enumerate(actions):
            if t % 20 == 0:
                obs = sim.observation()
                stop = min(t + 40, len(actions))
                target = actions[np.minimum(np.arange(t, t + 40), stop - 1)]
                yield (
                    (lesson["layout"], t, stop - t),
                    window(
                        to_model_units(obs["observation.state"]),
                        [obs[k] for k in CAMERAS],
                        prompt,
                        to_model_units(target),
                    ),
                )
            sim.step(action, judge)
        if not judge.metrics()["success"]:
            raise ValueError("Archived lesson fails from home: " + label)
    finally:
        sim.env.close()


def solve(rows, alpha):
    x = torch.cat([r["x"] for r in rows]).double()
    y = torch.cat([r["target"] - r["base"] for r in rows]).double()
    xm, ym = x.mean(0), y.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(0.025)
    xx, yy = (x - xm) / scale, y - ym
    groups = {}
    for r in rows:
        groups.setdefault((r["task"], r["tick"]), []).append(r)
    dx, dy = [], []
    for group in groups.values():
        for a, b in itertools.pairwise(group):
            if a["color"] == b["color"]:
                continue
            n = min(len(a["x"]), len(b["x"]))
            dx.append((a["x"][:n].double() - b["x"][:n].double()) / scale)
            dy.append(
                (
                    a["target"][:n] - a["base"][:n] - b["target"][:n] + b["base"][:n]
                ).double()
            )
    if not dx:
        raise ValueError("No paired color contrasts")
    dx, dy = torch.cat(dx), torch.cat(dy)
    gram = xx.T @ xx + 0.5 * len(xx) / len(dx) * (dx.T @ dx)
    gram.diagonal().add_(len(x) * alpha)
    w = (
        torch.linalg.solve(gram, xx.T @ yy + 0.5 * len(xx) / len(dx) * (dx.T @ dy))
        / scale[:, None]
    )
    return w.float(), (ym - xm @ w).float(), len(dx)


def run(prior, checkpoint, out):
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(3)
    policy, pre, _ = load_parent(checkpoint)
    for arm in ("misses", "uniform"):
        banks = []
        for src in ("sequential", "sequential-repeat"):
            rows = []
            stages = json.loads((prior / src / "stages.json").read_bytes())
            for stage in stages:
                for label in stage["lessons"][arm]:
                    meta = json.loads(
                        (prior / "lessons" / (label + ".json")).read_bytes()
                    )
                    cache = out / "features" / (label + ".pt")
                    cache.parent.mkdir(exist_ok=True)
                    if not cache.is_file():
                        batch = encode(policy, pre, examples(prior, label))
                        pending = cache.with_suffix(".part")
                        torch.save(batch, pending)
                        pending.replace(cache)
                    for r in torch.load(cache, weights_only=True):
                        rows.append(
                            dict(r, task=meta["task"], color=meta["color"], label=label)
                        )
            banks.append(rows)
            publish(
                out,
                "verify",
                "complete",
                f"Verified native training windows: {src} {arm}",
                round_id=1,
                windows=len(rows),
                episodes=len({r["label"] for r in rows}),
            )
        scores = {}
        for alpha in (0.0001, 0.001, 0.01, 0.1, 1.0):
            w, b, _ = solve(banks[0], alpha)
            loss = torch.cat(
                [r["base"] + r["x"].float() @ w + b - r["target"] for r in banks[1]]
            )
            scores[alpha] = float(loss.square().mean())
        alpha = min(scores, key=scores.get)
        rows = list(itertools.chain.from_iterable(banks))
        w, b, count = solve(rows, alpha)
        robots = {r["robot"] for r in rows}
        if len(robots) != 1:
            raise ValueError("More than one embodiment")
        path = out / (arm + ".pt")
        torch.save(
            {
                "parent": PARENT_SHA,
                "robot": robots.pop(),
                "inference_steps": 1,
                "weight": w,
                "bias": b,
            },
            path,
        )
        receipt = {
            "parent": PARENT_SHA,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "learned_parameters": w.numel() + b.numel(),
            "change_l2": float(torch.cat([w.flatten(), b]).norm()),
            "alpha": alpha,
            "validation_mse": scores,
            "parent_validation_mse": float(
                torch.cat([r["base"] - r["target"] for r in banks[1]]).square().mean()
            ),
            "fitted_episodes": len({r["label"] for r in rows}),
            "fitted_windows": len(rows),
            "fitted_action_targets": sum(len(r["x"]) for r in rows),
            "contrast_targets": count,
        }
        path.with_suffix(".json").write_text(json.dumps(receipt, indent=2))
        publish(
            out,
            "train",
            "complete",
            "Updated GR00T motor output weights: " + arm,
            round_id=1,
            **receipt,
        )
        print(arm, receipt, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("prior", "checkpoint", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
