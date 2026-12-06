"""Test whether verified teacher recoveries improve the external-benchmark student over fresh labels."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from metaworld.policies import ENV_POLICY_MAP
from run_tracker import publish
from transfer_metaworld import (
    PHASES,
    atomic,
    experts,
    feature,
    fit_examples,
    image,
    rollout,
    scene,
)


def encode_demo(path, seed):
    with np.load(path) as z:
        m = z["motor_targets"]
        phases = np.rint(np.linspace(0, len(m) - 1, PHASES)).astype(int)
        return {
            "seed": seed,
            "n": len(m),
            "target": z["target"],
            "post": m[phases],
            "f": feature(z["rgb"]),
        }


def takeover(task, seed, prefix, horizon):
    env, obs = scene(task, seed)
    ref = obs[4:7].copy()
    rgb = image(env)
    expert = ENV_POLICY_MAP[task]()
    actions, moves = [], []
    try:
        for t in range(horizon):
            a = prefix[t] if t < len(prefix) else np.clip(expert.get_action(obs), -1, 1)
            obs, _, _, trunc, info = env.step(a)
            actions.append(a.copy())
            moves.append([*env.data.mocap_pos[0], float(a[3]), 1.0])
            if info["success"] or trunc:
                break
        return {
            "target": ref,
            "rgb": rgb,
            "actions": np.stack(actions),
            "moves": np.stack(moves),
            "success": bool(info["success"]),
        }
    finally:
        env.close()


def save_verified(task, seed, ep, folder):
    env, _ = scene(task, seed)
    try:
        for a in ep["actions"]:
            _, _, _, _, info = env.step(a)
        if not info["success"]:
            raise ValueError("Expert success failed independent physical replay")
    finally:
        env.close()
    path = folder / f"demo-{seed}.npz"
    np.savez_compressed(
        path,
        actions=ep["actions"],
        motor_targets=ep["moves"],
        target=ep["target"],
        rgb=ep["rgb"],
    )
    return encode_demo(path, seed)


def run(protocol, out):
    cfg = json.loads(protocol.read_bytes())["metaworld"]
    extra = cfg["correction_followup"]
    for task in cfg["tasks"]:
        orig = out / "metaworld" / task
        new = out / "corrections" / task
        for name in ("before", "takeovers", "fresh"):
            (new / name).mkdir(parents=True, exist_ok=True)
        for name in ("model.json", "sensor.npz"):
            shutil.copyfile(orig / name, new / "before" / name)
        model = json.loads((orig / "model.json").read_bytes())
        old = [encode_demo(orig / f"demo-{s}.npz", s) for s in model["seeds"]]
        selected = []
        attempted = []
        for seed in range(*extra["acquisition_range"]):
            row = rollout(task, seed, cfg["horizon"], "rgb-landmark", new / "before")
            if row["success"]:
                continue
            with np.load(new / "before" / f"rgb-landmark-{seed}.npz") as z:
                prefix = z["actions"][: min(75, max(1, model["steps"] // 2))]
            ep = takeover(task, seed, prefix, cfg["horizon"])
            attempted.append(
                {"seed": seed, "takeover_tick": len(prefix), "verified": ep["success"]}
            )
            if ep["success"]:
                selected.append(save_verified(task, seed, ep, new / "takeovers"))
            if len(selected) >= extra["max_added"]:
                break
        fresh = []
        for seed in range(*extra["fresh_range"]):
            if len(fresh) == len(selected):
                break
            ep = experts(task, seed, cfg["horizon"], save_image=True)
            if ep["success"]:
                fresh.append(save_verified(task, seed, ep, new / "fresh"))
        if len(fresh) != len(selected):
            raise ValueError("Unmatched teaching budget")
        for arm, examples in (("takeovers", selected), ("fresh", fresh)):
            fit_examples(old + examples, new / arm)
        atomic(
            new / "lessons.json",
            {
                "task": task,
                "attempts": attempted,
                "old": model["seeds"],
                "takeovers": [r["seed"] for r in selected],
                "fresh": [r["seed"] for r in fresh],
            },
        )
        publish(
            out,
            "train",
            "complete",
            "Meta-World correction and matched fresh fit: " + task,
            round_id=3,
            added_per_arm=len(fresh),
        )
        for arm in ("before", "takeovers", "fresh"):
            rows = []
            for seed in range(*extra["confirmation_range"]):
                rows.append(
                    rollout(task, seed, cfg["horizon"], "rgb-landmark", new / arm)
                )
            atomic(new / (arm + ".json"), rows)
            print(task, arm, len(fresh), sum(r["success"] for r in rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("protocol", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.protocol, a.out)
