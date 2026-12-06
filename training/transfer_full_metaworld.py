"""Run all 50 Meta-World tasks with ten paired test seeds and an independent demonstration bank."""

import argparse
import json
from pathlib import Path

import numpy as np
from metaworld.policies import ENV_POLICY_MAP
from run_tracker import publish
from transfer_metaworld import Smol, atomic, digest, fit, image, rollout, scene


def run(args):
    cfg = json.loads(args.protocol.read_bytes())["full_metaworld"]
    tasks = sorted(ENV_POLICY_MAP)
    if len(tasks) != 50:
        raise ValueError("Expected all 50 official tasks")
    seeds = range(cfg["test_seeds"][0], cfg["test_seeds"][1] + 1)
    smol = Smol(args.assets) if args.mode == "smolvla" else None
    for t in tasks[args.shard :: args.shards]:
        part = args.out / "mt50" / t
        part.mkdir(exist_ok=True, parents=True)
        if args.mode == "frames":
            for seed in seeds:
                dest = part / f"first-{seed}.npz"
                if dest.exists():
                    continue
                env, obs = scene(t, seed)
                try:
                    with dest.with_suffix(".part").open("wb") as stream:
                        np.savez_compressed(stream, rgb=image(env), initial=digest(obs))
                    dest.with_suffix(".part").replace(dest)
                finally:
                    env.close()
            continue
        if (
            args.mode == "students"
            and not (part / "model.json").exists()
            and not (part / "unavailable.json").exists()
        ):
            try:
                fit(t, cfg, args.out / "mt50")
            except ValueError as exc:
                if not str(exc).startswith("Insufficient expert successes"):
                    raise
                atomic(
                    part / "unavailable.json",
                    {
                        "reason": str(exc),
                        "admitted_demos": len(list(part.glob("demo-*.npz"))),
                    },
                )
        arms = ("rgb-landmark", "absolute") if args.mode == "students" else (args.mode,)
        for arm in arms:
            path = part / (arm + ".json")
            rows = json.loads(path.read_bytes()) if path.exists() else []
            for seed in list(seeds)[len(rows) :]:
                first = part / f"first-{seed}.npz"
                if (
                    arm in ("rgb-landmark", "absolute")
                    and (part / "unavailable.json").exists()
                ):
                    with np.load(first) as z:
                        row = {
                            "task": t,
                            "seed": seed,
                            "arm": arm,
                            "initial": str(z["initial"]),
                            "image": digest(z["rgb"]),
                            "success": False,
                            "ticks": 0,
                            "unavailable": True,
                        }
                else:
                    row = rollout(t, seed, cfg["horizon"], arm, part, smol, first)
                rows.append(row)
                atomic(path, rows)
            score = sum(r["success"] for r in rows)
            publish(
                args.out,
                "evaluate",
                "running",
                f"Full Meta-World: {t} {arm}",
                round_id=5,
                successes=score,
                attempts=len(rows),
            )
            print(t, arm, score, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("protocol", "out", "assets"):
        p.add_argument(k, type=Path)
    p.add_argument("mode", choices=("frames", "students", "expert", "smolvla"))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    run(p.parse_args())
