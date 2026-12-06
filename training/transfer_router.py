"""Choose between a frozen waypoint student and SmolVLA using disjoint calibration starts."""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
from metaworld.policies import ENV_POLICY_MAP
from transfer_metaworld import Smol, atomic, digest, image, rollout, scene


def run(args):
    cfg = json.loads(args.protocol.read_bytes())["full_metaworld"]
    seeds = range(
        cfg["routing_calibration_seeds"][0], cfg["routing_calibration_seeds"][1] + 1
    )
    smol = Smol(args.assets) if args.mode == "smolvla" else None
    for task in sorted(ENV_POLICY_MAP):
        part = args.out / "routing" / task
        part.mkdir(exist_ok=True, parents=True)
        source = args.out / "mt50" / task
        if args.mode == "frames":
            for seed in seeds:
                path = part / f"first-{seed}.npz"
                if path.exists():
                    continue
                env, obs = scene(task, seed)
                try:
                    with path.with_suffix(".part").open("wb") as f:
                        np.savez_compressed(f, initial=digest(obs), rgb=image(env))
                    path.with_suffix(".part").replace(path)
                finally:
                    env.close()
            continue
        if args.mode in ("rgb-landmark", "absolute"):
            while (
                not (source / "model.json").exists()
                and not (source / "unavailable.json").exists()
            ):
                time.sleep(3)
            if (source / "model.json").exists():
                for f in ("model.json", "sensor.npz"):
                    if not (part / f).exists():
                        staged = part / f".{args.mode}-{f}.tmp"
                        shutil.copyfile(source / f, staged)
                        staged.replace(part / f)
        path = part / (args.mode + ".json")
        rows = json.loads(path.read_bytes()) if path.exists() else []
        for seed in list(seeds)[len(rows) :]:
            first = part / f"first-{seed}.npz"
            if (
                args.mode in ("rgb-landmark", "absolute")
                and (source / "unavailable.json").exists()
            ):
                with np.load(first) as z:
                    row = {
                        "arm": args.mode,
                        "task": task,
                        "seed": seed,
                        "initial": str(z["initial"]),
                        "image": digest(z["rgb"]),
                        "ticks": 0,
                        "success": False,
                        "unavailable": True,
                    }
            else:
                row = rollout(task, seed, cfg["horizon"], args.mode, part, smol, first)
            rows.append(row)
            atomic(path, rows)
        print(task, args.mode, sum(r["success"] for r in rows), len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("protocol", "out", "assets"):
        p.add_argument(k, type=Path)
    p.add_argument("mode", choices=("frames", "rgb-landmark", "absolute", "smolvla"))
    run(p.parse_args())
