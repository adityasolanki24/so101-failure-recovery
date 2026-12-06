"""Confirm all adapted Meta-World students against the released VLA on identical first exposures."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from run_tracker import publish
from transfer_metaworld import Smol, atomic, digest, image, rollout, scene


def run(protocol, out, assets, arms):
    cfg = json.loads(protocol.read_bytes())["metaworld"]
    seeds = range(*cfg["correction_followup"]["confirmation_range"])
    smol = Smol(assets) if "smolvla" in arms else None
    for task in cfg["tasks"]:
        folder = out / "matched" / task
        folder.mkdir(exist_ok=True, parents=True)
        for seed in seeds:
            path = folder / f"first-{seed}.npz"
            if not path.exists():
                env, obs = scene(task, seed)
                try:
                    np.savez_compressed(path, rgb=image(env), initial=digest(obs))
                finally:
                    env.close()
        for name in arms:
            if name == "frames":
                continue
            source = (
                out / "metaworld" / task
                if name in ("absolute", "expert", "smolvla")
                else out / "corrections" / task / name
            )
            dest = folder / name
            dest.mkdir(exist_ok=True)
            if name not in ("expert", "smolvla"):
                for file in ("model.json", "sensor.npz"):
                    shutil.copyfile(source / file, dest / file)
            path = dest / "scores.json"
            rows = json.loads(path.read_bytes()) if path.exists() else []
            for seed in list(seeds)[len(rows) :]:
                policy = (
                    name
                    if name in ("expert", "smolvla", "absolute")
                    else "rgb-landmark"
                )
                row = rollout(
                    task,
                    seed,
                    cfg["horizon"],
                    policy,
                    dest,
                    smol,
                    folder / f"first-{seed}.npz",
                )
                rows.append(dict(row, arm=name))
                atomic(path, rows)
            publish(
                out,
                "evaluate",
                "running",
                f"Shared-camera Meta-World: {task} {name}",
                round_id=5,
                successes=sum(r["success"] for r in rows),
                attempts=len(rows),
            )
            print(task, name, sum(r["success"] for r in rows), len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "out", "assets"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "arms",
        nargs="+",
        choices=(
            "frames",
            "before",
            "takeovers",
            "fresh",
            "absolute",
            "expert",
            "smolvla",
        ),
    )
    run(**vars(p.parse_args()))
