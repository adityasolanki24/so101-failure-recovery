"""Test all five wall variants with the fitted policy from the corresponding wall-free task."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
from metaworld.policies import ENV_POLICY_MAP
from run_tracker import publish
from transfer_audit import paired, replay
from transfer_metaworld import Smol, atomic, digest, image, rollout, scene


def run(protocol, out, assets):
    plan = json.loads(protocol.read_bytes())
    cfg = plan["unseen_wall_variants"]
    horizon = plan["full_metaworld"]["horizon"]
    targets = sorted(t for t in ENV_POLICY_MAP if t.endswith("-wall-v3"))
    seeds = list(range(cfg["test_seeds"][0], cfg["test_seeds"][1] + 1))
    smol = Smol(assets)
    results = {arm: {} for arm in cfg["arms"]}
    counts, identities = {}, {}
    for i, task in enumerate(targets):
        source = task.replace("-wall-v3", "-v3")
        if source not in ENV_POLICY_MAP:
            raise ValueError("Missing wall-free source for " + task)
        folder = out / "unseen-variants" / task
        folder.mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            frame = folder / f"first-{seed}.npz"
            if not frame.exists():
                env, obs = scene(task, seed)
                try:
                    np.savez_compressed(frame, rgb=image(env), initial=digest(obs))
                finally:
                    env.close()
        counts[task] = {}
        identities[task] = {}
        for arm in cfg["arms"]:
            base = folder / arm
            base.mkdir(exist_ok=True)
            policy = arm
            if arm in ("source-only", "target-trained"):
                policy = "rgb-landmark"
                trained_on = source if arm == "source-only" else task
                lesson = out / "mt50" / trained_on
                while not (lesson / "model.json").exists():
                    if (lesson / "unavailable.json").exists():
                        raise ValueError("No published source policy for " + trained_on)
                    time.sleep(4)
                files = {}
                for name in ("sensor.npz", "model.json"):
                    shutil.copyfile(lesson / name, base / name)
                    files[name] = hashlib.sha256((base / name).read_bytes()).hexdigest()
                identities[task][arm] = {"trained_on": trained_on, "files": files}
            receipt = base / "scores.json"
            rows = json.loads(receipt.read_bytes()) if receipt.exists() else []
            for seed in seeds[len(rows) :]:
                row = rollout(
                    task,
                    seed,
                    horizon,
                    policy,
                    base,
                    smol,
                    folder / f"first-{seed}.npz",
                )
                rows.append(dict(row, arm=arm))
                atomic(receipt, rows)
            if [r["seed"] for r in rows] != seeds:
                raise ValueError("Unexpected seed order")
            counts[task][arm] = sum(r["success"] for r in rows)
            for r in rows:
                results[arm][(task, r["seed"])] = r
                with np.load(folder / f"first-{r['seed']}.npz") as f:
                    if (digest(f["rgb"]), str(f["initial"])) != (
                        r["image"],
                        r["initial"],
                    ):
                        raise ValueError("Different initial observation")
                if r["seed"] == seeds[i % len(seeds)]:
                    replay(task, r, base / f"{policy}-{r['seed']}.npz")
        publish(
            out,
            "evaluate",
            "running",
            "Unseen wall variant: " + task,
            round_id=5,
            **counts[task],
        )
        print(task, counts[task], flush=True)
    summary = {
        "counts": counts,
        "identities": identities,
        "comparisons": {
            arm: paired(results["source-only"], results[arm], lambda k: k[0])
            for arm in cfg["arms"][1:]
        },
        "rows": {arm: list(rows.values()) for arm, rows in results.items()},
        "audited_replays": len(targets) * len(cfg["arms"]),
    }
    atomic(out / "variants-audit.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("protocol", "out", "assets"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
