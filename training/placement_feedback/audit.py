"""Audit matched curricula, held-out traces, independent replicates and the fixed decision rule."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from contexts import files, layout, read
from controller import digest, opening_ticks
from landmark_experiment import write
from run_tracker import publish
from train import wait


def compare(rows, first, second, metric):
    paired = {}
    for r in rows:
        paired.setdefault((r["bank"], r["index"], r["color"]), {})[r["arm"]] = r
    delta = {
        k: int(v[first][metric]) - int(v[second][metric]) for k, v in paired.items()
    }
    by_bank = {}
    samples = []
    rng = np.random.default_rng(24711)
    for bank in sorted({k[0] for k in delta}):
        groups = {}
        for (b, i, c), v in delta.items():
            if b == bank:
                groups.setdefault(i, []).append(v)
        means = np.array([np.mean(x) for x in groups.values()])
        boot = rng.choice(means, (20000, len(means)), replace=True).mean(1)
        samples.append(boot)
        by_bank[bank] = {
            "difference": float(means.mean()),
            "interval": np.quantile(boot, [0.025, 0.975]).tolist(),
        }
    return {
        "wins": sum(x > 0 for x in delta.values()),
        "losses": sum(x < 0 for x in delta.values()),
        "difference": float(np.mean(list(delta.values()))),
        "by_bank": by_bank,
        "interval": np.quantile(np.mean(samples, axis=0), [0.025, 0.975]).tolist(),
    }


def audit(cfg, out):
    rows = []
    train = {}
    seeds = set()
    counts = {}
    for bank in cfg["banks"]:
        replay_path = out / f"pick-replay-{bank}.json"
        wait(replay_path)
        expected = cfg["layouts"]["test"] * len(cfg["colors"]) * len(cfg["arms"])
        if read(replay_path)["verified"] != expected:
            raise ValueError("Incomplete independent pickup replay")
        frozen = read(out / "models" / bank / "frozen.json")
        for split in cfg["layouts"]:
            for i in range(cfg["layouts"][split]):
                seed = layout(cfg, bank, split, i)["id"]
                if seed in seeds:
                    raise ValueError("Overlapping layouts")
                seeds.add(seed)
        groups = frozen["added"]
        if sorted(x[1] for x in groups["corrections"]) != sorted(
            x[1] for x in groups["fresh"]
        ):
            raise ValueError("Unequal teaching budget")
        scans = {(r["index"], r["color"]): r for r in frozen["scans"]}
        for i, color in groups["corrections"]:
            source = scans[(i, color)]
            lesson = read(out / "teaching" / bank / "misses" / f"{i}-{color}.json")
            if (
                source["primary"]
                or not source["push"]
                or not lesson["verified"]
                or source["handoff"] != lesson["handoff"]
            ):
                raise ValueError("Unverified or mismatched correction")
        for branch, items in {"base": frozen["base"], "fresh": groups["fresh"]}.items():
            for i, color in items:
                if not read(out / "teaching" / bank / branch / f"{i}-{color}.json")[
                    "verified"
                ]:
                    raise ValueError("Unverified ordinary demonstration")
        for arm, h in frozen["weights"].items():
            if (
                hashlib.sha256(
                    (out / "models" / bank / (arm + ".json")).read_bytes()
                ).hexdigest()
                != h
            ):
                raise ValueError("Changed test model")
        train[bank] = {
            "base": len(frozen["base"]),
            "added_per_arm": len(groups["fresh"]),
            "screened": len(scans),
            "failed_after_push": sum(
                r["push"] and not r["primary"] for r in scans.values()
            ),
            "weights": frozen["weights"],
        }
        counts[bank] = {}
        for i in range(cfg["layouts"]["test"]):
            for color in cfg["colors"]:
                destination = out / "test" / bank / f"{i}-{color}"
                group = []
                for arm in cfg["arms"]:
                    r = read(destination / (arm + "-final.json"))
                    if (r["bank"], r["index"], r["color"], r["arm"], r["split"]) != (
                        bank,
                        i,
                        color,
                        arm,
                        "test",
                    ):
                        raise ValueError("Unpaired case")
                    with (
                        np.load(destination / (arm + ".npz")) as z,
                        np.load(destination / (arm + "-pick.npz")) as last,
                        np.load(files(out, bank, "test", i, color)) as start,
                    ):
                        acts = z["actions"]
                        opening = opening_ticks(cfg, arm)
                        if (
                            any(
                                a.shape != (cfg["stage_ticks"], 6)
                                or not np.isfinite(a).all()
                                for a in (acts, last["actions"], start["push"])
                            )
                            or not np.array_equal(
                                acts[:opening], start["place"][:opening]
                            )
                            or digest(last["actions"]) != r["pick_actions_sha256"]
                        ):
                            raise ValueError("Invalid archived actions")
                    rows.append(r)
                    group.append(r)
                if (
                    len(
                        {
                            r["handoff"]
                            for r in group
                            if opening_ticks(cfg, r["arm"]) == 0
                        }
                    )
                    != 1
                ):
                    raise ValueError("Unequal physical handoffs")
        for arm in cfg["arms"]:
            sub = [r for r in rows if r["bank"] == bank and r["arm"] == arm]
            counts[bank][arm] = {
                "primary": sum(r["primary"] for r in sub),
                "placement_gate": sum(r["place"]["success"] for r in sub),
                "chain": sum(r["chain"] for r in sub),
                "n": len(sub),
                "interference": sum(
                    r["place"]["reason"] == "moved another block" for r in sub
                ),
                "new_images": sum(r["camera"].get("images", 0) for r in sub),
                "updates_over_1mm": sum(r["camera"].get("over_1mm", 0) for r in sub),
            }
    pairs = {}
    for a, b in [
        ("corrections", "fresh"),
        ("corrections", "base"),
        ("fresh", "base"),
        ("corrections", "corrections-once"),
        ("fresh", "fresh-once"),
        ("base", "base-once"),
        ("base", "legacy"),
        ("base", "base-six"),
        ("legacy-immediate", "legacy"),
    ]:
        pairs[a + " vs " + b] = {
            k: compare(rows, a, b, k) for k in ("primary", "chain")
        }
    primary = pairs["corrections vs fresh"]["primary"]
    passed = (
        all(c["difference"] > 0 for c in primary["by_bank"].values())
        and primary["interval"][0] > 0
    )
    report = {
        "protocol": cfg,
        "counts": counts,
        "teaching": train,
        "paired": pairs,
        "passed": bool(passed),
        "rows": rows,
    }
    write(out / "scorecard.json", report)
    publish(
        out,
        "decision",
        "complete",
        "Paired decision on failure-targeted teaching",
        round_id=5,
        run_finished=True,
        passed=bool(passed),
        paired_wins=primary["wins"],
        paired_losses=primary["losses"],
        verified_chains=len(rows),
    )
    print(
        json.dumps(
            {
                "teaching": train,
                "counts": counts,
                "primary": primary,
                "passed": bool(passed),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("config", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    audit(read(a.config), a.out)
