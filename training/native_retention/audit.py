"""Re-execute recorded commands and apply the frozen learning and retention tests."""

import argparse
from pathlib import Path

import numpy as np
from continual_tasks import new_scene
from episodes import CFG, digest, judge, read, write
from run_tracker import publish


def paired(first, second):
    delta = first.astype(float) - second.astype(float)
    rng = np.random.default_rng(160801)
    # Layout index is paired across policies and tasks. Independently resample within bank.
    draws = np.stack([rng.integers(0, len(a), size=(20000, len(a))) for a in delta])
    samples = np.stack([x[d].mean(1) for x, d in zip(delta, draws, strict=True)]).mean(
        0
    )
    return {
        "by_bank": delta.mean(1).tolist(),
        "difference": float(delta.mean()),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "lower95": float(np.quantile(samples, 0.05)),
        "wins": int((delta > 0).sum()),
        "losses": int((delta < 0).sum()),
    }


def replay(path, placement_diagnostics=None):
    r = read(path)
    with np.load(path.with_suffix(".npz")) as z:
        a = z["actions"]
    sim = new_scene(r["layout"])
    try:
        if (
            digest(a) != r["actions_sha256"]
            or digest(sim.integration_state()) != r["start"]
        ):
            raise ValueError(f"Different replay input: {path}")
        score = judge(sim, r["task"])
        for cmd in a:
            sim.step(cmd, score)
        if r["task"] == "pick":
            stats = {
                "success": score.reason == "lifted_and_held",
                "reason": score.reason or "timeout",
                "lift_m": score.max_lift_m,
                "hold_s": score.longest_hold_s,
            }
        else:
            stats = score.metrics()
        if (
            stats != r["metrics"]
            or digest(sim.integration_state()) != r["end"]
            or len(a) != r["ticks"]
        ):
            raise ValueError(f"Different physical outcome: {path}")
        if r["task"] == "place" and placement_diagnostics is not None:
            xy = sim.object_pos("red_block")[:2]
            placement_diagnostics.append(
                {
                    "bank": r["bank"],
                    "arm": r["arm"],
                    "index": r["index"],
                    "bilateral_lift": score.bilateral_lift,
                    "final_bowl_distance_mm": float(
                        1000 * np.linalg.norm(xy - sim.layout["bowl_xy"])
                    ),
                }
            )
    finally:
        sim.env.close()
    return r


def main(out):
    publish(
        out,
        "verify",
        "running",
        "Replaying all held-out joint-command traces in physics",
        round_id=4,
        done=0,
        total=576,
        unit="held-out trials",
    )
    arms = ("parent", "misses", "fresh")
    tasks = ("pick", "place", "place_on_pick")
    data = {
        (a, t): np.zeros((2, CFG["test_layouts"]), dtype=bool)
        for a in arms
        for t in tasks
    }
    rows, scans, fits = [], {}, {}
    placement_diagnostics = []
    training_seeds, test_seeds = set(), set()
    for b, bank in enumerate(CFG["banks"]):
        acquisition = [
            read(p) for p in sorted((out / "acquisition" / bank).glob("*.json"))
        ]
        missed = {
            r["layout"]["id"]: r for r in acquisition if not r["metrics"]["success"]
        }
        scans[bank] = {"attempted": len(acquisition), "misses": len(missed)}
        training_seeds.update(r["layout"]["seed"] for r in acquisition)
        for p in (out / "anchors" / bank).glob("*.json"):
            training_seeds.add(read(p)["layout"]["seed"])
        fits[bank] = {}
        for arm in arms[1:]:
            fit = read(out / "models" / bank / (arm + ".json"))
            if len(set(fit["lessons"])) != CFG["training_examples"]:
                raise ValueError("Unequal verified teaching budget")
            for p in (out / "teaching" / bank / arm).glob("*.json"):
                training_seeds.add(read(p)["layout"]["seed"])
            for name in fit["lessons"]:
                demo = read(out / "teaching" / bank / arm / (name + ".json"))
                if not demo["verified"] or (
                    arm == "misses" and missed[int(name)]["start"] != demo["start"]
                ):
                    raise ValueError("Invalid placement lesson")
            fits[bank][arm] = fit
        for i in range(CFG["test_layouts"]):
            group = []
            for arm in arms:
                for task in tasks:
                    r = replay(
                        out / "test" / bank / str(i) / f"{arm}-{task}.json",
                        placement_diagnostics,
                    )
                    if (r["arm"], r["task"], r["index"], r["bank"]) != (
                        arm,
                        task,
                        i,
                        bank,
                    ):
                        raise ValueError("Mismatched test assignment")
                    group.append(r)
                    data[arm, task][b, i] = r["metrics"]["success"]
            if (
                len(
                    {
                        (
                            r["start"],
                            tuple(r["queries"][0]["images"]),
                            r["layout"]["seed"],
                        )
                        for r in group
                    }
                )
                != 1
            ):
                raise ValueError("Unpaired initial scene or cameras")
            seed = group[0]["layout"]["seed"]
            if seed in test_seeds:
                raise ValueError("Duplicate held-out layout")
            test_seeds.add(seed)
            rows.extend(group)
            if (i + 1) % 4 == 0:
                publish(
                    out,
                    "verify",
                    "running",
                    "Verified terminal state and both camera-matched inputs",
                    round_id=4,
                    done=len(rows),
                    total=576,
                    unit="held-out trials",
                )
    if training_seeds & test_seeds or len(rows) != len(arms) * len(tasks) * len(
        test_seeds
    ):
        raise ValueError("Train/test overlap or incomplete evaluation")
    counts = {a: {t: data[a, t].sum(1).tolist() for t in tasks} for a in arms}
    comparisons = {}
    for a, b in (("misses", "parent"), ("fresh", "parent"), ("misses", "fresh")):
        comparisons[a + "-" + b] = {t: paired(data[a, t], data[b, t]) for t in tasks}
    decision = {}
    for arm in arms[1:]:
        d = comparisons[arm + "-parent"]
        adds = min(d["place"]["by_bank"]) > 0 and d["place"]["ci95"][0] > 0
        retains = min(d["pick"]["by_bank"]) >= -0.1 and d["pick"]["lower95"] > -0.1
        decision[arm] = {
            "adds_placement": adds,
            "retains_pick": retains,
            "passes": adds and retains,
        }
    selection = comparisons["misses-fresh"]["place"]
    selection_wins = min(selection["by_bank"]) > 0 and selection["ci95"][0] > 0
    revisit = {}
    for bank in CFG["banks"]:
        revisit[bank] = {}
        for branch in arms[1:]:
            counts_at_home = {}
            for arm in ("parent", branch):
                paths = sorted(
                    (out / "revisit" / bank / branch).glob("*/" + arm + ".json")
                )
                if len(paths) != CFG["training_examples"]:
                    raise ValueError("Incomplete training-home diagnostic")
                counts_at_home[arm] = sum(
                    replay(path)["metrics"]["success"] for path in paths
                )
            revisit[bank][branch] = counts_at_home
    report = {
        "protocol": CFG,
        "reference": read(out / "reference.json"),
        "counts": counts,
        "paired": comparisons,
        "instruction_effect": {
            a: paired(data[a, "place"], data[a, "place_on_pick"]) for a in arms
        },
        "training": fits,
        "acquisition": scans,
        "training_home_placement": revisit,
        "placement_replay_diagnostics": placement_diagnostics,
        "decision": decision,
        "selection_wins": selection_wins,
        "verified_trials": len(rows),
        "rows": rows,
    }
    write(out / "scorecard.json", report)
    publish(
        out,
        "decision",
        "complete",
        "Scored placement learning and pick retention",
        round_id=4,
        run_finished=True,
        verified_trials=len(rows),
        decision=decision,
        selection_wins=selection_wins,
    )
    print(counts, decision, selection_wins, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    main(p.parse_args().out)
