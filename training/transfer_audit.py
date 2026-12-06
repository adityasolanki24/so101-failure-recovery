"""Audit aligned successes, native checkpoint identities and recorded Meta-World actions."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from transfer_metaworld import atomic, digest, scene


def read(p):
    return json.loads(p.read_bytes())


def paired(a, b, cluster):
    if a.keys() != b.keys():
        raise ValueError("Incomparable trials")
    diffs = defaultdict(list)
    wins = losses = 0
    for k in a:
        delta = int(a[k]["success"]) - int(b[k]["success"])
        diffs[cluster(k)].append(delta)
        wins += int(delta > 0)
        losses += int(delta < 0)
    d = np.array([np.mean(v) for v in diffs.values()])
    lo, hi = np.quantile(
        np.random.default_rng(1913).choice(d, (20000, len(d)), replace=True).mean(1),
        [0.025, 0.975],
    )
    return {
        "wins": wins,
        "losses": losses,
        "ties": len(a) - wins - losses,
        "difference": float(d.mean()),
        "cluster_bootstrap_95": [float(lo), float(hi)],
        "clusters": len(d),
    }


def replay(task, row, path):
    e, obs = scene(task, row["seed"])
    try:
        if digest(obs) != row["initial"]:
            raise ValueError("Physics reset mismatch")
        with np.load(path) as z:
            actions = z["actions"]
        if len(actions) != row["ticks"]:
            raise ValueError("Trace length mismatch")
        for i, a in enumerate(actions, 1):
            _, _, _, trunc, info = e.step(a)
            if (trunc or info["success"]) and i < len(actions):
                raise ValueError("Premature outcome")
        if bool(info["success"]) != row["success"]:
            raise ValueError("Meta-World replay failed")
    finally:
        e.close()


def meta(root, cfg, matched):
    scores = {}
    rows = {}
    audited = 0
    arms = (
        ("before", "takeovers", "fresh", "absolute", "expert", "smolvla")
        if matched
        else cfg["arms"]
    )
    for t in cfg["tasks"]:
        scores[t] = {}
        for a in arms:
            if matched:
                base = root / "calibrated/matched" / t / a
                fn = "scores.json"
            else:
                suite = root if a in ("smolvla", "expert") else root / "calibrated"
                base = suite / "metaworld" / t
                fn = a + ".json"
            cases = read(base / fn)
            first = (
                cfg["correction_followup"]["confirmation_range"][0]
                if matched
                else cfg["test_seeds"][0]
            )
            if [x["seed"] for x in cases] != list(range(first, first + 16)):
                raise ValueError("Incomplete seed set")
            for r in cases:
                key = (t, r["seed"])
                rows.setdefault(a, {})[key] = r
                policy = (
                    a
                    if a in ("smolvla", "expert", "absolute", "state-landmark")
                    else "rgb-landmark"
                )
                path = base / f"{policy}-{r['seed']}.npz"
                if not path.is_file():
                    raise ValueError(str(path))
                if r["seed"] in (first, first + 11):
                    replay(t, r, path)
                    audited += 1
            scores[t][a] = sum(r["success"] for r in cases)
    reference = rows[arms[0]]
    for k in reference:
        if len({rows[a][k]["initial"] for a in arms}) != 1:
            raise ValueError("Unmatched initial states")
        if matched and len({rows[a][k]["image"] for a in arms}) != 1:
            raise ValueError("Unmatched first cameras")
    pairs = {}
    for a in ("before", "takeovers", "fresh") if matched else ("rgb-landmark",):
        for b in (
            ("before", "fresh", "smolvla", "expert", "absolute")
            if matched
            else ("smolvla", "expert", "absolute", "state-landmark")
        ):
            if a == b:
                continue
            comp = paired(rows[a], rows[b], lambda k: k[0])
            comp["per_task"] = {}
            for t in cfg["tasks"]:
                aa = {k: v for k, v in rows[a].items() if k[0] == t}
                bb = {k: v for k, v in rows[b].items() if k[0] == t}
                record = paired(aa, bb, lambda k: k[1])
                n = record["wins"] + record["losses"]
                record["exact_two_sided_p"] = (
                    float(binomtest(record["wins"], n).pvalue) if n else 1.0
                )
                comp["per_task"][t] = record
            pairs[a + " vs " + b] = comp
    return {
        "counts": scores,
        "audited_replays": audited,
        "comparisons": pairs,
        "rows": {a: list(d.values()) for a, d in rows.items()},
    }


def so(root, cfg, three):
    arms = cfg["arms"]
    folder = root / ("three-stage" if three else "so101")
    results = {a: read(folder / (a + ".json")) for a in arms}
    n = 2 if three else 8
    keys = {(i, j) for i in range(cfg["layouts"]) for j in range(n)}
    order = {a: {(r["index"], r["case"]): r for r in rs} for a, rs in results.items()}
    if any(set(d) != keys or len(results[a]) != len(keys) for a, d in order.items()):
        raise ValueError("Unmatched SO-101 cases")
    for k in keys:
        if len({order[a][k]["start"] for a in arms}) != 1:
            raise ValueError("Unmatched SO-101 physics")
        if (
            three
            and len({json.dumps(order[a][k]["cameras"], sort_keys=True) for a in arms})
            != 1
        ):
            raise ValueError("Unmatched initial exposure")
        for a in arms:
            r = order[a][k]
            with np.load(folder / f"{a}-{k[0]}-{k[1]}.npz") as z:
                actions = z["actions"]
            if (
                actions.shape != (r["stage_ticks"][-1], 6)
                or not np.isfinite(actions).all()
            ):
                raise ValueError("Invalid actions")
            if len(r["stages"]) > 1 and r["stage_ticks"] != list(
                range(300, len(r["stages"]) * 300 + 1, 300)
            ):
                raise ValueError("Unequal subtask clock")
    counts = {}
    for a, g in results.items():
        counts[a] = {}
        for name in ["three"] if three else ["pick", "place", "push", "two"]:
            s = [
                r
                for r in g
                if (
                    "three"
                    if len(r["stages"]) == 3
                    else "two"
                    if len(r["stages"]) == 2
                    else r["stages"][0][0]
                )
                == name
            ]
            counts[a][name] = [sum(r["success"] for r in s), len(s)]
    comparisons = {}
    for a, b in (
        ("hybrid", "public"),
        ("misses", "parent"),
        ("misses", "uniform"),
        ("hybrid", "misses"),
    ):
        for num in (3,) if three else (1, 2):
            aa = {k: v for k, v in order[a].items() if len(v["stages"]) == num}
            bb = {k: v for k, v in order[b].items() if len(v["stages"]) == num}
            comparisons[f"{a} vs {b}, {num} stage"] = paired(aa, bb, lambda k: k[0])
    return {"counts": counts, "rows": results, "comparisons": comparisons}


def run(args):
    cfg = read(args.protocol)
    if args.section == "meta":
        result = {
            "initial": meta(args.out, cfg["metaworld"], False),
            "confirmation": meta(args.out, cfg["metaworld"], True),
            "lessons": {
                t: read(args.out / "calibrated/corrections" / t / "lessons.json")
                for t in cfg["metaworld"]["tasks"]
            },
        }
    else:
        result = {
            s: so(args.out, cfg["so101"], s == "long") for s in ("primary", "long")
        }
        for a in ("misses", "uniform"):
            receipt = read(args.out / (a + ".json"))
            if (
                hashlib.sha256((args.out / (a + ".pt")).read_bytes()).hexdigest()
                != receipt["sha256"]
            ):
                raise ValueError("Changed native weights")
            result[a] = receipt
    atomic(args.out / (args.section + "-audit.json"), result)
    print("Audit completed", args.section, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("protocol", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("section", choices=("meta", "so"))
    run(p.parse_args())
