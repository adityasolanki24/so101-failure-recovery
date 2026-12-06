"""Audit paired controls and summarize success using physical layouts as the sampling unit."""

import argparse
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from continual_tasks import TASKS, TaskScore, geometry, new_scene
from run_tracker import publish


def read(path):
    return json.loads(path.read_bytes())


def audit_native(args):
    folder, record, domain = args
    sim = new_scene(geometry(domain + "/" + record["split"], record["index"]))
    try:
        if (
            hashlib.sha256(sim.integration_state().tobytes()).hexdigest()
            != record["start_sha256"]
        ):
            raise ValueError("Initial native state changed")
        judge = TaskScore(sim, record["task"], record["color"])
        key = f"{record['split']}-{record['index']}-{record['task']}-{record['color']}"
        with np.load(folder / "native" / (key + ".npz")) as z:
            for a in z["actions"]:
                sim.step(a, judge)
        if any(record[k] != v for k, v in judge.metrics().items()):
            raise ValueError("Native replay failed " + key)
    finally:
        sim.env.close()


def difference(rows, left, right, count=6):
    clusters = {}
    for r in rows:
        if r["arm"] in (left, right):
            cluster = clusters.setdefault((r["split"], r["index"]), {})
            cluster.setdefault(r["arm"], {})[(r["task"], r["color"])] = int(
                r["success"]
            )
    delta = []
    for cohort in clusters.values():
        a, b = cohort[left], cohort[right]
        if a.keys() != b.keys() or len(a) != count:
            raise ValueError("Unmatched layout comparison")
        delta.append((sum(a.values()) - sum(b.values())) / count)
    v = np.asarray(delta)
    rng = np.random.default_rng(771)
    bootstrap = rng.choice(v, (20000, len(v)), replace=True).mean(1)
    return {
        "left": left,
        "right": right,
        "layouts": len(v),
        "difference": float(v.mean()),
        "paired_layout_bootstrap_95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "wins_ties_losses_layouts": [
            int((v > 0).sum()),
            int((v == 0).sum()),
            int((v < 0).sum()),
        ],
    }


def summarize(folder, protocol, workers):
    primary = read(folder / "results.json")
    seq = read(folder / "sequential/results.json")
    stages = read(folder / "sequential/stages.json")
    adapter = read(folder / "adapter-control.json")
    retention = read(folder / "sequential/retention.json")
    if (
        len(adapter) != 24
        or len(retention) != 4
        or not all(r["identical_actions"] for r in retention)
    ):
        raise ValueError("Missing matched adapter or retention checks")
    rows = []
    native = [read(f) for f in sorted((folder / "native").glob("*.json"))]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(audit_native, [(folder, r, protocol["name"]) for r in native]))
    counts = {}
    percolor = {}
    arm_names = {
        "native",
        "before",
        "ordinary",
        "after",
        "equal-fresh",
        "world",
        "sequential-misses",
        "sequential-uniform",
    }
    for split in ("confirmation", "replication"):
        group = primary[split] + seq[split]
        if {r["arm"] for r in group} != arm_names:
            raise ValueError("Missing comparison arm")
        for arm in arm_names:
            part = [r for r in group if r["arm"] == arm]
            identities = {(r["index"], r["task"], r["color"]) for r in part}
            if (
                len(part) != len(identities)
                or len(part) != 6 * protocol["splits"][split]
            ):
                raise ValueError("Incomplete scorecard")
        for r in group:
            key = f"{split}-{r['index']}-{r['task']}-{r['color']}"
            original = read(folder / "native" / (key + ".json"))
            if original["start_sha256"] != r["start_sha256"]:
                raise ValueError("Different initial physics")
            if r["arm"] != "native":
                with (
                    np.load(
                        folder / "scores" / (key + "-" + r["arm"] + ".npz")
                    ) as learner,
                    np.load(folder / "native" / (key + ".npz")) as base,
                ):
                    if not np.array_equal(
                        learner["actions"][:40], base["actions"][:40]
                    ):
                        raise ValueError("Different executed native prefix " + key)
            rows.append(r)
        counts[split] = {
            a: {
                t: sum(
                    int(r["success"]) for r in group if r["arm"] == a and r["task"] == t
                )
                for t in TASKS
            }
            for a in sorted(arm_names)
        }
        percolor[split] = {
            a: {
                c: sum(
                    int(r["success"])
                    for r in group
                    if r["arm"] == a and r["color"] == c
                )
                for c in ("red", "blue")
            }
            for a in sorted(arm_names)
        }
    for r in adapter:
        key = f"{r['split']}-{r['index']}-{r['task']}-{r['color']}"
        with (
            np.load(folder / "scores" / (key + "-native-adapter.npz")) as learner,
            np.load(folder / "native" / (key + ".npz")) as base,
        ):
            if not np.array_equal(learner["actions"][:40], base["actions"][:40]):
                raise ValueError("Different adapter prefix")
    original = read(folder / "training-manifest.json")
    controls = {}
    for r in adapter:
        for a in ("native-adapter", "before", "after", "sequential-misses", "native"):
            if a == "native-adapter":
                v = r
            else:
                v = next(
                    s
                    for s in rows
                    if (s["split"], s["index"], s["task"], s["color"], s["arm"])
                    == (r["split"], r["index"], r["task"], r["color"], a)
                )
            controls[a] = controls.get(a, 0) + int(v["success"])
    by_round = {}
    for arm in ("sequential-misses", "sequential-uniform"):
        by_round[arm] = []
        for k in range(4):
            by_round[arm].append(
                {
                    t: sum(
                        r["success"]
                        for r in rows
                        if r["task"] == t
                        and r["arm"] == (arm if t in TASKS[:k] else "native")
                    )
                    for t in TASKS
                }
            )
    outcome = {
        "protocol": protocol,
        "counts": counts,
        "by_color": percolor,
        "heldout_rows": rows,
        "paired_layouts": [
            difference(rows, a, b)
            for a, b in [
                ("after", "native"),
                ("after", "before"),
                ("after", "equal-fresh"),
                ("after", "world"),
                ("before", "ordinary"),
                ("sequential-misses", "sequential-uniform"),
                ("sequential-misses", "native"),
            ]
        ],
        "sequential_stages": stages,
        "sequential_success_at_each_stage": by_round,
        "identical_retention": retention,
        "registered_adapter_subset": {"per_arm": 24, "successes": controls},
        "training_labels": {k: len(v) for k, v in original.items()},
        "acquisition_before": dict(
            Counter(r["task"] for r in primary["acquisition"] if r["success"])
        ),
        "native_replayed": len(native),
        "heldout_trials": len(rows),
        "adapter_replayed": len(adapter),
    }
    revisions = {}
    revision_rows = []
    for name in ("revision", "revision-blend"):
        rev = folder / name
        revisions[name] = read(rev / "outcome.json")
        if revisions[name]["admitted"]:
            scores = read(rev / "scores.json")
            revisions[name]["successes"] = {}
            for split, part in scores.items():
                arms = sorted({r["arm"] for r in part})
                revisions[name]["successes"][split] = {
                    a: sum(r["success"] for r in part if r["arm"] == a) for a in arms
                }
                if split != "acquisition":
                    revision_rows.extend(part)
    revised_taught = read(folder / "revision/new-lessons.json")["revision"]
    revised_keys = {key.removeprefix("revision-") for key in revised_taught}
    earlier_keys = {r["key"] for r in read(folder / "revision/diagnostic.json")}
    outcome["teacher_revision"] = {
        "admitted": len(revised_taught),
        "attempted": len(earlier_keys),
        "previous_teacher_admitted": len(original["targeted"]),
        "acquisition_keys": sorted(earlier_keys),
        "verified_keys": sorted(revised_keys),
    }
    outcome["revision_studies"] = revisions
    outcome["revision_heldout_rows"] = revision_rows
    deployment = folder / "deployment"
    live = read(deployment / "live-trials.json")
    if len(live) != 48 or any(
        r["teacher_calls"] != 0 or r["native_queries"] != 1 for r in live
    ):
        raise ValueError("Incomplete live system confirmation")
    selected = {}
    for branch in ("corrections", "fresh"):
        selection = read(deployment / (branch + "-selection.json"))
        if (
            hashlib.sha256((deployment / (branch + ".json")).read_bytes()).hexdigest()
            != selection["sha256"]
        ):
            raise ValueError("Export changed")
        chosen = selection["chosen_place"]
        selected[branch] = {
            "selection": selection,
            "live": {
                t: sum(
                    r["success"] for r in live if r["arm"] == branch and r["task"] == t
                )
                for t in TASKS
            },
            "heldout": {},
        }
        for split in counts:
            src = rows + revision_rows
            selected[branch]["heldout"][split] = {}
            for t in TASKS:
                wanted = chosen if t == "place" else "before"
                cases = [
                    r
                    for r in src
                    if r["arm"] == wanted and r["split"] == split and r["task"] == t
                ]
                if len(cases) != 2 * protocol["splits"][split]:
                    raise ValueError("Incomplete selected-skill cohort")
                selected[branch]["heldout"][split][t] = sum(r["success"] for r in cases)
    outcome["selected_policies"] = selected
    outcome["live_system_trials"] = live
    until = time.monotonic() + 2400
    while not (folder / "routing/done").exists():
        if time.monotonic() > until:
            raise TimeoutError("Placement routing experiment is unfinished")
        time.sleep(4)
    router_rows = read(folder / "routing/results.json")
    if len(router_rows) != 240:
        raise ValueError("Incomplete additional placement study")
    routing = {}
    for split in ("router-confirmation", "router-replication"):
        routing[split] = {}
        for arm in ("before", "misses", "fresh", "routed-misses", "routed-fresh"):
            part = [r for r in router_rows if r["split"] == split and r["arm"] == arm]
            if len(part) != 24:
                raise ValueError("Missing additional placement trials")
            routing[split][arm] = sum(r["success"] for r in part)
        for i in range(12):
            for c in ("red", "blue"):
                group = [
                    r
                    for r in router_rows
                    if r["split"] == split and r["index"] == i and r["color"] == c
                ]
                if len({r["native_prefix_sha256"] for r in group}) != 1:
                    raise ValueError("Unmatched new placement prefix")
    outcome["routing"] = {
        "counts": routing,
        "rows": router_rows,
        "comparisons": [
            difference(router_rows, a, b, count=2)
            for a, b in [
                ("routed-misses", "before"),
                ("routed-misses", "misses"),
                ("misses", "before"),
                ("routed-misses", "routed-fresh"),
            ]
        ],
    }
    seq_live = read(folder / "sequential/live.json")
    if len(seq_live) != 192 or any(
        r["teacher_calls"] or r["native_queries"] != 1 for r in seq_live
    ):
        raise ValueError("Missing live sequential confirmation")
    outcome["sequential_live"] = {
        a: {
            t: sum(r["success"] for r in seq_live if r["arm"] == a and r["task"] == t)
            for t in TASKS
        }
        for a in ("misses", "uniform", "repeat-misses", "repeat-uniform")
    }
    outcome["sequential_live_rows"] = seq_live
    outcome["replicated_training_stages"] = read(
        folder / "sequential-repeat/stages.json"
    )
    (folder / "report.json").write_text(json.dumps(outcome, indent=2))
    publish(
        folder,
        "decision",
        "complete",
        "Frozen comparisons, independent physics replays and retention checks complete",
        round_id=5,
        run_finished=True,
        recorded_heldout_trials=len(rows),
        adapter_trials=len(adapter),
        native_replays=len(native),
    )
    print(
        json.dumps(
            {
                k: outcome[k]
                for k in (
                    "counts",
                    "registered_adapter_subset",
                    "training_labels",
                    "sequential_success_at_each_stage",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("protocol", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    summarize(args.out, read(args.protocol), args.workers)
