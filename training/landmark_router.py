"""Fit a local override from paired acquisition outcomes, then test it on new placement layouts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from continual_rounds import LiveTrial
from continual_student import Student
from continual_tasks import COLORS, HORIZON, TaskScore, geometry, instruction, new_scene
from landmark_deploy import live
from landmark_experiment import digest, write
from landmark_policy import execute, pixel
from run_tracker import publish

from so101_recovery.volo.learned_client import CAMERAS


def feature(rgb, color):
    p = pixel(rgb, color)
    return None if p is None else (np.asarray(p) / [640, 480]).tolist()


def fit_router(examples):
    visible = [r for r in examples if r["x"] is not None]
    xx = np.array([r["x"] for r in visible])
    delta = np.array([int(r["new"]) - int(r["old"]) for r in visible])
    mean = float(np.mean([int(r["new"]) - int(r["old"]) for r in examples]))
    if len(xx) < 2:
        return {"x": [], "weight": [], "mean": mean, "length": 1.0}
    distances = np.linalg.norm(xx[:, None] - xx[None, :], axis=2)
    others = distances.copy()
    np.fill_diagonal(others, np.inf)
    length = max(float(np.median(others.min(axis=1))), 0.001)
    kernel = np.exp(-(distances**2) / (2 * length**2))
    weight = np.linalg.solve(kernel + 0.1 * np.eye(len(xx)), delta - mean)
    return {"x": xx.tolist(), "weight": weight.tolist(), "mean": mean, "length": length}


def choose(model, x):
    if x is None or not model["x"]:
        return model["mean"] > 0
    d2 = np.sum((np.asarray(model["x"]) - x) ** 2, axis=1)
    score = model["mean"] + np.exp(-d2 / (2 * model["length"] ** 2)) @ model["weight"]
    return bool(score > 0)


def train(out, protocol):
    folder = out / "routing"
    folder.mkdir(exist_ok=True)
    routers = {}
    for arm, revision in (
        ("misses", "revision-blend"),
        ("fresh", "revision-fresh-blend"),
    ):
        examples = []
        for i in range(protocol["splits"]["acquisition"]):
            row = geometry(protocol["name"] + "/acquisition", i)
            for color in COLORS:
                key = f"acquisition-{i}-place-{color}"
                sim = new_scene(row)
                try:
                    sim.restore_state(out / "native" / (key + "-prefix.npz"))
                    x = feature(sim.frames()["overhead"], color)
                finally:
                    sim.env.close()

                def outcome(label, key=key):
                    return json.loads(
                        (out / "scores" / (key + "-" + label + ".json")).read_bytes()
                    )["success"]

                examples.append(
                    {
                        "index": i,
                        "color": color,
                        "x": x,
                        "old": outcome("before"),
                        "new": outcome(revision),
                    }
                )
        router = fit_router(examples)
        for r in examples:
            r["in_sample"] = r["new"] if choose(router, r["x"]) else r["old"]
            loo = fit_router([s for s in examples if s["index"] != r["index"]])
            r["left_layout_out"] = r["new"] if choose(loo, r["x"]) else r["old"]
        write(folder / (arm + "-router.json"), router)
        write(folder / (arm + "-training.json"), examples)
        routers[arm] = router
    write(
        folder / "frozen.json",
        {arm: digest(folder / (arm + "-router.json")) for arm in routers},
    )


def test(out, checkpoint, protocol):
    folder = out / "routing"
    parent = Student(checkpoint)
    models = {"before": json.loads((out / "weights/before.json").read_bytes())}
    routers = {}
    for arm, rev in (("misses", "revision"), ("fresh", "revision-fresh")):
        models[arm] = json.loads(
            (out / "revision-blend" / (rev + "-weights.json")).read_bytes()
        )
        routers[arm] = json.loads((folder / (arm + "-router.json")).read_bytes())
    results = []
    for split in ("router-confirmation", "router-replication"):
        for i in range(12):
            row = geometry(protocol["name"] + "/" + split, i)
            pair = []
            for c in COLORS:
                key = f"{split}-{i}-place-{c}"

                def simulate(
                    query, *, row=row, pair=pair, c=c, key=key, split=split, i=i
                ):
                    sim = new_scene(row)
                    try:
                        obs = sim.observation()
                        if not pair:
                            pair.extend(obs[k].copy() for k in CAMERAS)
                        obs.update(zip(CAMERAS, pair, strict=True))
                        prompt = instruction("place", c)
                        commands = query(obs, prompt, 0)
                        judge = TaskScore(sim, "place", c)
                        prefix = []
                        for a in commands:
                            sim.step(a, judge)
                            prefix.append(sim.env.data.ctrl.copy())
                            if judge.reason:
                                break
                        x = feature(sim.frames()["overhead"], c)
                    finally:
                        sim.env.close()
                    rows = []
                    for arm in (
                        "before",
                        "misses",
                        "fresh",
                        "routed-misses",
                        "routed-fresh",
                    ):
                        selected = arm
                        if arm.startswith("routed-"):
                            branch = arm.split("-")[-1]
                            selected = (
                                branch if choose(routers[branch], x) else "before"
                            )
                        sim = new_scene(row)
                        try:
                            score = TaskScore(sim, "place", c)
                            acts = []
                            for a in prefix:
                                sim.step(a, score)
                                acts.append(a)
                            if not score.reason:
                                execute(
                                    models[selected], prompt, sim, score, HORIZON, acts
                                )
                            verdict = score.metrics()
                        finally:
                            sim.env.close()
                        sim = new_scene(row)
                        try:
                            audit = TaskScore(sim, "place", c)
                            for a in acts:
                                sim.step(a, audit)
                            if audit.metrics() != verdict:
                                raise ValueError("Router physical replay mismatch")
                        finally:
                            sim.env.close()
                        np.savez_compressed(
                            folder / (key + "-" + arm + ".npz"), actions=acts
                        )
                        rows.append(
                            {
                                "arm": arm,
                                "selected": selected,
                                "x": x,
                                "split": split,
                                "index": i,
                                "task": "place",
                                "color": c,
                                "layout": row["id"],
                                "native_prefix_sha256": hashlib.sha256(
                                    np.asarray(prefix).tobytes()
                                ).hexdigest(),
                                "teacher_calls": 0,
                                **verdict,
                            }
                        )
                    return rows

                results.extend(LiveTrial(row, simulate).execute(parent))
            write(folder / "results.json", results)
            publish(
                out,
                "evaluate",
                "running",
                "RGB placement selector · " + split,
                round_id=5,
                done=i + 1,
                total=12,
                unit="new physical layouts",
            )
    # Compare both independently trained matched pairs on eight new layouts.
    sequential = out / "sequential"
    system_rows = []
    skills = ("pick", "place", "push")
    modules = {
        arm: {
            t: json.loads((sequential / f"{arm}-{t}.json").read_bytes()) for t in skills
        }
        for arm in ("misses", "uniform")
    }
    for arm in ("misses", "uniform"):
        modules["repeat-" + arm] = {
            t: json.loads((out / "sequential-repeat" / f"{arm}-{t}.json").read_bytes())
            for t in skills
        }
    for i in range(8):
        row = geometry(protocol["name"] + "/sequential-live", i)
        pair = []
        for t in skills:
            for c in COLORS:
                prefixes = []
                for arm, model in modules.items():
                    key = f"live-{i}-{t}-{c}-{arm}"
                    result = live(parent, model, t, c, row, pair, sequential, key)
                    system_rows.append(dict(arm=arm, index=i, **result))
                    with np.load(sequential / (key + ".npz")) as z:
                        prefixes.append(z["actions"][:40])
                if any(
                    not np.array_equal(prefixes[0], other) for other in prefixes[1:]
                ):
                    raise ValueError("Unmatched sequential live prefix")
        write(sequential / "live.json", system_rows)
        publish(
            out,
            "evaluate",
            "running",
            "End-to-end VoLo test of both independently trained pairs",
            round_id=5,
            done=len(system_rows),
            total=192,
            unit="teacher-off trials",
        )
    (folder / "done").write_text("complete")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("protocol", type=Path)
    p.add_argument("--fit-only", action="store_true")
    a = p.parse_args()
    pr = json.loads(a.protocol.read_bytes())
    if a.fit_only:
        train(a.out, pr)
    else:
        test(a.out, a.checkpoint, pr)
