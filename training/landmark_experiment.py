"""Distill verified ASPIRE traces, teach the hybrid's misses, then test frozen policies."""

import argparse
import hashlib
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
from continual_tasks import (
    COLORS,
    HORIZON,
    TASKS,
    TaskLesson,
    TaskScore,
    geometry,
    instruction,
    new_scene,
)
from landmark_policy import execute, fit, pixel
from live_candidate import execute_program
from run_tracker import publish


def write(path, data):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Recorder(TaskLesson):
    def __init__(self, sim, task, color, origins):
        super().__init__(sim, task, color, origins)
        self.start = sim.tool_pos().copy()
        self.xy = self.target = None
        self.pre, self.post = [], []

    def localize_object(self, name):
        state = super().localize_object(name)
        if name == "target":
            self.xy = pixel(self.sim.frames()["overhead"], self.color)
            self.target = state["top_center_m"]
        return state

    def move_to_pose(self, position, gripper_rad, seconds):
        before = len(self.actions)
        reply = super().move_to_pose(position, gripper_rad, seconds)
        if len(self.actions) > before:
            (self.pre if self.target is None else self.post).append(
                [*position, gripper_rad, seconds]
            )
        return reply


def teach(task, color, row, snap, program, folder, label):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (label + ".json")
    sim = new_scene(row)
    try:
        origins = {n: sim.object_pos(n).tolist() for n in sim.objects}
        if snap:
            sim.restore_state(snap)
        lesson = Recorder(sim, task, color, origins)
        result = execute_program(lesson, program)
        verdict = lesson.score.metrics()
        trace = np.asarray(lesson.actions)
        data = {
            "task": task,
            "color": color,
            "layout": row["id"],
            "geometry": row,
            "verdict": verdict,
            "snapshot": snap.name if snap else None,
            "program_sha256": hashlib.sha256(program.encode()).hexdigest(),
            "pre": lesson.pre,
            "post": lesson.post,
            "start": lesson.start.tolist(),
            "pixel": lesson.xy,
            "target": lesson.target,
            "error": str(result.error) if getattr(result, "error", None) else None,
        }
    finally:
        sim.env.close()
    if verdict["success"] and len(trace):
        sim = new_scene(row)
        try:
            judge = TaskScore(sim, task, color)
            if snap:
                sim.restore_state(snap)
            for action in trace:
                sim.step(action, judge)
            if judge.metrics() != verdict:
                raise ValueError(f"Teacher replay mismatch for {label}")
        finally:
            sim.env.close()
    np.savez_compressed(folder / (label + ".npz"), actions=trace)
    data["verified"] = bool(
        verdict["success"] and data["pixel"] and data["pre"] and data["post"]
    )
    write(path, data)
    return data


def clean_trial(job):
    out, row, split, index, task, color, name, model = job
    key = f"{split}-{index}-{task}-{color}"
    npath = out / "native" / (key + ".json")
    meta = json.loads(npath.read_bytes())
    with np.load(npath.with_suffix(".npz")) as saved:
        prefix = saved["actions"][:40]
    sim = new_scene(row)
    actions = []
    try:
        initial = hashlib.sha256(sim.integration_state().tobytes()).hexdigest()
        if initial != meta["start_sha256"]:
            raise ValueError("Native initial state mismatch")
        judge = TaskScore(sim, task, color)
        for act in prefix:
            sim.step(act, judge)
            actions.append(sim.env.data.ctrl.copy())
        if not judge.reason:
            with np.load(out / "native" / (key + "-prefix.npz")) as snap:
                if not np.array_equal(sim.integration_state(), snap["state"]):
                    raise ValueError("Native takeover state mismatch")
            execute(model, instruction(task, color), sim, judge, HORIZON, actions)
        verdict = judge.metrics()
        data = dict(
            arm=name,
            index=index,
            split=split,
            layout=row["id"],
            task=task,
            color=color,
            start_sha256=initial,
            prefix_ticks=len(prefix),
            ticks=len(actions),
            **verdict,
        )
    finally:
        sim.env.close()
    # Reconstruct every reported student result independently from its complete controls.
    sim = new_scene(row)
    try:
        check = TaskScore(sim, task, color)
        for act in actions:
            sim.step(act, check)
        if check.metrics() != verdict:
            raise ValueError("Independent student replay mismatch")
    finally:
        sim.env.close()
    label = f"{key}-{name}"
    np.savez_compressed(out / "scores" / (label + ".npz"), actions=np.asarray(actions))
    write(out / "scores" / (label + ".json"), data)
    return data


def run(out, prior, protocol, workers):
    out = out.resolve()
    for sub in ("lessons", "weights", "scores"):
        (out / sub).mkdir(exist_ok=True, parents=True)
    programs = {
        t: (prior / f"round-{i}-program.py").read_text() for i, t in enumerate(TASKS, 1)
    }
    counts = {
        r["task"]: r["lessons_per_arm"]
        for r in json.loads((prior / "result.json").read_bytes())["rounds"]
    }
    banks = {"corrections": [], "ordinary": []}
    for i, task in enumerate(TASKS, 1):
        views = {}
        for view in ("overhead", "wrist"):
            name = f"r{i}-takeover-0.{view}.jpg"
            shutil.copyfile(prior / name, out / name)
            views[view] = name
        publish(
            out,
            "teacher",
            "running",
            f"Re-executing Astra's {task} program for verified training states",
            round_id=i,
            **views,
        )
        for arm, bank in banks.items():
            accepted = []
            for label in sorted(
                prior.glob(f"r{i}-{arm}-lesson*.json"),
                key=lambda p: int(p.stem.split("lesson")[-1]),
            ):
                old = json.loads(label.read_bytes())
                if (
                    not old["verdict"]["success"]
                    or not label.with_suffix(".npz").exists()
                ):
                    continue
                snap = None if old["source"] == "home" else prior / old["source"]
                stored = out / "lessons" / label.name
                new = (
                    json.loads(stored.read_bytes())
                    if stored.is_file()
                    else teach(
                        task,
                        old["color"],
                        old["geometry"],
                        snap,
                        programs[task],
                        out / "lessons",
                        label.stem,
                    )
                )
                if (
                    new["program_sha256"]
                    != hashlib.sha256(programs[task].encode()).hexdigest()
                    or not new["verified"]
                    or new["geometry"] != old["geometry"]
                ):
                    raise ValueError(
                        f"Unable to re-execute original verified lesson {label.name}: {new['error']}"
                    )
                with (
                    np.load(label.with_suffix(".npz")) as old_controls,
                    np.load(out / "lessons" / (label.stem + ".npz")) as recovered,
                ):
                    same = np.array_equal(old_controls["actions"], recovered["actions"])
                new["label"] = label.stem
                new["original_controls_identical"] = bool(same)
                accepted.append(new)
                if len(accepted) == counts[task]:
                    break
            if len(accepted) != counts[task]:
                raise ValueError("Unmatched prior teaching budget")
            bank.extend(accepted)
        publish(
            out,
            "verify",
            "complete",
            f"Verified {task} action traces with two-arm budget match",
            round_id=i,
            per_arm=counts[task],
        )
    models = {}

    def freeze(name, bank, world=False):
        publish(
            out,
            "train",
            "running",
            f"Fitting {name} skill weights",
            round_id=3,
            episodes=len(bank),
        )
        model = fit(bank, world)
        models[name] = model
        write(out / "weights" / (name + ".json"), model)
        publish(
            out,
            "train",
            "complete",
            f"Fitted {name} Cartesian head",
            round_id=3,
            lessons=len(bank),
            checkpoint_sha256=digest(out / "weights" / (name + ".json")),
            output="learned visual calibration, phase frames, offsets, gripper targets and timing",
        )

    freeze("before", banks["corrections"])
    freeze("ordinary", banks["ordinary"])

    def wait_native(split):
        limit = time.monotonic() + 2700
        while not (out / "native" / (split + ".ready")).exists():
            if time.monotonic() > limit:
                raise TimeoutError("Native worker did not finish " + split)
            time.sleep(2)

    def evaluate(pool, split, arm_names):
        wait_native(split)
        jobs = []
        for index in range(protocol["splits"][split]):
            row = geometry(protocol["name"] + "/" + split, index)
            for task in TASKS:
                for color in COLORS:
                    for arm in arm_names:
                        jobs.append(
                            (out, row, split, index, task, color, arm, models[arm])
                        )
        rows = []
        for item in pool.map(clean_trial, jobs):
            rows.append(item)
            if len(rows) % 6 == 0 or len(rows) == len(jobs):
                trace = f"{split}-{item['index']}-{item['task']}-{item['color']}-{item['arm']}"
                preview = "frames/" + trace + ".jpg"
                with np.load(
                    out / "native" / f"{split}-{item['index']}-cameras.npz"
                ) as pair:
                    cv2.imwrite(
                        str(out / preview),
                        cv2.resize(pair["overhead"][:, :, ::-1], (320, 240)),
                    )
                shutil.copyfile(
                    out / "scores" / (trace + ".npz"), out / (trace + ".npz")
                )
                publish(
                    out,
                    "evaluate",
                    "running",
                    f"{split} · {item['arm']} · {item['task']} {item['color']}",
                    round_id={"acquisition": 3, "confirmation": 4, "replication": 5}[
                        split
                    ],
                    done=len(rows),
                    total=len(jobs),
                    unit="teacher-off trials",
                    reason=item["reason"],
                    camera=preview,
                )
        return rows

    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        acquisition = evaluate(pool, "acquisition", ["before"])
        targeted = []
        fresh = []
        for i, task in enumerate(TASKS, 1):
            misses = [r for r in acquisition if r["task"] == task and not r["success"]][
                :4
            ]
            verified = []
            for j, r in enumerate(misses):
                row = geometry(protocol["name"] + "/acquisition", r["index"])
                key = f"acquisition-{r['index']}-{task}-{r['color']}"
                snap = out / "native" / (key + "-prefix.npz")
                if not snap.exists():
                    continue
                new = teach(
                    task,
                    r["color"],
                    row,
                    snap,
                    programs[task],
                    out / "lessons",
                    f"new-{task}-{j}",
                )
                new["label"] = f"new-{task}-{j}"
                if new["verified"]:
                    verified.append(new)
                publish(
                    out,
                    "verify",
                    "running",
                    f"Astra program revisited {task} miss",
                    round_id=i,
                    acquired=key,
                    verified=new["verified"],
                    admitted=len(verified),
                )
            extra = []
            for j in range(24):
                if len(extra) >= len(verified):
                    break
                row = geometry(protocol["name"] + "/fresh-" + task, j)
                color = verified[len(extra)]["color"]
                new = teach(
                    task,
                    color,
                    row,
                    None,
                    programs[task],
                    out / "lessons",
                    f"fresh-{task}-{j}",
                )
                new["label"] = f"fresh-{task}-{j}"
                if new["verified"]:
                    extra.append(new)
            n = min(len(verified), len(extra))
            targeted.extend(verified[:n])
            fresh.extend(extra[:n])
        freeze("after", banks["corrections"] + targeted)
        freeze("equal-fresh", banks["corrections"] + fresh)
        freeze("world", banks["corrections"] + targeted, world=True)
        training = {
            k: [r["label"] for r in v]
            for k, v in dict(**banks, targeted=targeted, fresh=fresh).items()
        }
        write(out / "training-manifest.json", training)
        freeze_hashes = {
            name: digest(out / "weights" / (name + ".json")) for name in models
        }
        write(out / "frozen.json", freeze_hashes)
        results = {"acquisition": acquisition}
        for split in ("confirmation", "replication"):
            rows = evaluate(pool, split, list(models))
            for path in sorted((out / "native").glob(split + "-*.json")):
                rows.append(dict(arm="native", **json.loads(path.read_bytes())))
            results[split] = rows
            if freeze_hashes != {
                name: digest(out / "weights" / (name + ".json")) for name in models
            }:
                raise ValueError("Checkpoint mutation during held-out testing")
            write(out / "results.json", results)
            scores = {
                arm: [
                    sum(
                        r["success"]
                        for r in rows
                        if r["task"] == task and r["arm"] == arm
                    )
                    for task in TASKS
                ]
                for arm in [*models, "native"]
            }
            publish(
                out,
                "decision",
                "complete",
                split + " complete",
                round_id=4 if split == "confirmation" else 5,
                scores=scores,
                per_task=2 * protocol["splits"][split],
            )
    (out / "primary.done").write_text("complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    try:
        run(args.out, args.prior, json.loads(args.protocol.read_bytes()), args.workers)
    except Exception as exc:
        publish(
            args.out, "evaluate", "failed", f"{type(exc).__name__}: {exc}", round_id=3
        )
        raise
