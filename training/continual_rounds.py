"""Three sequential simulated tasks with matched fresh demonstrations, replay and live event receipts."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from continual_student import Student, state_sha
from continual_tasks import (
    COLORS,
    HORIZON,
    TASKS,
    TaskLesson,
    TaskScore,
    geometry,
    instruction,
    new_scene,
    replay,
)
from live_candidate import check_program, execute_program
from native_pair_model import PARENT_SHA
from run_tracker import events, publish

from so101_recovery.volo.learned_client import CAMERAS
from so101_recovery.volo.teacher_off_eval import JOINTS, PickTrial, codec, connect

STEPS = 40
TRIALS = 4


def write(path, value):
    pending = path.with_name(path.name + ".part")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    pending.replace(path)


class LiveTrial(PickTrial):
    def __init__(self, row, simulate):
        self.layout = row
        self.spatial_transform_sha = None
        self.run_simulation = simulate

    def simulate(self, address):
        with connect(address, compression=None, max_size=None, ping_interval=None) as ws:
            meta = codec.unpackb(ws.recv(timeout=60))
            if not meta.get("orchestrator") or meta.get("joints") != list(JOINTS):
                raise ValueError("Missing native VoLo greeting")
            packer = codec.Packer()

            def query(obs, prompt, tick):
                q = obs["observation.state"]
                ws.send(
                    packer.pack(
                        {
                            "prompt": prompt,
                            "__episode_id": str(self.layout["id"]),
                            "__step": tick,
                            "observation/joint_position": q[:5],
                            "observation/gripper_position": q[5:],
                            "observation/exterior_image_1_left": obs[CAMERAS[0]],
                            "observation/wrist_image_left": obs[CAMERAS[1]],
                        }
                    )
                )
                reply = codec.unpackb(ws.recv(timeout=120))
                if reply.get("actor") != "learned_policy" or np.shape(reply["actions"]) != (40, 6):
                    raise RuntimeError("VoLo returned an invalid native policy response")
                return reply["actions"]

            self.outcome = self.run_simulation(query)


class Experiment:
    def __init__(self, out):
        self.out = out
        self.round = 0
        self.stage = "setup"
        self.out.mkdir(parents=True, exist_ok=True)
        (out / "frames").mkdir(exist_ok=True)
        self.student = None
        self.start_frames = {}

    def event(self, stage, state, message, **data):
        self.stage = stage
        publish(self.out, stage, state, message, round_id=self.round, **data)

    def run_trial(self, task, color, row, label, snapshot=None, *, resume=None):
        def simulate(query):
            return self.simulate_trial(query, task, color, row, label, snapshot, resume)

        return LiveTrial(row, simulate).execute(self.student)

    def simulate_trial(self, query, task, color, row, label, snapshot, resume):
        sim = new_scene(row)
        score = TaskScore(sim, task, color)
        prompt = instruction(task, color)
        applied = []
        try:
            if resume is not None:
                sim.restore_state(resume)
            digest = hashlib.sha256(sim.integration_state().tobytes()).hexdigest()
            deadline = sim.ticks + HORIZON
            while sim.ticks < deadline and not score.reason:
                obs = sim.observation()
                if not applied:
                    # Reuse an actual exposure only at the identical workcell and full physics state.
                    key = (json.dumps(row, sort_keys=True), digest)
                    pair = self.start_frames.setdefault(key, tuple(obs[k].copy() for k in CAMERAS))
                    obs.update(zip(CAMERAS, pair, strict=True))
                    cams = [hashlib.sha256(obs[k].tobytes()).hexdigest() for k in CAMERAS]
                    preview = f"frames/{label}.jpg"
                    cv2.imwrite(
                        str(self.out / preview), cv2.resize(obs[CAMERAS[0]][:, :, ::-1], (320, 240))
                    )
                if snapshot and sim.ticks == 40:
                    sim.save_state(snapshot)
                    for name, k in zip(("overhead", "wrist"), CAMERAS, strict=True):
                        cv2.imwrite(str(snapshot.with_suffix("." + name + ".jpg")), obs[k][:, :, ::-1])
                for action in query(obs, prompt, sim.ticks):
                    sim.step(action, score)
                    applied.append(sim.env.data.ctrl.copy())
                    if score.reason or sim.ticks >= deadline:
                        break
            result = dict(
                task=task,
                color=color,
                layout=row["id"],
                initial_state=digest,
                initial_images=cams,
                camera=preview,
                teacher_actions=0,
                transport="VoLo WebSocket passthrough",
                ticks=sim.ticks,
                **score.metrics(),
            )
            np.savez_compressed(self.out / (label + ".npz"), actions=np.stack(applied))
            write(self.out / (label + ".json"), result)
            return result
        finally:
            sim.env.close()

    def assess(self, model, split):
        results = []
        for task in TASKS:
            for i in range(TRIALS):
                # Alternate color instructions from identical physics and pixels.
                row = geometry(split, i // 2)
                color = COLORS[i % 2]
                label = f"paired-{split}-{model}-{task}-{i}"
                r = self.run_trial(task, color, row, label)
                results.append(r)
                self.event(
                    "evaluate",
                    "running",
                    f"{model} · {instruction(task, color)}",
                    done=len(results),
                    total=TRIALS * len(TASKS),
                    unit="trials",
                    model=model,
                    success=r["success"],
                    reason=r["reason"],
                    camera=r["camera"],
                    layout=row["id"],
                )
        return results

    def verify(self, task, color, row, snapshot, code, label):
        sim = new_scene(row)
        try:
            origins = {n: sim.object_pos(n).tolist() for n in sim.objects}
            if snapshot:
                sim.restore_state(snapshot)
            lesson = TaskLesson(sim, task, color, origins)
            run = execute_program(lesson, code)
            verdict = lesson.score.metrics()
            trace = [{"tool": c.tool, "ok": c.ok, "error": c.error_message} for c in run.calls]
            write(
                self.out / (label + ".json"),
                {
                    "verdict": verdict,
                    "trace": trace,
                    "task": task,
                    "color": color,
                    "geometry": row,
                    "source": snapshot.name if snapshot else "home",
                    "tool_error": str(run.error) if hasattr(run, "error") else None,
                },
            )
            if not verdict["success"]:
                return None
            if not replay(row, task, color, snapshot, lesson.actions, verdict):
                raise ValueError("Physical replay failed")
            np.savez_compressed(self.out / (label + ".npz"), actions=np.stack(lesson.actions))
            windows = self.student.encode(lesson, instruction(task, color))
            if not windows:
                return None
            # Match the number of supervision windows per admitted demonstration.
            return [windows[k] for k in np.linspace(0, len(windows) - 1, 3).round().astype(int)]
        finally:
            sim.env.close()

    def collect(self, task, code, misses):
        failed, fresh = [], []
        candidates = [(row, color, state) for row, color, state in misses[:2]]
        candidates += [(row, color, None) for row, color, _ in misses[:2]]
        candidates += [(geometry(f"round{self.round}-mixed", i), COLORS[i % 2], None) for i in range(2)]
        for arm, examples, bag in [
            ("corrections", candidates, failed),
            (
                "ordinary",
                [(geometry(f"round{self.round}-ordinary", i), COLORS[i % 2], None) for i in range(12)],
                fresh,
            ),
        ]:
            for i, (row, color, snapshot) in enumerate(examples):
                if arm == "ordinary" and len(fresh) >= len(failed):
                    break
                label = f"r{self.round}-{arm}-lesson{i}"
                lesson = self.verify(task, color, row, snapshot, code, label)
                if lesson:
                    bag.append(lesson)
                self.event(
                    "verify",
                    "running",
                    f"{arm} · {instruction(task, color)}",
                    attempt=i + 1,
                    source="student state" if snapshot else "home",
                    verified=bool(lesson),
                    admitted=len(bag),
                    output="replayed actions and native training windows",
                )
        matched = min(len(failed), len(fresh))
        return failed[:matched], fresh[:matched]

    def restore_examples(self, task, count):
        if count == 0:
            return [], []
        arms = []
        for arm in ("corrections", "ordinary"):
            kept = []
            for n in range(12):
                label = self.out / f"r{self.round}-{arm}-lesson{n}"
                if not label.with_suffix(".npz").exists():
                    continue
                info = json.loads(label.with_suffix(".json").read_bytes())
                sim = new_scene(info["geometry"])
                try:
                    origins = {name: sim.object_pos(name).tolist() for name in sim.objects}
                    if info["source"] != "home":
                        sim.restore_state(self.out / info["source"])
                    lesson = TaskLesson(sim, task, info["color"], origins)
                    with np.load(label.with_suffix(".npz")) as saved:
                        lesson.actions = list(saved["actions"])
                    for tick, action in enumerate(lesson.actions):
                        if tick % 20 == 0:
                            lesson.views[tick] = sim.observation()
                        sim.step(action, lesson.score)
                    if lesson.score.metrics() != info["verdict"]:
                        raise ValueError("Archived teaching controls failed physical replay")
                    bank = self.student.encode(lesson, instruction(task, info["color"]))
                    if bank:
                        kept.append(
                            [bank[k] for k in np.linspace(0, len(bank) - 1, 3).round().astype(int)]
                        )
                finally:
                    sim.env.close()
                if len(kept) == count:
                    break
            if len(kept) != count:
                raise ValueError("Saved teaching episode count differs from receipt")
            arms.append(kept)
        return arms

    def run(self, checkpoint, resume=False):
        self.event(
            "setup", "running", "Loading native GR00T weights", input=PARENT_SHA, accelerator="NVIDIA L4"
        )
        self.student = Student(checkpoint)
        self.event(
            "setup",
            "complete",
            "GR00T loaded on the worker",
            output="SO-101 two-camera native policy",
            trainable_parameters=sum(p.numel() for p in self.student.params.values()),
        )
        arms = ("corrections", "ordinary")
        accepted = self.student.initial
        memory = {arm: [] for arm in arms}
        decisions = []
        prior = (
            json.loads((self.out / "decisions.json").read_bytes())
            if resume and (self.out / "decisions.json").exists()
            else []
        )
        journal = events(self.out) if resume else []
        for self.round, task in enumerate(TASKS, 1):
            self.student.restore(accepted)
            finished = next((r for r in prior if r["round"] == self.round), None)
            if finished:
                if finished["task"] != task:
                    raise ValueError("Saved decision is for another task")
                banks = self.restore_examples(task, finished.get("lessons_per_arm", 0))
                for arm, bank in zip(arms, banks, strict=True):
                    memory[arm].extend(bank)
                if finished["decision"] == "promote":
                    accepted = torch.load(
                        self.out / f"round-{self.round}-corrections.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                decisions.append(finished)
                self.event(
                    "decision",
                    "complete",
                    "Restored completed round and replay memory",
                    decision=finished["decision"],
                    task=task,
                )
                continue
            receipt = next(
                (
                    e
                    for e in reversed(journal)
                    if e["round"] == self.round and e["stage"] == "verify" and "per_arm" in e["data"]
                ),
                None,
            )
            restoring = receipt is not None
            split = f"r{self.round}-validation"
            self.event(
                "rollout",
                "running",
                f"Collecting {task} attempts from the accepted student",
                done=0,
                total=4,
                unit="trials",
            )
            misses = []
            for i in range(4):
                row = geometry(f"r{self.round}-acquire", i // 2)
                color = COLORS[i % 2]
                snap = self.out / f"r{self.round}-takeover-{i}.npz"
                label = f"r{self.round}-acq-{i}"
                trial = (
                    json.loads((self.out / (label + ".json")).read_bytes())
                    if restoring
                    else self.run_trial(task, color, row, label, snap)
                )
                if not trial["success"] and snap.exists():
                    misses.append((row, color, snap))
                self.event(
                    "rollout",
                    "running",
                    instruction(task, color),
                    done=i + 1,
                    total=4,
                    unit="trials",
                    reason=trial["reason"],
                    camera=trial["camera"],
                    input="two RGB frames, joints and instruction",
                    output="40 x 6 absolute joint targets per query",
                )
            self.event("rollout", "complete", "Acquisition trials scored", captured_misses=len(misses))
            if not misses:
                write(self.out / f"round-{self.round}-request.json", {"status": "skipped", "task": task})
                self.event("decision", "skipped", "No qualifying miss available for this round")
                decisions.append(
                    {"round": self.round, "task": task, "decision": "retain", "lessons_per_arm": 0}
                )
                write(self.out / "decisions.json", decisions)
                continue
            path = self.out / f"round-{self.round}-program.py"
            row, color, snap = misses[0]
            request = {
                "task": task,
                "color": color,
                "instruction": instruction(task, color),
                "snapshot": snap.name,
                "overhead": snap.with_suffix(".overhead.jpg").name,
                "wrist": snap.with_suffix(".wrist.jpg").name,
            }
            write(self.out / f"round-{self.round}-request.json", request)
            self.event(
                "teacher",
                "running",
                "Checking the recorded teacher program"
                if restoring
                else "Astra is being requested for a measured student miss",
                **request,
            )
            until = time.monotonic() + 900
            while not path.exists():
                if time.monotonic() > until:
                    raise TimeoutError("Teacher did not deliver a program within 15 minutes")
                time.sleep(1)
            code = check_program(path.read_text())
            self.event(
                "teacher",
                "complete",
                "Received model-authored ASPIRE program",
                program_sha256=state_sha(path),
            )
            self.event(
                "verify", "running", "Executing teacher programs and replaying their successful actions"
            )
            if restoring:
                a, b = self.restore_examples(task, receipt["data"]["per_arm"])
            else:
                a, b = self.collect(task, code, misses)
            self.event(
                "verify",
                "complete",
                "Matched verified learning examples",
                per_arm=len(a),
                windows_per_episode=3,
            )
            if not a:
                for stage in ("train", "evaluate"):
                    self.event(stage, "skipped", "No matched verified training examples")
                self.event("decision", "complete", "Retained checkpoint after zero admitted lessons")
                decisions.append({"round": self.round, "task": task, "decision": "retain", "lessons": 0})
                write(self.out / "decisions.json", decisions)
                continue
            candidates = {}
            for arm, new in zip(arms, (a, b), strict=True):
                self.student.restore(accepted)
                memory[arm].extend(new)
                weight_path = self.out / f"round-{self.round}-{arm}.pt"
                if restoring and weight_path.is_file():
                    candidates[arm] = torch.load(weight_path, map_location="cpu", weights_only=True)
                    continue
                self.event(
                    "train",
                    "running",
                    f"Training {arm} candidate",
                    done=0,
                    total=STEPS,
                    unit="updates",
                    input=f"{len(memory[arm])} verified episodes including replay",
                    output="native attention adapter",
                )

                def report(step, loss, change, branch=arm):
                    self.event(
                        "train",
                        "running",
                        f"Training {branch} candidate",
                        done=step,
                        total=STEPS,
                        unit="updates",
                        branch=branch,
                        flow_loss=round(loss, 6),
                        batch_size=2,
                        adapter_weight_change_l2=round(change, 6),
                    )

                candidates[arm] = self.student.fit(memory[arm], STEPS, 4100 + self.round, report)
                pending = weight_path.with_suffix(".part")
                torch.save(candidates[arm], pending)
                pending.replace(weight_path)
            self.event("train", "complete", "Both matched-budget updates saved", per_arm_steps=STEPS)
            self.student.restore(accepted)
            base = self.assess("parent", split)
            scored = {}
            for arm in arms:
                self.student.restore(candidates[arm])
                scored[arm] = self.assess(arm, split)
                assert [(r["initial_state"], r["initial_images"]) for r in base] == [
                    (r["initial_state"], r["initial_images"]) for r in scored[arm]
                ]

            def counts(results):
                return [sum(r["success"] for r in results if r["task"] == t) for t in TASKS]

            baseline = counts(base)
            scores = {k: counts(v) for k, v in scored.items()}
            self.event(
                "evaluate",
                "complete",
                "Matched teacher-off evaluation complete",
                parent=baseline,
                **scores,
            )
            current = self.round - 1
            adopt = scores["corrections"][current] > baseline[current] and all(
                new >= old for new, old in zip(scores["corrections"][:current], baseline[:current])
            )
            if adopt:
                accepted = candidates["corrections"]
            record = dict(
                round=self.round,
                task=task,
                decision="promote" if adopt else "retain",
                lessons_per_arm=len(a),
                parent=baseline,
                **scores,
            )
            decisions.append(record)
            self.event(
                "decision",
                "complete",
                "Promoted correction checkpoint" if adopt else "Retained previous checkpoint",
                **{k: v for k, v in record.items() if k != "round"},
            )
            write(self.out / "decisions.json", decisions)
        self.round = 4
        self.student.restore(accepted)
        final = self.assess("accepted", "untouched-confirmation")
        self.student.restore(self.student.initial)
        first = self.assess("initial", "untouched-confirmation")
        assert [(r["initial_state"], r["initial_images"]) for r in final] == [
            (r["initial_state"], r["initial_images"]) for r in first
        ]
        outcome = {
            k: {t: sum(r["success"] for r in records if r["task"] == t) for t in TASKS}
            for k, records in (("initial", first), ("accepted", final))
        }
        write(
            self.out / "result.json",
            {"rounds": decisions, "confirmation": outcome, "trials_per_task": TRIALS},
        )
        self.event("evaluate", "complete", "Untouched confirmation finished", **outcome)
        self.event(
            "decision", "complete", "Confirmation complete; checking taught recovery states", **outcome
        )
        from continual_recoveries import audit

        audit(checkpoint, self.out, self.student)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Restore finished round decisions, verified lessons and completed adapters",
    )
    args = p.parse_args()
    experiment = Experiment(args.output)
    if (args.output / "events.jsonl").exists() and not args.resume:
        raise FileExistsError("Use a fresh output directory or pass --resume")
    try:
        experiment.run(args.checkpoint, args.resume)
    except BaseException as exc:
        experiment.event(experiment.stage, "failed", f"{type(exc).__name__}: {exc}")
        raise
