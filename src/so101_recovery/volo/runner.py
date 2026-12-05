"""The VoLo step loop for the SO-101.

for each planned step: snapshot -> run the VLA (backend.infer_batch) at control rate while StepWatch reads the
robot signals -> camera check -> classify. On a failure: write a FailureRecord, hand the step to the scripted
agent (rescue, monitored the same way), and relabel as perception/calibration when the agent misses too.
After the last step, a goal check on the instruction; a failed goal after all steps passed = wrong plan.

`robot` is anything with telemetry(), step(action), frames() and hz (sim.BlocksSim, or the real-arm adapter in
backend.py). `rescuer` has home/release/pick/place(..., tick) (sim.SimSkills, or the robot MCP adapter).
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .episode_log import EpisodeLog, _plain
from .failures import FailureClass as F, FailureRecord, Step, Verdict
from .monitor import MonitorConfig, StepWatch, classify

SKILL_FAILS = (F.MISSED_GRASP, F.MISSED_TARGET)   # agent repeating these = calibration / perception


def segment_summary(samples, policy, step, ok):
    if len(samples) < 4:
        return {"policy": policy, "step": step, "duration_s": 0.0, "ok": ok}
    q = np.array([s["q"][:5] for s in samples])
    load = np.abs(np.array([s["load"][:4] for s in samples]))
    dt = samples[1]["t"] - samples[0]["t"]
    jerk = np.abs(np.diff(q, n=3, axis=0)).mean() / dt**3 if len(q) > 3 else 0.0
    return {"policy": policy, "step": step, "ok": ok, "duration_s": samples[-1]["t"] - samples[0]["t"],
            "path_rad": float(np.abs(np.diff(q, axis=0)).sum()), "max_load": float(load.max()),
            "mean_abs_load": float(load.mean()), "jerk": float(jerk)}


class VoLoRunner:
    def __init__(self, robot, backend, rescuer, judge, planner, out_root, run_id, cfg=None, frame_every=5,
                 rescue_decision=None):
        self.robot, self.backend, self.rescuer, self.judge, self.planner = robot, backend, rescuer, judge, planner
        self.out_root, self.run_id = Path(out_root), run_id
        self.cfg = cfg or MonitorConfig(hz=robot.hz)
        self.frame_every = frame_every
        self.rescue_decision = rescue_decision

    # ------------------------------------------------------------------ helpers
    def _tick(self, policy, step, watch=None, samples=None):
        s = self.robot.telemetry()
        self.log.telemetry(s, policy, step)
        if self.robot_ticks % self.frame_every == 0:
            for cam, rgb in self.robot.frames().items():
                self.log.frame(cam, s["t"], rgb)
        self.robot_ticks += 1
        if samples is not None:
            samples.append(s)
        return watch.update(s) if watch is not None else False

    def _observe(self, instruction):
        images = self.backend.metadata.get("needs_images", True)
        obs = self.robot.observation(images=images) if hasattr(self.robot, "observation") else {}
        return {**obs, "task": instruction}

    def _run_vla(self, step, watch, samples):
        while True:
            obs = self._observe(step.instruction)
            chunk = self.backend.infer_batch(obs, step.instruction, env_ids=[0])[0]["action"]
            for action in chunk:
                self.robot.step(action)
                if self._tick("vla", step.index, watch, samples):
                    return

    def _check(self, step, watch, before, label):
        after = self.judge.snapshot()
        t = self.robot.telemetry()["t"]
        snap = self.log.snapshot(label, t, after["frames"])
        check = self.judge.check(step, before, after)
        return classify(step, watch, check, t), check, snap

    def _record(self, step, verdict, policy, snaps, check):
        rec = FailureRecord(
            run_id=self.run_id, episode_id=self.episode_id, episode_ref=self.episode_ref, step=step.to_dict(),
            failure_class=verdict.failure.value, policy=policy, t=round(verdict.t, 3),
            wall_time=datetime.now(timezone.utc).isoformat(timespec="seconds"), reason=verdict.reason,
            route=verdict.failure.route, evidence={**verdict.evidence, "fired": verdict.fired, "camera": check},
            snapshot=snaps)
        self.failures.append(rec)
        return rec

    def _rescue(self, step, verdict):
        """Scripted agent takes over the failed step from where the VLA left it. Returns (ok, verdict)."""
        r, idx = self.rescuer, step.index
        tick = lambda: self._tick("agent", idx)   # noqa: E731
        self.log.event("/volo/step", self.robot.telemetry()["t"],
                       {**step.to_dict(), "policy": "agent", "status": "rescue_start", "cause": verdict.failure.value})
        now = self.judge.snapshot()
        holding = self.judge.check(step, now, now).get("holding")
        if verdict.failure == F.KNOCKED:
            return True, verdict          # the step itself finished; the scene changed, nothing to redo
        if step.skill == "place" and holding == step.object and verdict.failure in (F.STUCK, F.COLLISION):
            sub = [("place", step)]
        elif step.skill == "place":
            sub = [("pick", step), ("place", step)]
        else:
            sub = [("pick", step)]
        if holding:
            r.release(tick)
        r.home(tick)
        result = verdict
        for skill, st in sub:
            watch, samples = StepWatch(skill, self.cfg), []
            before = self.judge.snapshot()
            t_tick = lambda: self._tick("agent", idx, watch, samples)  # noqa: E731
            if skill == "pick":
                r.pick(st.object, t_tick)
            else:
                r.place(st.object, st.target, t_tick)
            probe = Step(st.index, skill, st.object, st.target, st.instruction)
            result, check, snap = self._check(probe, watch, before, f"s{idx}_rescue_{skill}")
            self.log.event("/volo/step_summary", samples[-1]["t"] if samples else 0,
                           segment_summary(samples, "agent", idx, result.ok))
            if not result.ok:
                return False, result
        self.log.event("/volo/step", self.robot.telemetry()["t"],
                       {**step.to_dict(), "policy": "agent", "status": "rescue_ok"})
        return True, result

    # ------------------------------------------------------------------ episode
    def run_episode(self, instruction, objects, episode_id, *, steps=None, extra_meta=None):
        self.episode_id = episode_id
        folder = self.out_root / self.run_id / episode_id
        self.episode_ref = f"so101/episodes/{self.run_id}/{episode_id}"
        self.log = EpisodeLog(folder, episode_id)
        self.failures, self.robot_ticks = [], 0
        steps = steps if steps is not None else self.planner(instruction, objects)
        self.backend.begin_episode(episode_id)
        aborted, rescued = False, 0
        start = time.perf_counter()
        for step in steps:
            before = self.judge.snapshot()
            t = self.robot.telemetry()["t"]
            snap_before = self.log.snapshot(f"s{step.index}_before", t, before["frames"])
            self.log.event("/volo/step", t, {**step.to_dict(), "policy": "vla", "status": "start"})
            watch, samples = StepWatch(step.skill, self.cfg), []
            self._run_vla(step, watch, samples)
            verdict, check, snap_after = self._check(step, watch, before, f"s{step.index}_after")
            self.log.event("/volo/step_summary", verdict.t, segment_summary(samples, "vla", step.index, verdict.ok))
            self.log.event("/volo/step", verdict.t, {**step.to_dict(), "policy": "vla", "status": "end",
                                                       "ok": verdict.ok, "reason": verdict.reason,
                                                       "failure": verdict.failure})
            if verdict.ok:
                continue
            rec = self._record(step, verdict, "vla", {"before": snap_before, "after": snap_after}, check)
            if self.rescue_decision is not None:
                decision = self.rescue_decision(rec)
                self.log.event("/volo/step", t, {**step.to_dict(), "status": "handoff", **decision})
                if decision["route"] != "teacher":
                    rec.rescue = {"ok": False, "reason": decision["reason"]}
                    self.log.event("/volo/failure", rec.t, rec.to_dict())
                    aborted = True
                    break
            ok, rv = self._rescue(step, verdict)
            rec.rescue = {"ok": ok, "class": None if rv.ok else rv.failure.value, "reason": rv.reason}
            if not ok and verdict.failure in SKILL_FAILS + (F.WRONG_OBJECT,) and rv.failure in SKILL_FAILS:
                rec.failure_class, rec.route = F.PERCEPTION.value, F.PERCEPTION.route
                rec.reason = f"VLA and scripted agent both failed ({verdict.failure.value}, then {rv.failure.value}): " \
                             f"check calibration/detection"
            self.log.event("/volo/failure", rec.t, rec.to_dict())
            rescued += ok
            if not ok:
                aborted = True
                break
        final = self.judge.snapshot()
        t = self.robot.telemetry()["t"]
        self.log.snapshot("final", t, final["frames"])
        goal_ok, goal_reason = self.judge.goal(instruction, final)
        if not aborted and not goal_ok and not self.failures:
            v = Verdict(False, F.WRONG_PLAN, f"every step passed but the goal failed ({goal_reason}); "
                                             f"plan was {[s.instruction for s in steps]}", t)
            rec = self._record(Step(len(steps), "goal", "", None, instruction), v, "planner", {}, {"goal": goal_reason})
            self.log.event("/volo/failure", t, rec.to_dict())
        first = self.failures[0] if self.failures else None
        meta = {"run_id": self.run_id, "instruction": instruction, "robot_type": "so101_follower",
                "policy": self.backend.metadata.get("backend_name"), "backend": self.backend.metadata,
                "plan": [s.to_dict() for s in steps], "goal_ok": goal_ok, "goal_reason": goal_reason,
                "outcome": "success" if goal_ok and not self.failures else "failure",
                "aborted": aborted, "rescued_steps": rescued,
                "failure_classes": [f.failure_class for f in self.failures],
                "first_failure": first.failure_class if first else None,
                "failures": [f.to_dict() for f in self.failures], "approved": False,
                "duration_s": t, "wall_s": time.perf_counter() - start, **(extra_meta or {})}
        meta = self.log.close(meta)
        (folder / "local" / "failures.json").write_text(json.dumps(meta["failures"], indent=2, default=_plain))
        return meta
