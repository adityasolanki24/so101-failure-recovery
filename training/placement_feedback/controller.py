"""Fit and execute placement with repeated, visibility-gated overhead observations."""

import hashlib

import mujoco
import numpy as np
from contexts import advance, files, layout, other
from continual_tasks import HZ, TaskScore, instruction, new_scene
from landmark_policy import execute, fit, locate, pixel, target_point
from physical_ai.control import end_effector_pose
from transfer_so101 import Monitor, retained

from so101_recovery.volo.pick_gate import STATE_SPEC


def digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


class Stage(Monitor):
    def __init__(self, sim, color):
        super().__init__(TaskScore(sim, "place", color), False)
        self.sim = sim
        self.start = sim.ticks
        self.terminal_tick = None

    def observe(self, *args):
        super().observe(*args)
        if self.terminal_tick is None and self.judge.reason:
            self.terminal_tick = self.sim.ticks - self.start + 1


def begin(cfg, out, bank, split, index, color, opening):
    sim = new_scene(layout(cfg, bank, split, index))
    home = {n: sim.object_pos(n).copy() for n in sim.objects}
    with np.load(files(out, bank, split, index, color)) as z:
        state = z["initial_place"]
        push_ok = bool(z["push_success"])
        commands = z["place"][:opening]
    mujoco.mj_setState(sim.env.model, sim.env.data, state, STATE_SPEC)
    mujoco.mj_forward(sim.env.model, sim.env.data)
    sim.ticks = cfg["stage_ticks"]
    sim._substeps = round(sim.ticks / (sim.hz * sim.dt))
    sim.env.elapsed_steps = sim.ticks
    origins = {n: sim.object_pos(n).copy() for n in sim.objects}
    gate = Stage(sim, color)
    advance(sim, commands, gate)
    return sim, home, origins, gate, push_ok, list(commands)


def finish(sim, home, origins, gate, push_ok, color):
    push_kept = retained(sim, "push", other(color), home)
    place_kept = retained(sim, "place", color, origins)
    metrics = gate.judge.metrics()
    return {
        "place": metrics,
        "terminal_tick": gate.terminal_tick,
        "push": push_ok,
        "push_kept": push_kept,
        "place_kept": place_kept,
        "primary": bool(push_ok and metrics["success"] and push_kept and place_kept),
    }


def fit_head(examples):
    if not examples:
        raise ValueError("Cannot fit without verified demonstrations")
    return fit(examples, blend=True)


def overhead(sim):
    if sim.env.renderer is None:
        return sim.frames()["overhead"]
    sim.env.renderer.update_scene(sim.env.data, camera="overhead")
    return sim.env.renderer.render()


def policy(sim, gate, model, color, deadline, commands, stride, repeat):
    primitive = model["tasks"]["place"]
    start = sim.tool_pos().copy()
    pre = min(
        primitive["prefixes"].values(),
        key=lambda p: min(abs(z - start[2]) for z in p["heights"]),
    )
    ref = None
    stats = {"images": 0, "accepted": 0, "over_1mm": 0, "max_change_mm": 0.0}

    def observe():
        xy = pixel(overhead(sim), color)
        stats["images"] += 1
        return locate(model["sensor"], xy) if xy is not None else None

    def follow(moves, approach):
        nonlocal ref
        closed = False
        for move in moves:
            ticks = round(move["seconds"] * HZ)
            origin = sim.tool_pos().copy()
            closed |= move["gripper"] < 0
            for k in range(ticks):
                if sim.ticks >= deadline:
                    return
                if repeat and (sim.ticks - gate.start) % stride == 0:
                    seen = observe()
                    if approach and not closed and seen is not None:
                        dist = np.linalg.norm(seen[:2] - ref[:2])
                        if dist <= 0.025:
                            ref[:2] = seen[:2]
                            stats["accepted"] += 1
                            stats["over_1mm"] += int(dist > 0.001)
                            stats["max_change_mm"] = max(
                                stats["max_change_mm"], float(1000 * dist)
                            )
                goal = target_point(move, ref if approach else start, False)
                fraction = min(1.0, (k + 1) / max(1, int(0.72 * ticks)))
                action = end_effector_pose(
                    sim.env,
                    origin + fraction * (goal - origin),
                    gripper=move["gripper"],
                    tool_z=[0, 0, 1],
                    max_delta=0.06,
                )
                sim.step(action, gate)
                commands.append(sim.env.data.ctrl.copy())

    follow(pre["moves"], False)
    if sim.ticks < deadline:
        ref = observe()
        if ref is not None:
            follow(primitive["post"], True)
    while sim.ticks < deadline:
        if repeat and (sim.ticks - gate.start) % stride == 0:
            observe()
        a = sim.env.data.ctrl.copy()
        sim.step(a, gate)
        commands.append(a)
    return stats


def opening_ticks(cfg, arm):
    return {"legacy": 40, "base-six": 6, "legacy-immediate": 0}.get(
        arm, cfg["prefix_ticks"]
    )


def rollout(cfg, out, bank, split, index, color, arm, model):
    legacy = arm.startswith("legacy")
    sim, home, origins, gate, push, commands = begin(
        cfg, out, bank, split, index, color, opening_ticks(cfg, arm)
    )
    try:
        handoff = digest(sim.integration_state())
        end = 2 * cfg["stage_ticks"]
        if legacy:
            execute(model, instruction("place", color), sim, gate, end, commands)
            camera = {}
        else:
            camera = policy(
                sim,
                gate,
                model,
                color,
                end,
                commands,
                cfg["camera_ticks"],
                not arm.endswith("-once"),
            )
        summary = finish(sim, home, origins, gate, push, color)
        summary.update(
            arm=arm,
            bank=bank,
            split=split,
            index=index,
            color=color,
            handoff=handoff,
            camera=camera,
        )
        return summary, np.stack(commands), sim.integration_state()
    finally:
        sim.env.close()
