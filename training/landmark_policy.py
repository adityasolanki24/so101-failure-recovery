"""Fit an instruction-indexed sequence of Cartesian targets in learned reference frames."""

from collections import Counter

import cv2
import numpy as np
from continual_tasks import COLORS, HZ, TASKS, instruction
from physical_ai.control import end_effector_pose


def decode_prompt(prompt):
    for task in TASKS:
        for color in COLORS:
            if prompt == instruction(task, color):
                return task, color
    raise ValueError(f"Unsupported instruction {prompt!r}")


def pixel(rgb, color):
    channels = rgb.astype(np.int16)
    axis = {"red": 0, "blue": 2}[color]
    signal = channels[:, :, axis]
    mask = signal > 55
    for i in range(3):
        if i != axis:
            mask &= signal > 1.55 * channels[:, :, i]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if count < 2:
        return None
    biggest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    if stats[biggest, cv2.CC_STAT_AREA] < 40:
        return None
    y, x = np.nonzero(labels == biggest)
    return [float(np.mean(x)), float(np.mean(y))]


def fit_sensor(lessons):
    if not lessons:
        raise ValueError("At least one verified demonstration is required")
    xy = np.array([r["pixel"] for r in lessons])
    xyz = np.array([r["target"] for r in lessons])
    center = xy.mean(axis=0)
    scale = xy.std(axis=0).clip(1)
    design = (xy - center) / scale
    mean = xyz.mean(axis=0)
    coef = np.linalg.solve(
        design.T @ design + 0.001 * np.eye(2), design.T @ (xyz - mean)
    )
    return {
        "center": center.tolist(),
        "scale": scale.tolist(),
        "coef": coef.tolist(),
        "mean": mean.tolist(),
    }


def locate(sensor, xy):
    return (np.asarray(xy) - sensor["center"]) / sensor["scale"] @ np.asarray(
        sensor["coef"]
    ) + sensor["mean"]


def align(examples, key, blend=False):
    # Goal checks can end the last demonstration early. The longest verified tape
    # contains every recorded phase; shorter tapes contribute at the phases they reached.
    length = max(len(e[key]) for e in examples)
    result = []
    for i in range(length):
        available = [e for e in examples if len(e[key]) > i]
        poses = np.array([e[key][i] for e in available])
        ref = np.array([e["start"] if key == "pre" else e["target"] for e in available])
        # Compare the two candidate frames using squared residuals about their means.
        direct = poses[:, :3]
        relative = direct - ref
        wins = relative.var(axis=0) + 1e-12 < direct.var(axis=0)
        slope = wins.astype(int)
        offset = np.where(wins, relative.mean(0), direct.mean(0))
        if blend:
            centered = ref - ref.mean(axis=0)
            variance = (centered**2).sum(axis=0)
            cov = (centered * (direct - direct.mean(axis=0))).sum(axis=0)
            slope = np.clip(
                np.divide(cov, variance, out=np.zeros(3), where=variance > 1e-12), 0, 1
            )
            offset = (direct - slope * ref).mean(axis=0)
        result.append(
            {
                "frame": slope.tolist(),
                "offset": offset.tolist(),
                "absolute": direct.mean(axis=0).tolist(),
                "gripper": float(np.median(poses[:, 3])),
                "seconds": float(np.median(poses[:, 4])),
            }
        )
    return result


def fit(lessons, world=False, blend=False):
    model = {"sensor": fit_sensor(lessons), "tasks": {}, "world": world}
    for task in TASKS:
        group = [r for r in lessons if r["task"] == task]
        if not group:
            continue
        # The teacher may take a longer clearance path at low starting heights.
        # Learn the path-length choice from the measured starting heights.
        prefix = {}
        for length in sorted(Counter(len(x["pre"]) for x in group)):
            subset = [r for r in group if len(r["pre"]) == length]
            prefix[str(length)] = {
                "heights": [r["start"][2] for r in subset],
                "moves": align(subset, "pre", blend),
            }
        model["tasks"][task] = {"prefixes": prefix, "post": align(group, "post", blend)}
    return model


def target_point(move, reference, world):
    if world:
        return np.asarray(move["absolute"])
    return np.asarray(move["offset"]) + np.asarray(move["frame"]) * reference


def execute(model, prompt, sim, judge, deadline, actions):
    """Read overhead RGB and arm kinematics only. Judge receives actions through the environment."""
    task, color = decode_prompt(prompt)
    primitive = model["tasks"][task]
    start = sim.tool_pos().copy()
    prefix = min(
        primitive["prefixes"].values(),
        key=lambda k: min(abs(z - start[2]) for z in k["heights"]),
    )

    def follow(moves, reference):
        for move in moves:
            origin = sim.tool_pos().copy()
            goal = target_point(move, reference, model["world"])
            ticks = round(move["seconds"] * HZ)
            for i in range(ticks):
                if judge.reason or sim.ticks >= deadline:
                    return
                fraction = min(1.0, (i + 1) / max(1, int(0.72 * ticks)))
                action = end_effector_pose(
                    sim.env,
                    origin + fraction * (goal - origin),
                    gripper=move["gripper"],
                    tool_z=[0, 0, 1],
                    max_delta=0.06,
                )
                sim.step(action, judge)
                actions.append(sim.env.data.ctrl.copy())

    follow(prefix["moves"], start)
    if judge.reason or sim.ticks >= deadline:
        return
    xy = pixel(sim.frames()["overhead"], color)
    if xy is not None:
        follow(primitive["post"], locate(model["sensor"], xy))
    # Keep monitoring under the final command through the same trial deadline.
    while not judge.reason and sim.ticks < deadline:
        action = sim.env.data.ctrl.copy()
        sim.step(action, judge)
        actions.append(action)
