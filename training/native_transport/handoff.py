"""Test a post-grasp teaching program on the native pick policy's reached states."""

import json
from pathlib import Path

import numpy as np
from continual_tasks import TaskScore, new_scene
from native_decoder_lessons import commands
from physical_ai.control import end_effector_pose

HANDOFF = 192
HORIZON = 300


def place_gate(sim):
    return TaskScore(sim, "place", "red", bowl_xy=sim.layout["bowl_xy"])


def advance(sim, gate, tape):
    executed = []
    for action in tape:
        if gate.reason:
            break
        sim.step(action, gate)
        executed.append(sim.env.data.ctrl.copy())
    return executed


def demonstration(sim, gate):
    """Calibrated fixture location is privileged teacher information."""
    x, y, z = sim.tool_pos()
    bx, by = sim.layout["bowl_xy"]
    high = max(z, 0.075)
    program = [
        ((x, y, high), -0.13, 12),
        ((bx, by, high), -0.13, 42),
        ((bx, by, 0.028), -0.13, 23),
        ((bx, by, 0.028), 0.66, 31),
    ]
    actions = []
    for target, gripper, duration in program:
        start = sim.tool_pos().copy()
        for i in range(duration):
            if gate.reason:
                return np.array(actions)
            goal = start + min(1.0, (i + 1) / (0.72 * duration)) * (target - start)
            action = end_effector_pose(
                sim.env, goal, gripper=gripper, tool_z=[0, 0, 1], max_delta=0.06
            )
            actions.extend(advance(sim, gate, [action]))
    return np.array(actions)


def labels(raw):
    padded = np.concatenate((raw, np.repeat(raw[-1:], 160, axis=0)))
    return padded[3:160:4]


def pilot(prior, out):
    results = []
    for i in range(16):
        path = prior / "test" / "a" / str(i) / "parent-place_on_pick"
        row = json.loads(path.with_suffix(".json").read_text())["layout"]
        prefix = np.load(path.with_suffix(".npz"))["actions"][:HANDOFF]
        sim = new_scene(row)
        try:
            gate = place_gate(sim)
            advance(sim, gate, prefix)
            at = {
                "tick": sim.ticks,
                "lift": bool(gate.bilateral_lift),
                "z": float(sim.object_pos("red_block")[2]),
                "tool": sim.tool_pos().tolist(),
            }
            raw = demonstration(sim, gate) if not gate.reason else []
            at["raw"] = bool(gate.metrics()["success"])
        finally:
            sim.env.close()
        sim = new_scene(row)
        try:
            gate = place_gate(sim)
            advance(sim, gate, prefix)
            if len(raw):
                advance(
                    sim, gate, commands(labels(raw)[:27], sim.env.data.ctrl.copy(), 4)
                )
            at["verified"] = bool(gate.metrics()["success"])
            results.append(at)
        finally:
            sim.env.close()
    out.write_text(json.dumps(results))
    print(
        "prior validation homes, number lifted/raw/verified:",
        [sum(r[k] for r in results) for k in ("lift", "raw", "verified")],
    )


if __name__ == "__main__":
    import sys

    pilot(Path(sys.argv[1]), Path(sys.argv[2]))
