"""Fit a goal-relative Cartesian movement to the same native post-grasp corrections."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from continual_tasks import new_scene
from episodes import digest, read, write
from handoff import advance, place_gate
from matched_frames import MatchedRenderer
from physical_ai.control import end_effector_pose
from run_tracker import publish
from transport_audit import paired

HORIZON = 108
LOOKAHEAD = 8
BANKS = ("a", "b")


def locate_bowl(rgb):
    """Match the known disk silhouette within the calibrated overhead workcell."""
    height, width = rgb.shape[:2]
    if (height, width) != (480, 640):
        raise ValueError("Unexpected overhead camera resolution")
    focal = (height / 2) / np.tan(np.deg2rad(46 / 2))
    meters = (0.62 - 0.001) / focal
    radius = 0.05 / meters
    side = int(np.ceil(radius + 8))
    y, x = np.mgrid[-side : side + 1, -side : side + 1]
    r = np.hypot(x, y)
    disk = (r <= radius).astype(np.float32)
    rim = ((r > radius + 2) & (r <= radius + 7)).astype(np.float32)
    kernel = disk / disk.sum() - rim / rim.sum()
    color = rgb.astype(np.int16)
    light = (
        (color.min(2) > 105)
        & (color.max(2) - color.min(2) < 39)
        & (color[:, :, 0] >= color[:, :, 2] - 1)
    )
    score = cv2.filter2D(light.astype(np.float32), -1, kernel)
    v, u = np.indices(score.shape)
    world_x = 0.2 - (v - (height - 1) / 2) * meters
    world_y = -(u - (width - 1) / 2) * meters
    allowed = (world_x >= 0.174) & (world_x <= 0.266) & (abs(world_y) <= 0.146)
    v, u = np.unravel_index(np.argmax(np.where(allowed, score, -np.inf)), score.shape)
    if score[v, u] < 0.13:
        return None
    return np.array([world_x[v, u], world_y[v, u]])


def example(path):
    record = read(path)
    row = record["layout"]
    with np.load(path.with_suffix(".npz")) as z:
        bowl = locate_bowl(z["front"])
        prefix, actions = z["prefix"], z["actions"]
    if bowl is None:
        raise ValueError("No training bowl visible")
    sim = new_scene(row)
    try:
        gate = place_gate(sim)
        advance(sim, gate, prefix)
        if digest(sim.integration_state()) != record["handoff"]:
            raise ValueError("Different teaching handoff")
        start = sim.tool_pos().copy()
        poses = []
        for a in actions:
            sim.step(a, gate)
            poses.append(sim.tool_pos().copy())
        if not gate.metrics()["success"]:
            raise ValueError("Different demonstration outcome")
        idx = np.minimum(np.arange(HORIZON), len(poses) - 1)
        return start, bowl, np.stack(poses)[idx], actions[idx, 5]
    finally:
        sim.env.close()


def fit(prior, bank, out):
    files = [
        p
        for p in sorted((prior / "teaching" / bank).glob("*.json"))
        if read(p)["accepted"]
    ]
    if len(files) != 8:
        raise ValueError("Expected eight verified training trajectories")
    starts, bowls, poses, jaws = map(
        np.stack, zip(*(example(p) for p in files), strict=True)
    )
    movement = bowls - starts[:, :2]
    fraction = (
        np.einsum("bd,btd->t", movement, poses[:, :, :2] - starts[:, None, :2])
        / np.square(movement).sum()
    )
    z0 = starts[:, 2]
    centered = z0 - z0.mean()
    slope = (centered[:, None] * poses[:, :, 2]).sum(0) / (centered @ centered + 0.0001)
    model = {
        "fraction": np.clip(fraction, 0, 1.08).tolist(),
        "height": poses[:, :, 2].mean(0).tolist(),
        "slope": np.clip(slope, 0, 1).tolist(),
        "initial_height": float(z0.mean()),
        "grip": jaws.mean(0).tolist(),
        "fixed_goal": bowls.mean(0).tolist(),
        "lessons": [read(p)["layout"]["id"] for p in files],
    }
    write(out / "frame" / f"{bank}.json", model)
    return model


def trial(sim, gate, model, destination):
    start = sim.tool_pos().copy()
    tape = []
    for t in range(HORIZON):
        if gate.reason:
            break
        k = min(t + LOOKAHEAD, HORIZON - 1)
        xy = start[:2] + model["fraction"][k] * (destination - start[:2])
        z = model["height"][k] + model["slope"][k] * (
            start[2] - model["initial_height"]
        )
        action = end_effector_pose(
            sim.env,
            [*xy, z],
            gripper=model["grip"][t],
            tool_z=[0, 0, 1],
            max_delta=0.06,
        )
        tape.extend(advance(sim, gate, [action]))
    return np.asarray(tape).reshape(-1, 6)


def check(row, prefix, expected, model, camera, folder):
    records = {}
    for arm in ("visual", "fixed"):
        sim = new_scene(row)
        try:
            gate = place_gate(sim)
            advance(sim, gate, prefix)
            if digest(sim.integration_state()) != expected:
                raise ValueError("Different test handoff")
            observed = None
            if arm == "visual" and not gate.reason:
                observed = locate_bowl(
                    camera.observation(sim)["observation.images.overhead"]
                )
            dest = np.array(model["fixed_goal"]) if observed is None else observed
            actions = trial(sim, gate, model, dest)
            records[arm] = {
                "success": bool(gate.metrics()["success"]),
                "metrics": gate.metrics(),
                "observed_goal": None if observed is None else observed.tolist(),
                "actions_sha256": digest(actions),
            }
            folder.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(folder / f"{arm}.npz", actions=actions)
        finally:
            sim.env.close()
        sim = new_scene(row)
        try:
            gate = place_gate(sim)
            advance(sim, gate, prefix)
            advance(sim, gate, actions)
            if gate.metrics() != records[arm]["metrics"]:
                raise ValueError("Goal-relative replay differed")
        finally:
            sim.env.close()
    return records


def main(prior, wait):
    models = {b: fit(prior, b, prior) for b in BANKS}
    write(prior / "frame" / "frozen.json", {"banks": list(models), "indices": [16, 31]})
    rows = []
    with MatchedRenderer() as camera:
        for i in range(16, 32):
            for bank in BANKS:
                base = prior / "test" / bank / str(i)
                while wait and not (base / "complete.json").exists():
                    time.sleep(3)
                native = read(base / "new_fit.json")
                prefix = np.load(base / "shared.npz")["prefix"]
                folder = prior / "frame" / "test" / bank / str(i)
                result = check(
                    native["layout"],
                    prefix,
                    native["handoff"],
                    models[bank],
                    camera,
                    folder,
                )
                for arm in ("new_fit", "parent", "teacher"):
                    result[arm] = read(base / f"{arm}.json")["metrics"]
                row = {
                    "layout": native["layout"]["id"],
                    "bank": bank,
                    "index": i,
                    "arms": result,
                }
                write(folder / "result.json", row)
                rows.append(row)
                if len(rows) % 4 == 0:
                    publish(
                        prior,
                        "evaluate",
                        "running",
                        "Compared the visual and fixed destinations on reserved layouts",
                        round_id=3,
                        done=len(rows),
                        total=32,
                        unit="reserved layouts",
                    )
    scores = {
        arm: np.array(
            [[r["arms"][arm]["success"] for r in rows if r["bank"] == b] for b in BANKS]
        )
        for arm in ("visual", "fixed", "new_fit", "parent", "teacher")
    }
    summary = {
        "counts": {a: v.sum(1).tolist() for a, v in scores.items()},
        "paired": {
            a: paired(scores["visual"], scores[a]) for a in scores if a != "visual"
        },
        "trials": rows,
        "replayed": 2 * len(rows),
    }
    write(prior / "frame" / "scorecard.json", summary)
    print(summary["counts"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prior", type=Path)
    p.add_argument("--wait", action="store_true")
    args = p.parse_args()
    main(args.prior, args.wait)
