"""Teacher-off paired first-pick trials with checkpoint-native chunk inference."""

import argparse
import hashlib
import json
import os
from copy import deepcopy
from pathlib import Path

import mujoco
import numpy as np
import torch
from aux_scenes import _sample
from matched_frames import MatchedRenderer
from native_pair_data import window
from native_pair_model import PARENT_SHA, install_adapters, load_parent, restore_adapter
from torch.utils.data import default_collate

from so101_recovery.volo.learned_client import CAMERAS, to_model_units, to_sim_units
from so101_recovery.volo.pick_gate import GATE, GATE_SHA, LAYOUTS, PickScene, PickScore


def layouts(fresh):
    result = [("development", deepcopy(r)) for r in GATE["layouts"] if r["split"] == "development"]
    for i, (dx, dy) in enumerate(((3, 0), (-3, 0), (0, 3), (0, -3), (6, 0), (-6, 0), (0, 6), (0, -6))):
        for a in (0, 1):
            row = deepcopy(LAYOUTS[a])
            red = row["blocks_xy_yaw"]["red_block"]
            red[:2] = [round(red[0] + dx / 1000, 7), round(red[1] + dy / 1000, 7)]
            row.update(id=50000 + 2 * i + a, anchor=a)
            result.append(("retention", row))
    for i in range(fresh):
        seed = int.from_bytes(
            hashlib.sha256(f"recoverarm-native-pairs-v1/fresh/{i}".encode()).digest()[:4], "big"
        )
        result.append(("fresh", _sample(i, seed, 62000 + i, "fresh")))
    return result


@torch.no_grad()
def rollout(policy, pre, post, row, takeover=None, renderer=None):
    sim = PickScene(row["id"], hz=30, width=640, height=480)
    try:
        score = PickScore(float(sim.object_pos(GATE["target"])[2]))
        seed = 900370 + row["id"]
        gen = torch.Generator(device="cuda").manual_seed(seed)
        initial = hashlib.sha256(sim.integration_state().astype("<f8").tobytes()).hexdigest()
        image_hash = command_hash = None
        fingerprint = hashlib.sha256()
        queries = clipped = 0
        while sim.ticks < 240 and score.reason is None:
            if takeover is not None and sim.ticks == 40 and not score.closed and score.max_lift_m < 0.001:
                sim.save_state(takeover)
            obs = renderer.observation(sim) if renderer else sim.observation()
            cams = [obs[n] for n in CAMERAS]
            if image_hash is None:
                image_hash = [hashlib.sha256(im.tobytes()).hexdigest() for im in cams]
            sample = window(to_model_units(obs["observation.state"]), cams, GATE["instruction"])
            inp = pre(default_collate([sample]))
            noise = torch.randn((1, 40, 132), generator=gen, device="cuda")
            decoded = post(policy.predict_action_chunk(inp, noise=noise).float())
            actions = to_sim_units(decoded.cpu().numpy()[0])
            if actions.shape != (40, 6) or not np.isfinite(actions).all():
                raise ValueError("Invalid decoded action")
            queries += 1
            if command_hash is None:
                command_hash = hashlib.sha256(actions.tobytes()).hexdigest()
            for a in actions:
                samples = sim.step(a, score)
                clipped += int(not np.array_equal(a, sim.env.data.ctrl))
                fingerprint.update(sim.env.data.ctrl.astype("<f8").tobytes())
                fingerprint.update(np.asarray(samples, dtype="<f8").tobytes())
                if sim.ticks >= 240 or score.reason:
                    break
        return {
            "layout": row["id"],
            "layout_seed": row["seed"],
            "noise_seed": seed,
            "initial_state_sha256": initial,
            "initial_cameras_sha256": image_hash,
            "first_chunk_sha256": command_hash,
            "trajectory_sha256": fingerprint.hexdigest(),
            "success": score.reason == "lifted_and_held",
            "reason": score.reason or "timeout",
            "max_lift_m": score.max_lift_m,
            "longest_hold_s": score.longest_hold_s,
            "queries": queries,
            "clipped_ticks": clipped,
            "ticks": sim.ticks,
            "teacher_actions": 0,
        }
    finally:
        sim.env.close()


def run(checkpoint, output, adapter, fresh, acquire=0, comparison=None):
    policy, pre, post = load_parent(checkpoint)
    if comparison is not None:
        if adapter or acquire:
            raise ValueError("Use separate invocations for acquisition and matched comparisons")
        output.mkdir(parents=True, exist_ok=False)
        with MatchedRenderer() as renderer:
            assess(policy, pre, post, PARENT_SHA, output / "parent-physics.json", fresh, renderer=renderer)
            head = policy._groot_model.action_head
            install_adapters(head)
            for arm in ("ordinary", "paired", "ordinary-r2", "paired-r2"):
                identity = restore_adapter(head, comparison / arm)
                assess(policy, pre, post, identity, output / f"{arm}-physics.json", fresh, renderer=renderer)
        return
    identity = PARENT_SHA
    if adapter:
        head = policy._groot_model.action_head
        install_adapters(head)
        identity = restore_adapter(head, adapter)
    assess(policy, pre, post, identity, output, fresh, acquire)


def assess(policy, pre, post, identity, output, fresh, acquire=0, renderer=None):
    rows = []
    selected = layouts(fresh)
    if acquire:
        if identity != PARENT_SHA:
            raise ValueError("Acquisition policy must be frozen V3")
        selected = []
        snapshots = output.parent / "snapshots"
        snapshots.mkdir(exist_ok=False)
        for i in range(acquire):
            seed = int.from_bytes(
                hashlib.sha256(f"recoverarm-native-pairs-v1/acquire/{i}".encode()).digest()[:4], "big"
            )
            selected.append(("acquire", _sample(i, seed, 63000 + i, "acquire")))
    for split, layout in selected:
        LAYOUTS[layout["id"]] = layout
        takeover = snapshots / f"{layout['id']}.npz" if acquire else None
        result = rollout(policy, pre, post, layout, takeover, renderer)
        if acquire:
            result["geometry"] = layout
            result["takeover"] = takeover.name if takeover.exists() and not result["success"] else None
        rows.append(dict(cohort=split, **result))
        print(split, result["layout"], result["reason"], round(result["max_lift_m"] * 1000, 1), flush=True)
        package = {
            "parent": PARENT_SHA,
            "identity": identity,
            "gate": GATE_SHA,
            "mujoco": mujoco.__version__,
            "renderer": "osmesa-worker" if renderer else os.environ.get("MUJOCO_GL", "default"),
            "trials": rows,
        }
        partial = output.with_suffix(".tmp")
        partial.write_text(json.dumps(package, indent=2))
        partial.replace(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--fresh", type=int, default=32)
    p.add_argument("--acquire", type=int, default=0)
    p.add_argument("--comparison", type=Path, help="Directory containing the four saved adapters")
    run(**vars(p.parse_args()))
