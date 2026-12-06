"""Measure native GR00T first attempts under the deployed decoder and action clock."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from matched_frames import MatchedRenderer
from native_decoder_fit import (
    apply,
    fixed_noise,
    image_input,
    latent_noise,
    processor_edge,
    select_state,
)
from native_decoder_lessons import commands, scene
from native_pair_data import window
from native_pair_model import PARENT_SHA, load_parent
from torch.utils.data import default_collate

from so101_recovery.volo.learned_client import CAMERAS, to_model_units, to_sim_units
from so101_recovery.volo.pick_gate import GATE, GATE_SHA, LAYOUTS, PickScene, PickScore


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def layouts(split, n, lessons):
    if split == "retention":
        from eval_native_pairs import layouts as previous_layouts

        return [r for cohort, r in previous_layouts(0) if cohort == "retention"][:n]
    if split == "acquisition":
        return [
            r["geometry"]
            for r in json.loads((lessons / "second.json").read_text())["lessons"]
            if "geometry" in r
        ][:n]
    return [scene(split, i) for i in range(n)]


@torch.inference_mode()
def attempt(
    policy,
    pre,
    post,
    renderer,
    row,
    stride,
    crop,
    random_noise,
    save,
    noise_scale=1.0,
    conditioning=None,
    edge=None,
    latent=False,
    execution_knots=None,
):
    layout = row["id"]
    LAYOUTS[layout] = row
    sim = PickScene(layout, hz=30, width=640, height=480)
    try:
        score = PickScore(float(sim.object_pos(GATE["target"])[2]))
        seed = 900370 + layout
        rng = torch.Generator(device="cuda").manual_seed(seed)
        reset = digest(sim.integration_state().astype("<f8"))
        init_rgb = None
        history = []
        queries = []
        while sim.ticks < 240 and not score.reason:
            obs = renderer.observation(sim)
            front, wrist = [obs[k] for k in CAMERAS]
            raw = [digest(front), digest(wrist)]
            if init_rgb is None:
                init_rgb = raw
            if save is not None and len(queries) == 1:
                sim.save_state(save / f"{layout}.npz")
                gate_history = {
                    k: (v.item() if isinstance(v, np.generic) else v) for k, v in vars(score).items()
                }
                (save / f"{layout}.json").write_text(json.dumps(gate_history))
            row_input = window(
                to_model_units(obs["observation.state"]),
                [image_input(front, crop), wrist],
                GATE["instruction"],
            )
            if conditioning is not None:
                conditioning.observe(row_input["observation.images.camera_0"].unsqueeze(0))
            with processor_edge(pre, edge):
                batch = pre(default_collate([row_input]))
            noise = (
                torch.randn((1, 40, 132), generator=rng, device="cuda") if random_noise else fixed_noise(1)
            )
            if latent:
                noise = latent_noise(1)
            native = policy.predict_action_chunk(batch, noise=noise * noise_scale)
            knots = to_sim_units(post(native.float()).cpu().numpy()[0])
            if knots.shape != (40, 6) or not np.isfinite(knots).all():
                raise ValueError("Invalid native action")
            used = execution_knots or (8 if not queries and stride == 4 else 40)
            queries.append(
                {
                    "tick": sim.ticks,
                    "native_action_sha256": digest(native.float().cpu().numpy()),
                    "camera_sha256": raw,
                    "state_sha256": digest(sim.integration_state().astype("<f8")),
                }
            )
            for cmd in commands(knots[:used], sim.env.data.ctrl.copy(), stride):
                sim.step(cmd, score)
                history.append(sim.env.data.ctrl.copy())
                if sim.ticks >= 240 or score.reason:
                    break
        return {
            "layout": layout,
            "seed": row["seed"],
            "initial_state_sha256": reset,
            "initial_cameras_sha256": init_rgb,
            "teacher_actions": 0,
            "success": score.reason == "lifted_and_held",
            "reason": score.reason or "timeout",
            "max_lift_m": score.max_lift_m,
            "hold_s": score.longest_hold_s,
            "ticks": sim.ticks,
            "queries": queries,
            "applied_actions_sha256": digest(np.stack(history)),
        }, np.stack(history)
    finally:
        sim.env.close()


def run(checkpoint, out, split, count, models, lessons, controls=False, snapshots=False, runtime=None):
    out.mkdir(exist_ok=True, parents=True)
    policy, pre, post = runtime or load_parent(checkpoint)
    head = policy._groot_model.action_head
    default_steps = head.num_inference_timesteps
    records = [
        (f.stem, hashlib.sha256(f.read_bytes()).hexdigest(), torch.load(f, weights_only=True)) for f in models
    ]
    names = [r[0] for r in records]
    if len(set(names)) != len(names):
        raise ValueError("Use distinct model filenames for a comparison")
    selected = records[0][2]
    robot = selected["robot"]
    layer = select_state(policy)
    original = (layer.W[robot, :, :6].detach().clone(), layer.b[robot, :6].detach().clone())
    first = head.action_decoder.layer1
    original_first = (
        (first.W[robot].detach().clone(), first.b[robot].detach().clone())
        if any("input_weight" in r[2] for r in records)
        else None
    )
    attention_names = {name for _, _, record in records for name in record.get("attention_factors", {})}
    attention = {name: head.get_submodule(name).weight for name in attention_names}
    base_attention = {name: value.detach().cpu().clone() for name, value in attention.items()}
    runs = [("parent", PARENT_SHA, None)] if controls else []
    if controls and not (
        selected.get("random_noise")
        and selected.get("inference_steps") == default_steps
        and selected["stride"] == 1
        and not selected["crop"]
    ):
        runs.append(("matched-control", PARENT_SHA, None))
    runs += records
    scenes = layouts(split, count, lessons)
    with MatchedRenderer() as renderer, torch.inference_mode():
        for label, identity, package in runs:
            layer.W[robot, :, :6].copy_(original[0])
            layer.b[robot, :6].copy_(original[1])
            if original_first:
                first.W[robot].copy_(original_first[0])
                first.b[robot].copy_(original_first[1])
            for name, weight in attention.items():
                weight.copy_(base_attention[name])
                if package is not None and name in package.get("attention_factors", {}):
                    down, up = package["attention_factors"][name]
                    weight.add_(up.cuda().float() @ down.cuda().float())
            parent = label == "parent"
            stride, crop = (
                (1, False) if parent else ((package or selected)["stride"], (package or selected)["crop"])
            )
            setting = package or selected
            random_noise = parent or setting.get("random_noise", False)
            scale = 1.0 if parent else setting.get("noise_scale", 1.0)
            edge = None if parent else setting.get("image_edge")
            execution_knots = None if parent else setting.get("execution_knots")
            if execution_knots is not None and not 1 <= execution_knots <= 40:
                raise ValueError("Invalid number of native knots to execute")
            latent = False if parent else setting.get("latent_noise", False)
            head.num_inference_timesteps = default_steps if parent else setting.get("inference_steps", 1)
            if package is not None:
                if package["parent"] != PARENT_SHA or package["robot"] != robot:
                    raise ValueError("Mismatched parent or embodiment")
                apply(policy, package, original)
            conditioning = None
            if package is not None and "patch_model" in package:
                from native_visual_conditioning import ConditionedInference

                conditioning = ConditionedInference(policy, checkpoint, package)
            location = out / label
            location.mkdir(exist_ok=True)
            save = location / "snapshots" if snapshots and package is not None else None
            if save:
                save.mkdir(exist_ok=True)
            result = {
                "parent": PARENT_SHA,
                "checkpoint": identity,
                "gate": GATE_SHA,
                "split": split,
                "stride": stride,
                "crop": crop,
                "inference_steps": head.num_inference_timesteps,
                "image_edge": edge,
                "execution_knots": execution_knots,
                "noise": "per-layout Gaussian"
                if random_noise
                else (
                    "fixed latent Gaussian 8049"
                    if latent
                    else ("zero" if scale == 0 else "fixed Gaussian 8049")
                ),
                "trials": [],
            }
            traces = {}
            grounding = nullcontext()
            if package is not None and "native_visual_heads" in package:
                from native_attention_weights import installed_model

                grounding = installed_model(policy, package)
            with grounding:
                for spec in scenes:
                    trial, actions = attempt(
                        policy,
                        pre,
                        post,
                        renderer,
                        spec,
                        stride,
                        crop,
                        random_noise,
                        save,
                        scale,
                        conditioning,
                        edge,
                        latent,
                        execution_knots,
                    )
                    result["trials"].append(trial)
                    traces[str(trial["layout"])] = actions
                    tmp = location / "trials.tmp"
                    tmp.write_text(json.dumps(result, indent=2))
                    tmp.replace(location / "trials.json")
                    print(
                        label,
                        trial["layout"],
                        trial["reason"],
                        round(trial["max_lift_m"] * 1000, 1),
                        flush=True,
                    )
            if conditioning is not None:
                conditioning.close()
            np.savez_compressed(location / "actions.npz", **traces)
            print("TOTAL", label, sum(r["success"] for r in result["trials"]), len(scenes), flush=True)
        layer.W[robot, :, :6].copy_(original[0])
        layer.b[robot, :6].copy_(original[1])
        if original_first:
            first.W[robot].copy_(original_first[0])
            first.b[robot].copy_(original_first[1])
        for name, weight in attention.items():
            weight.copy_(base_attention[name])
        head.num_inference_timesteps = default_steps


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "out"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--split",
        choices=(
            "pilot",
            "test",
            "repeat",
            "acquisition",
            "retention",
            "confirm",
            "confirm_repeat",
            "phase_test",
            "phase_repeat",
            "few_test",
            "few_repeat",
            "feedback_test",
            "feedback_repeat",
            "mlp_confirm",
            "mlp_confirm_repeat",
            "ground_test",
            "ground_repeat",
            "position_test",
            "position_repeat",
            "grid_test",
            "grid_repeat",
            "residual_test",
            "residual_repeat",
            "mass_test",
            "mass_repeat",
            "mass_confirm",
            "mass_confirm_repeat",
            "joint_test",
            "joint_repeat",
        ),
        required=True,
    )
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--models", type=Path, nargs="+", required=True)
    p.add_argument("--lessons", type=Path)
    p.add_argument("--controls", action="store_true")
    p.add_argument("--snapshots", action="store_true")
    run(**vars(p.parse_args()))
