"""Select native decoder weight updates by physical validation on held-out learner states."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from native_decoder_lessons import commands
from native_decoder_takeovers import restore
from safetensors import safe_open

from so101_recovery.volo.learned_client import to_sim_units
from so101_recovery.volo.pick_gate import LAYOUTS, PickScene


def fit_delta(post, homes, old, prior, alpha, anchor, closure):
    xs = []
    ys = []
    weights = []
    for r, kind in [(r, "post") for r in post] + [(r, "home") for r in homes] + [(r, "old") for r in old]:
        x = r["x"].double()
        baseline = r["base"].double() + x @ prior["weight"].double() + prior["bias"].double()
        weight = torch.ones(len(x), dtype=torch.float64)
        if kind == "home":
            residual = torch.zeros_like(baseline)
            weight *= anchor
        else:
            residual = r["target"].double() - baseline
            if kind == "old":
                weight *= 0.15
            if len(x) == 40:
                weight[14:33] *= closure
        xs.append(x)
        ys.append(residual)
        weights.append(weight)
    x = torch.cat(xs)
    y = torch.cat(ys)
    v = torch.cat(weights)
    m = (v @ x) / v.sum()
    ym = (v @ y) / v.sum()
    scale = x.std(0, unbiased=False).clamp_min(0.025)
    z = (x - m) / scale
    g = z.T @ (z * v[:, None])
    g.diagonal().add_(len(x) * alpha)
    w = torch.linalg.solve(g, z.T @ ((y - ym) * v[:, None])) / scale[:, None]
    return w.float(), (ym - m @ w).float()


def score_layout(args):
    geometry, snapshots, layout, knots, baseline_actions = args
    LAYOUTS[layout] = geometry
    env = PickScene(layout, hz=30, width=640, height=480)
    try:
        outcomes = []
        reconstruction = None
        for name, k in knots.items():
            score = restore(env, snapshots, layout)
            cmd = commands(k, env.env.data.ctrl.copy(), 4)
            if name == "prior":
                orig = baseline_actions[env.ticks : env.ticks + len(cmd)]
                clipped = np.clip(cmd[: len(orig)], env.env.action_space.low, env.env.action_space.high)
                reconstruction = np.rad2deg(np.abs(orig - clipped)).mean(0).tolist()
            for a in cmd:
                env.step(a, score)
                if score.reason or env.ticks >= 240:
                    break
            outcomes.append(
                (
                    name,
                    score.reason == "lifted_and_held",
                    float(score.longest_hold_s),
                    float(score.max_lift_m),
                )
            )
        return layout, outcomes, reconstruction
    finally:
        env.env.close()


def run(checkpoint, previous, scale, out, workers=4):
    torch.set_num_threads(3)
    out.mkdir(parents=True, exist_ok=True)
    prior = torch.load(previous, weights_only=True)
    old = torch.load(previous.with_suffix(".features"), weights_only=True)
    new = torch.load(scale / "new.features", weights_only=True)
    post = [r for r in new if r["tick"] == 0 and len(r["x"]) == 40]
    homes = [r for r in new + old if len(r["x"]) == 8]
    if len({r["layout"] for r in post}) != len(post):
        raise ValueError("Multiple second-query windows for a layout")
    visit = scale / "acquisition" / "round2"
    doc = json.loads((visit / "trials.json").read_bytes())
    if hashlib.sha256(previous.read_bytes()).hexdigest() != doc["checkpoint"]:
        raise ValueError("Wrong acquisition policy")
    failed = {r["layout"] for r in doc["trials"] if not r["success"]}
    if any(r["layout"] not in failed for r in post):
        raise ValueError("Control data contaminated the corrections")
    # Select on approximately a quarter of the independent, newly acquired
    # learner states. Every original-layout holdout is excluded from the fit.
    held = {
        r["layout"]
        for r in post
        if int.from_bytes(hashlib.sha256(f"physics/{r['layout']}".encode()).digest()[:4], "big") % 4 == 0
    }
    train = [r for r in post if r["layout"] not in held]
    val = [r for r in post if r["layout"] in held]
    if len(val) < 12:
        raise ValueError("Too few physically verified held-out learner states")
    homes_train = [r for r in homes if r["layout"] not in held]
    statistics = next(checkpoint.glob("policy_postprocessor*safe*"))
    with safe_open(statistics, framework="pt") as s:
        lo, hi = s.get_tensor("action.min"), s.get_tensor("action.max")
    candidates = {"prior": (torch.zeros_like(prior["weight"]), torch.zeros_like(prior["bias"]))}
    settings = {}
    for alpha in (0.0001, 0.002, 0.04):
        for anchor in (3.0, 60.0):
            for contact in (1.0, 8.0):
                key = f"a{alpha}-h{anchor}-c{contact}"
                settings[key] = (alpha, anchor, contact)
                candidates[key] = fit_delta(train, homes_train, old, prior, alpha, anchor, contact)
    # The cached one-step readout is a local model of the deployed decoder.
    # Validate the selected weights again in the full GPU policy from home.
    geometries = {
        r["layout"]: r["geometry"]
        for r in json.loads((scale / "lessons/second.json").read_bytes())["lessons"]
    }
    probes = {
        "teacher-all": (0, 1, 2, 3, 4, 5),
        "teacher-grip": (5,),
        "teacher-pan": (0,),
        "teacher-shoulder-elbow": (1, 2),
        "teacher-arm": (0, 1, 2, 3, 4),
    }
    jobs = []
    with np.load(visit / "actions.npz") as recorded:
        for r in val:
            x = r["x"].float()
            p = r["base"] + x @ prior["weight"] + prior["bias"]
            knots = {}
            for k, (w, b) in candidates.items():
                motor = (p + x @ w + b + 1) * 0.5 * (hi - lo) + lo
                knots[k] = to_sim_units(motor.numpy())
            for name, axes in probes.items():
                mixed = p.clone()
                mixed[:, axes] = r["target"][:, axes]
                knots[name] = to_sim_units(((mixed + 1) * 0.5 * (hi - lo) + lo).numpy())
            jobs.append(
                (geometries[r["layout"]], visit / "snapshots", r["layout"], knots, recorded[str(r["layout"])])
            )
    results = {k: [] for k in (*candidates, *probes)}
    errs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for layout, outcomes, reconstruction in pool.map(score_layout, jobs):
            errs.append(reconstruction)
            for k, success, hold, lift in outcomes:
                results[k].append({"layout": layout, "success": success, "hold_s": hold, "max_lift_m": lift})

    # The existing learner is a candidate so a worse validation update can lose.
    def rank(name):
        rows = results[name]
        return (
            -sum(r["success"] for r in rows),
            -np.mean([min(r["hold_s"], 0.4) for r in rows]),
            -np.mean([min(r["max_lift_m"], 0.03) for r in rows]),
            name != "prior",
            name,
        )

    choice = min(candidates, key=rank)
    w, b = candidates[choice]
    # Keep the exact physically selected fit frozen; do not refit on validation.
    package = {**prior, "weight": prior["weight"] + w, "bias": prior["bias"] + b}
    target = out / "physical.pt"
    torch.save(package, target)
    receipt = {
        "source": doc["checkpoint"],
        "checkpoint": hashlib.sha256(target.read_bytes()).hexdigest(),
        "selected": choice,
        "verified_postquery_training": len(train),
        "validation_layouts": sorted(held),
        "selected_settings": settings.get(choice),
        "baseline_reconstruction_mae_degrees": np.mean(errs, axis=0).tolist(),
        "validation": {k: results[k] for k in candidates},
        "teacher_substitutions_on_acquisition_only": {k: results[k] for k in probes},
    }
    (out / "physical.json").write_text(json.dumps(receipt, indent=2))
    print(
        "Physical selection",
        choice,
        [(k, sum(r["success"] for r in results[k])) for k in sorted(results)],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "previous", "scale", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
