"""Learn both existing SO-101 decoder layers from native DiT action tokens."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from eval_native_decoder import run as evaluate
from matched_frames import MatchedRenderer
from native_decoder_fit import image_input, label_rows, latent_noise, processor_edge
from native_decoder_lessons import commands
from native_decoder_takeovers import collect
from native_pair_data import window
from native_pair_model import PARENT_SHA, load_parent
from torch import nn
from torch.utils.data import default_collate

from so101_recovery.volo.learned_client import CAMERAS, to_model_units, to_sim_units
from so101_recovery.volo.pick_gate import GATE, LAYOUTS, PickScene, PickScore


def home_rows(folder, group, accepted=None):
    records = json.loads((folder / f"{group}.json").read_bytes())["lessons"]
    with MatchedRenderer() as camera:
        for rec in records:
            layout = rec["layout"]
            if not rec.get("stride4_verified") or (accepted is not None and layout not in accepted):
                continue
            file = folder / rec["file"]
            if hashlib.sha256(file.read_bytes()).hexdigest() != rec["sha256"]:
                raise ValueError("Training demonstration hash mismatch")
            LAYOUTS[layout] = rec["geometry"]
            sim = PickScene(layout, hz=30, width=640, height=480)
            try:
                with np.load(file) as data:
                    actions = data["actions"]
                current = sim.integration_state().astype("<f8")
                if hashlib.sha256(current.tobytes()).hexdigest() != rec["initial_state_sha256"]:
                    with np.load(folder / "original-homes.npz") as frozen:
                        source = frozen[str(layout)]
                    if hashlib.sha256(source.tobytes()).hexdigest() != rec["initial_state_sha256"]:
                        raise ValueError("Wrong source state for demonstration")
                    np.testing.assert_array_max_ulp(source, current, maxulp=2)
                    # Cross-platform sin/cos can round a cube quaternion one ULP differently.
                    # Verify the actual demonstrated motion on this worker before admitting it.
                    check = PickScene(layout, hz=30, width=640, height=480)
                    try:
                        gate = PickScore(float(check.object_pos(GATE["target"])[2]))
                        for k, used in ((0, 8), (32, 40), (192, 12)):
                            knots = to_sim_units(actions[k + 3 : k + 4 * used : 4])
                            for action in commands(knots, check.env.data.ctrl.copy(), 4):
                                check.step(action, gate)
                                if gate.reason:
                                    break
                            if gate.reason:
                                break
                        if gate.reason != "lifted_and_held":
                            raise ValueError(f"Worker replay failed on layout {layout}")
                    finally:
                        check.env.close()
                score = PickScore(float(sim.object_pos(GATE["target"])[2]))
                for tick, used in ((0, 8), (32, 40)):
                    obs = camera.observation(sim)
                    yield (
                        (layout, tick, used),
                        window(
                            to_model_units(obs["observation.state"]),
                            [obs[k] for k in CAMERAS],
                            GATE["instruction"],
                            actions[tick + 3 : tick + 160 : 4],
                        ),
                    )
                    if tick == 0:
                        for a in to_sim_units(actions[:32]):
                            sim.step(a, score)
            finally:
                sim.env.close()


@torch.inference_mode()
def encode(runtime, examples, visual=None, optics=False, recorder=None):
    policy, pre, _ = runtime
    core = policy._groot_model
    head = core.action_head
    original_steps = head.num_inference_timesteps
    head.num_inference_timesteps = 1
    captures = []
    hook = head.action_decoder.layer1.register_forward_pre_hook(
        lambda _, args: captures.append(args[0][:, -40:].detach().cpu().float())
    )
    result = []
    try:
        for group in itertools.batched(examples, 1 if optics else 2):
            keys, windows = zip(*group)
            if recorder is not None:
                recorder.labels(windows)
            if optics:
                for row in windows:
                    rgb = row["observation.images.camera_0"].permute(1, 2, 0).mul(255).round().byte().numpy()
                    row["observation.images.camera_0"] = (
                        torch.from_numpy(image_input(rgb, "workcell").copy()).permute(2, 0, 1).float() / 255
                    )
            with processor_edge(pre, 384 if optics else None):
                batch = pre(default_collate(windows))
            if optics and not result:
                grids = batch["image_grid_thw"].reshape(-1, 3).cpu().tolist()
                print("Native high-resolution camera grids", grids, flush=True)
                if min(h * w for _, h, w in grids) <= 16 * 22:
                    raise ValueError("The native camera resolution did not increase")
            _, inp = core.prepare_input(policy._filter_groot_inputs(batch, include_action=True))
            moments = (
                visual(torch.stack([w["observation.images.camera_0"] for w in windows])).cpu()
                if visual
                else None
            )
            eps = latent_noise(len(group)) if optics else torch.zeros((len(group), 40, 132), device="cuda")
            policy.predict_action_chunk(batch, noise=eps)
            if len(captures) != 1:
                raise ValueError("Expected exactly one native flow step")
            x = captures.pop()
            for i, (layout, tick, n) in enumerate(keys):
                row = (
                    layout,
                    tick,
                    x[i, :n].half().clone(),
                    inp.action[i, :n, :6].detach().cpu().float(),
                    int(inp.embodiment_id[i]),
                )
                if recorder is not None:
                    row += recorder.sample(i)
                result.append(row + (moments[i].clone(),) if visual else row)
            if len(result) % 64 == 0:
                print("Encoded", len(result), flush=True)
    finally:
        hook.remove()
        head.num_inference_timesteps = original_steps
    return result


def train(runtime, rows, path, held, misses, stage, parent_rows=None, patch_model=None, deployment=None):
    # Fixed held-out whole scenes and initialization across the three fitted models.
    # The round-two arms continue from the exact same round-one parameters.
    torch.manual_seed(429)
    train_rows = [r for r in rows if r[0] not in held]
    validation = [r for r in rows if r[0] in held]

    def tensors(samples):
        return tuple(torch.cat([r[i] for r in samples]).cuda().float() for i in (2, 3))

    x, y = tensors(train_rows)
    vx, vy = tensors(validation)
    policy = runtime[0]
    head = policy._groot_model.action_head
    first, last = head.action_decoder.layer1, head.action_decoder.layer2
    robots = {r[4] for r in rows}
    if len(robots) != 1:
        raise ValueError("Mixed embodiments")
    robot = robots.pop()
    width = first.b.shape[-1]
    if parent_rows is None:
        mean = x.mean(0)
        # Remove each phase/token mean to expose variation between scenes, then
        # whiten the shared representation with the full training covariance.
        residuals = []
        phases = []
        for length in (8, 40):
            groups = [r[2] for r in train_rows if len(r[2]) == length]
            if groups:
                stack = torch.stack(groups).cuda().float()
                residuals.append((stack - stack.mean(0)).flatten(0, 1))
                phases.append(stack.mean(0) - mean)
        spatial = torch.cat(residuals)
        z = x - mean
        if patch_model is None:
            _, _, v = torch.pca_lowrank(spatial, q=min(128, *spatial.shape), center=False, niter=4)
            _, _, time = torch.pca_lowrank(z, q=48, center=False, niter=4)
            basis = torch.linalg.qr(torch.cat((time, v), dim=1)).Q
        else:
            within = spatial.T @ spatial / len(spatial)
            within.diagonal().add_(0.02)
            directions = torch.linalg.solve(within, torch.cat(phases).T)
            basis = torch.linalg.svd(directions, full_matrices=False).U[:, :32]
        eig, vec = torch.linalg.eigh(torch.cov((z @ basis).T))
        proj = (basis @ vec) / eig.clamp_min(0.0001).sqrt()
    else:
        mean, proj = parent_rows["mean"].cuda(), parent_rows["proj"].cuda()
    z = (x - mean) @ proj
    vz = (vx - mean) @ proj
    if patch_model is not None:

        def coordinates(items):
            return torch.cat([r[5].expand(len(r[2]), -1) for r in items]).cuda()

        z = torch.cat((z, coordinates(train_rows)), dim=1)
        vz = torch.cat((vz, coordinates(validation)), dim=1)
    # Full native width, center the outputs on the training action mean.
    model = nn.Sequential(nn.Linear(z.shape[1], width), nn.ReLU(), nn.Linear(width, 6)).cuda()
    if parent_rows is None:
        with torch.no_grad():
            model[-1].weight.mul_(0.1)
            model[-1].bias.copy_(y.mean(0))
    else:
        model.load_state_dict(parent_rows["state"])
    steps = (
        (3500 if patch_model is not None else 1800)
        if parent_rows is None
        else (1200 if patch_model is not None else 700)
    )
    lr = 0.001 if parent_rows is None else 0.0003
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.001)
    validation_trace = []
    best_state = None
    best = float("inf")
    # Selection uses unseen layouts. The following physics evaluation uses the deployed kernels.
    for step in range(steps + 1):
        if step % 50 == 0:
            with torch.no_grad():
                score = (model(vz) - vy).square().mean().item()
            validation_trace.append([step, score])
            if score < best:
                best = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if step == steps:
            break
        ix = torch.randint(len(z), (384,), device="cuda")
        err = model(z[ix]) - y[ix]
        loss = err.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.load_state_dict(best_state)
    with torch.no_grad():
        w1 = proj @ model[0].weight[:, : proj.shape[1]].T
        b1 = model[0].bias - mean @ w1
        w2 = model[2].weight.T
        b2 = model[2].bias
        linear = vx @ w1 + b1
        if patch_model is not None:
            visual_weight = model[0].weight[:, proj.shape[1] :].T
            linear = linear + coordinates(validation) @ visual_weight
        folded = linear.relu() @ w2 + b2
        torch.testing.assert_close(folded, model(vz), atol=0.002, rtol=0.002)
        package = {
            "parent": PARENT_SHA,
            "robot": robot,
            "stride": 4,
            "crop": False,
            "inference_steps": 1,
            "noise_scale": 0.0,
            "input_weight": w1.cpu(),
            "input_bias": b1.cpu(),
            "weight": (w2 - last.W[robot, :, :6]).cpu(),
            "bias": (b2 - last.b[robot, :6]).cpu(),
        }
    if deployment:
        package.update(deployment)
    if patch_model is not None:
        package.update(patch_model=patch_model, visual_weight=visual_weight.detach().cpu())
    torch.save(package, path)
    torch.save({"mean": mean.cpu(), "proj": proj.cpu(), "state": best_state}, path.with_suffix(".latent"))
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "stage": stage,
                "checkpoint": hashlib.sha256(path.read_bytes()).hexdigest(),
                "parent": PARENT_SHA,
                "validation_layouts": sorted(held),
                "train_layouts": len({r[0] for r in train_rows}),
                "reported_student_misses": sorted(misses),
                "training_tokens": len(z),
                "validation_tokens": len(vz),
                "steps": steps,
                "validation_mse": best,
                "training_trace": validation_trace,
            },
            indent=2,
        )
    )
    print(stage, "validation", best, "training tokens", len(z), flush=True)


def run(checkpoint, data, curriculum, out, visual_weights=None):
    out.mkdir(exist_ok=True, parents=True)
    runtime = load_parent(checkpoint)
    visual = patch_model = None
    if visual_weights:
        from native_visual_conditioning import PatchCondition, load_visual

        patch_model = load_visual(visual_weights)
        visual = PatchCondition(checkpoint, patch_model)
    old_file = out / "original.features"
    if not old_file.is_file():
        aux_ids = None if visual is None else {74000 + i for i in range(192) if i < 32 or i % 8 == 1}
        rows = encode(
            runtime,
            itertools.chain(home_rows(data, "first"), home_rows(curriculum, "curriculum", aux_ids)),
            visual,
        )
        torch.save(rows, old_file)
    old = torch.load(old_file, weights_only=True)
    held = {r[0] for r in old if r[0] >= 74000 and (r[0] - 74000) % 8 == 1}
    first = out / "round1.pt"
    if not first.exists():
        train(runtime, old, first, held, set(), "round1", patch_model=patch_model)
    acquisition = out / "acquisition"
    visit = acquisition / "round1"
    if not (visit / "actions.npz").is_file():
        evaluate(checkpoint, acquisition, "acquisition", 24, [first], data, snapshots=True, runtime=runtime)
    trials = json.loads((visit / "trials.json").read_bytes())
    if trials["checkpoint"] != hashlib.sha256(first.read_bytes()).hexdigest():
        raise ValueError("Wrong acquisition model")
    failed = {r["layout"] for r in trials["trials"] if not r["success"]}
    takeovers = out / "takeovers"
    if not (takeovers / "verified.json").exists():
        collect(visit, data, takeovers)
    extra_file = out / "corrected.features"
    if not extra_file.is_file():
        new = encode(
            runtime,
            itertools.chain(home_rows(data, "second", failed), label_rows(takeovers, "verified", 4, False)),
            visual,
        )
        torch.save(new, extra_file)
    extra = torch.load(extra_file, weights_only=True)
    start = torch.load(first.with_suffix(".latent"), weights_only=True)
    # Give each corrected window four appearances. Match token counts and phase lengths in the replay control.
    pool = [r for r in old if r[0] not in held]
    rng = np.random.default_rng(3287)
    replay = []
    for r in extra:
        same = [t for t in pool if len(t[2]) == len(r[2])]
        replay.append(same[rng.integers(len(same))])
    for label, added in (("round2", extra), ("replay", replay)):
        path = out / f"{label}.pt"
        if not path.is_file():
            train(
                runtime,
                old + added * 4,
                path,
                held,
                failed if label == "round2" else set(),
                label,
                start,
                patch_model,
            )
    paths = [first, out / "round2.pt", out / "replay.pt"]
    for split in ("test", "repeat"):
        if not all((out / split / p.stem / "actions.npz").is_file() for p in paths):
            evaluate(checkpoint, out / split, split, 32, paths, data, controls=True, runtime=runtime)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "data", "curriculum", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--visual-weights", type=Path)
    run(**vars(parser.parse_args()))
