"""Refit stock normalized camera attention and stock motor weights on the same learner misses."""

import argparse
import itertools
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from eval_native_decoder import run as evaluate
from native_decoder_fit import label_rows
from native_decoder_mlp import home_rows
from native_grounded_attention import cache_images
from native_pair_model import load_parent
from native_residual_channels import installed
from native_residual_study import record
from native_workcell_decoder import acquisition_lessons, fit


def calibrate(bank, held, route, out):
    torch.manual_seed(89309)
    rows = [r for r in bank if r[2][2] > 0.5]
    valid = torch.tensor([r[0][0] in held for r in rows], device="cuda")
    if valid.sum() != 24:
        raise ValueError("Wrong camera validation cohort")
    tr = torch.where(~valid)[0]
    c = torch.stack([r[1] for r in rows]).cuda().float()
    target = torch.stack([r[2][:2] for r in rows]).cuda() * 2 - 1
    x, y = target.unbind(1)
    target = torch.stack((x, y, x * x, x * y, y * y, x**3, x * x * y, x * y * y, y**3), 1)
    original = route["native_visual_heads"]
    base_key = original["keys"][0].cuda()
    base_w = original["values"][0].cuda()
    base_b = original["value_bias"][0].cuda()
    logits = c @ base_key
    prior = logits.softmax(1)
    values = c @ base_w.T + base_b
    mu = c[tr].flatten(0, 1).mean(0)
    scale = c[tr].flatten(0, 1).std(0).clamp_min(0.03)
    z = (c - mu) / scale
    summaries = (prior[tr, :, None] * z[tr]).sum(1)
    _, _, axes = torch.linalg.svd(summaries - summaries.mean(0), full_matrices=False)
    proj = axes[: min(48, len(tr) - 1)].T.contiguous() / 32
    compressed = z @ proj
    delta_key = torch.nn.Parameter(torch.zeros_like(base_key))
    delta_v = torch.nn.Parameter(torch.zeros(proj.shape[1], 9, device="cuda"))
    delta_b = torch.nn.Parameter(torch.zeros(9, device="cuda"))
    opt = torch.optim.AdamW(
        [{"params": [delta_key], "lr": 0.00012}, {"params": [delta_v, delta_b], "lr": 0.0003}],
        weight_decay=0.04,
    )
    units = target.new_tensor([156.0, 72.0])
    trace = []
    best = float("inf")
    for step in range(601):
        if step % 20 == 0:
            with torch.no_grad():
                w = (proj @ delta_v) / scale[:, None]
                k = base_key + delta_key / scale
                v = base_w.clone()
                v[:9] += w.T
                b = base_b.clone()
                b[:9] += delta_b - mu @ w
                # Match native bfloat16 projections on the uncentered camera tokens.
                tokens = c[valid].bfloat16()
                pv = (tokens @ k.bfloat16()).float().softmax(1)
                vv = (tokens @ v.T.bfloat16()).float() + b
                projected = (pv[:, :, None] * vv).sum(1)
                pred = projected[:, :9] / projected[:, 9:].clamp_min(1e-4)
                errors = ((pred[:, :2] - target[valid, :2]) * units).norm(dim=1)
                error = float(errors.mean())
                trace.append([step, error, float(errors.median())])
                if error < best:
                    best = error
                    torch.save(
                        {
                            **route,
                            "native_visual_heads": {
                                **original,
                                "keys": k[None].cpu(),
                                "values": v[None].cpu(),
                                "value_bias": b[None].cpu(),
                            },
                        },
                        out / "route.pt",
                    )
        if step == 600:
            break
        batch = tr[torch.randint(len(tr), (20,), device="cuda")]
        p = (logits[batch] + z[batch] @ delta_key).softmax(1)
        numerator = values[batch, :, :9] + compressed[batch] @ delta_v + delta_b
        mass = (p * values[batch, :, 9]).sum(1, keepdim=True).clamp_min(1e-4)
        pred = (p[:, :, None] * numerator).sum(1) / mass
        error = pred - target[batch]
        anchor = (prior[batch] * (prior[batch].clamp_min(1e-8).log() - p.clamp_min(1e-8).log())).sum(1).mean()
        loss = (error[:, :2] * units).square().mean() / 25 + 4 * error.square().mean() + 0.08 * anchor
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([delta_key, delta_v, delta_b], 8.0)
        opt.step()
    (out / "fit.json").write_text(
        json.dumps(
            {
                "training_images": len(tr),
                "validation_images": int(valid.sum()),
                "trace": trace,
                "mean_px": best,
            },
            indent=2,
        )
    )
    print(out.name, "native validation", best, flush=True)
    return best


def run(checkpoint, source, initial_context, data, curriculum, out):
    torch.set_num_threads(2)
    out.mkdir(exist_ok=True, parents=True)
    route = torch.load(source / "routing.pt", weights_only=True)
    original = torch.load(initial_context, weights_only=True, mmap=True)
    held = {74000 + i for i in range(192) if i % 8 == 1}
    init_homes = set(range(62000, 62008))
    lessons, _ = acquisition_lessons(curriculum, out, held | init_homes)
    admitted = json.loads((source / "takeovers" / "verified.json").read_bytes())
    misses = {r["layout"] for r in admitted["lessons"]}
    trials = json.loads((source / "acquisition" / "round1" / "trials.json").read_bytes())
    if misses != {r["layout"] for r in trials["trials"] if not r["success"]} or len(misses) != 54:
        raise ValueError("Wrong native mass-normalized acquisition record")
    runtime = load_parent(checkpoint)

    def correction_rows():
        return itertools.chain(
            home_rows(lessons, "second", misses), label_rows(source / "takeovers", "verified", 4, False)
        )

    new_context = out / "corrections.context"
    if not new_context.exists():
        with installed(runtime[0], {"vision_amplitude": route["residual_channels"]["vision_amplitude"]}):
            cache_images(runtime, ((k, w) for k, w in correction_rows() if k[2] == 40), new_context)
    extra = torch.load(new_context, weights_only=True, mmap=True)
    old_train = [r for r in original if r[0][0] not in held and r[2][2] > 0.5]
    rng = np.random.default_rng(804991)
    replay_images = [old_train[rng.integers(len(old_train))] for r in extra if r[2][2] > 0.5]
    for name, new in (("round2", extra), ("replay", replay_images)):
        folder = out / (name + "-vision")
        folder.mkdir(exist_ok=True)
        if not (folder / "fit.json").exists():
            calibrate(original + new, held, route, folder)
    best = json.loads((out / "round2-vision" / "fit.json").read_bytes())["mean_px"]
    if best > 2.16:
        print("Camera criterion not reached", best, flush=True)
        return
    for name in ("round2", "replay"):
        snapshot = out / (name + ".pt")
        if snapshot.with_suffix(".json").exists():
            continue
        fitted = torch.load(out / (name + "-vision") / "route.pt", weights_only=True)
        old = record(
            runtime,
            itertools.chain(home_rows(data, "first", init_homes), home_rows(curriculum, "curriculum", held)),
            fitted,
        )
        if name == "round2":
            added = record(runtime, correction_rows(), fitted)
            torch.save([len(r[2]) for r in added], out / "new-lengths.pt")
        else:
            pool = [r for r in old if r[0] not in held]
            added = []
            for length in torch.load(out / "new-lengths.pt", weights_only=True):
                options = [r for r in pool if len(r[2]) == length]
                added.append(options[rng.integers(len(options))])
        fit(
            checkpoint,
            old + added,
            held,
            {"robot": old[0][4], "deployment": fitted},
            snapshot,
            name,
            misses if name == "round2" else set(),
        )
    for dest, src in (("round1", "round1"), ("motor-only", "round2")):
        shutil.copyfile(source / (src + ".pt"), out / (dest + ".pt"))
    models = [out / (arm + ".pt") for arm in ("round1", "round2", "replay", "motor-only")]
    for split in ("joint_test", "joint_repeat"):
        if not all((out / split / arm.stem / "actions.npz").exists() for arm in models):
            evaluate(checkpoint, out / split, split, 32, models, lessons, runtime=runtime, controls=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "source", "initial_context", "data", "curriculum", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
