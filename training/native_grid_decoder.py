"""Teach GR00T's position-aware visual attention and its native motor decoder from its own missed picks."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from eval_native_decoder import run as evaluate
from native_attention_weights import installed
from native_decoder_fit import label_rows
from native_decoder_mlp import encode, home_rows
from native_decoder_takeovers import collect
from native_grid_attention import GridValues, grid_values, recipe
from native_pair_model import load_parent
from native_workcell_decoder import acquisition_lessons, fit


def collect_tokens(runtime, rows):
    blank = recipe(torch.zeros(2048))
    with installed(runtime[0]._groot_model.action_head, blank), GridValues(runtime[0]) as record:
        return encode(runtime, rows, optics=True, recorder=record)


def learn_key(rows, held, previous):
    torch.manual_seed(9810)
    visible = [r for r in rows if r[6][2] > 0.5]
    train = torch.tensor([i for i, r in enumerate(visible) if r[0] not in held], device="cuda")
    val = torch.tensor([i for i, r in enumerate(visible) if r[0] in held and len(r[2]) == 40], device="cuda")
    x = torch.stack([r[5] for r in visible]).cuda().float()
    xy = torch.stack([r[6][:2] for r in visible]).cuda()
    scale = x[train].flatten(0, 1).std(0).clamp_min(0.02)
    # Center each image because a softmax key is invariant to a constant logit.
    z = (x - x.mean(1, keepdim=True)) / scale
    grid = (grid_values(x.device)[:192, :2] + 1) / 2
    dist = ((grid - xy[:, None]) * xy.new_tensor([16.0, 12.0])).square().sum(-1)
    tar = (-dist / 0.9).softmax(1)
    tar = torch.cat((tar, torch.zeros_like(tar)), 1)
    key = torch.nn.Parameter(torch.zeros_like(scale) if previous is None else previous.cuda() * scale)
    opt = torch.optim.AdamW([key], lr=0.00035, weight_decay=0.01)
    trace = []
    best = float("inf")
    for step in range(1001):
        if step % 50 == 0:
            with torch.no_grad():
                p = (z[val] @ key).softmax(1)
                pred = p[:, :192] @ grid
                e = ((pred - xy[val]) * xy.new_tensor([312.0, 144.0])).norm(dim=-1)
                score = float(e.mean())
                trace.append([step, score, float(e.median()), float(p[:, 192:].sum(1).mean())])
                if score < best:
                    best = score
                    selected = (key / scale).detach().cpu().clone()
        if step == 1000:
            break
        idx = train[torch.randint(len(train), (20,), device="cuda")]
        logits = z[idx] @ key
        center = logits.softmax(1)[:, :192] @ grid
        loss = -(tar[idx] * logits.log_softmax(1)).sum(1).mean() + 64 * (center - xy[idx]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return selected, trace


def train(checkpoint, rows, held, path, stage, misses, previous=None):
    key, trace = learn_key(rows, held, previous)
    grid = grid_values("cuda")
    selected = key.cuda().bfloat16()
    bank = []
    for batch in itertools.batched(rows, 24):
        x = torch.stack([r[5] for r in batch]).cuda().bfloat16()
        p = (x @ selected).float().softmax(1)
        summaries = (p @ grid.bfloat16().float()).bfloat16().float().cpu()
        for r, u in zip(batch, summaries, strict=True):
            bank.append(r[:5] + (u,))
    deploy = {
        "grid_values": True,
        "native_visual_heads": recipe(key),
        "crop": "workcell",
        "image_edge": 384,
        "noise_scale": 1.0,
        "latent_noise": True,
    }
    fit(checkpoint, bank, held, {"robot": rows[0][4], "deployment": deploy}, path, stage, misses)
    receipt = path.with_suffix(".json")
    doc = json.loads(receipt.read_bytes())
    doc.update(
        attention_validation=trace,
        visible_training_windows=sum(r[0] not in held and r[6][2].item() > 0.5 for r in rows),
    )
    receipt.write_text(json.dumps(doc, indent=2))


def run(checkpoint, data, curriculum, out):
    out.mkdir(exist_ok=True, parents=True)
    runtime = load_parent(checkpoint)
    oldfile = out / "original.context"
    held = {74000 + i for i in range(192) if i % 8 == 1}
    first16 = set(range(62000, 62016))
    if not oldfile.exists():
        old = collect_tokens(
            runtime,
            itertools.chain(home_rows(data, "first", first16), home_rows(curriculum, "curriculum", held)),
        )
        torch.save(old, oldfile)
    old = torch.load(oldfile, weights_only=True, mmap=True)
    first = out / "round1.pt"
    if not first.with_suffix(".json").exists():
        train(checkpoint, old, held, first, "round1", first16)
    lessons, count = acquisition_lessons(curriculum, out, {r[0] for r in old})
    visit = out / "acquisition" / "round1"
    if not (visit / "actions.npz").exists():
        evaluate(
            checkpoint,
            out / "acquisition",
            "acquisition",
            count,
            [first],
            lessons,
            snapshots=True,
            runtime=runtime,
        )
    doc = json.loads((visit / "trials.json").read_bytes())
    if doc["checkpoint"] != hashlib.sha256(first.read_bytes()).hexdigest():
        raise ValueError("Acquisition weights changed")
    failed = {r["layout"] for r in doc["trials"] if not r["success"]}
    fixes = out / "takeovers"
    if not (fixes / "verified.json").exists():
        collect(visit, lessons, fixes)
    newfile = out / "new.context"
    if not newfile.exists():
        fresh = collect_tokens(
            runtime,
            itertools.chain(home_rows(lessons, "second", failed), label_rows(fixes, "verified", 4, False)),
        )
        torch.save(fresh, newfile)
    new = torch.load(newfile, weights_only=True, mmap=True)
    initial = torch.load(first, weights_only=True)["native_visual_heads"]["keys"][0]
    pool = [r for r in old if r[0] not in held]
    rng = np.random.default_rng(828)
    replay = []
    for r in new:
        candidates = [s for s in pool if len(s[2]) == len(r[2]) and bool(s[6][2]) == bool(r[6][2])]
        if not candidates:
            candidates = [s for s in pool if len(s[2]) == len(r[2])]
        replay.append(candidates[rng.integers(len(candidates))])
    for name, added in (("round2", new), ("replay", replay)):
        path = out / f"{name}.pt"
        if not path.with_suffix(".json").exists():
            train(checkpoint, old + added, held, path, name, failed if name == "round2" else set(), initial)
    paths = [first, out / "round2.pt", out / "replay.pt"]
    for split in ("grid_test", "grid_repeat"):
        if not all((out / split / p.stem / "actions.npz").exists() for p in paths):
            evaluate(checkpoint, out / split, split, 32, paths, lessons, controls=True, runtime=runtime)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "data", "curriculum", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
