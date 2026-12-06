"""Train native visual-attention projections and decoder jointly on phase-aligned action chunks."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from eval_native_decoder import run as evaluate
from native_decoder_fit import fixed_noise, image_input, label_rows
from native_decoder_mlp import home_rows
from native_decoder_takeovers import collect
from native_pair_model import (
    PARENT_SHA,
    AdaptedLinear,
    cached_features,
    load_parent,
    velocity,
)
from prepare_vlm_readout import visible_label
from torch import nn
from torch.utils.data import default_collate


@torch.inference_mode()
def encode(runtime, examples):
    policy, pre, _ = runtime
    rows = []
    for group in itertools.batched(examples, 2):
        keys, windows = zip(*group)
        coords = []
        for w in windows:
            rgb = w["observation.images.camera_0"].permute(1, 2, 0).mul(255).round().byte().numpy()
            x, y, area = visible_label(rgb)
            coords.append(torch.tensor([(x - 320) / 96, (y - 240) / 96, float(area >= 120)]))
            w["observation.images.camera_0"] = (
                torch.from_numpy(image_input(rgb, True).copy()).permute(2, 0, 1).float() / 255
            )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            b = cached_features(policy, pre(default_collate(windows)))
        for i, (layout, tick, n) in enumerate(keys):
            rows.append((layout, n, {k: v[i].detach().cpu().clone() for k, v in b.items()}, coords[i]))
        if len(rows) % 64 == 0:
            print("Cached", len(rows), flush=True)
    return rows


class ActiveDecoder(nn.Module):
    def __init__(self, original, initial):
        super().__init__()
        robot = initial["robot"]
        self.w1 = nn.Parameter(
            initial.get("input_weight", original.layer1.W[robot]).detach().cuda().float().clone()
        )
        self.b1 = nn.Parameter(
            initial.get("input_bias", original.layer1.b[robot]).detach().cuda().float().clone()
        )
        w2 = original.layer2.W[robot, :, :6].detach() + initial["weight"].cuda()
        b2 = original.layer2.b[robot, :6].detach() + initial["bias"].cuda()
        self.w2 = nn.Parameter(w2.float().clone())
        self.b2 = nn.Parameter(b2.float().clone())
        self.aux = nn.Linear(len(self.b1), 2, device="cuda")
        if "aux" in initial:
            self.aux.load_state_dict(initial["aux"])

    def forward(self, x, robot):
        h = (x @ self.w1 + self.b1).relu()
        return torch.cat((h @ self.w2 + self.b2, self.aux(h)), dim=-1)


def train(runtime, rows, held, initial, path, steps, stage, misses):
    torch.manual_seed(7861)
    rng = np.random.default_rng(7861)
    head = runtime[0]._groot_model.action_head
    original = head.action_decoder
    decoder = ActiveDecoder(original, initial)
    head.action_decoder = decoder
    installed = {}
    to_train = []
    try:
        for i, block in enumerate(head.model.transformer_blocks):
            if i % 2 or i % (2 * head.model.attend_text_every_n_blocks) == 0:
                continue
            for proj in ("to_q", "to_k", "to_v"):
                name = f"model.transformer_blocks.{i}.attn1.{proj}"
                base = getattr(block.attn1, proj)
                adapter = AdaptedLinear(base, rank=12).cuda()
                if "attention_factors" in initial:
                    down, up = initial["attention_factors"][name]
                    with torch.no_grad():
                        adapter.down.weight.copy_(down)
                        adapter.up.weight.copy_(up)
                setattr(block.attn1, proj, adapter)
                installed[name] = (block.attn1, proj, base, adapter)
                to_train.extend([adapter.down.weight, adapter.up.weight])
        opt = torch.optim.AdamW(
            [
                {"params": [decoder.w1, decoder.b1], "lr": 1e-6},
                {"params": [decoder.w2, decoder.b2], "lr": 5e-6},
                {"params": decoder.aux.parameters(), "lr": 3e-4},
                {"params": to_train, "lr": 6e-6},
            ],
            weight_decay=0.005,
        )
        pool = [r for r in rows if r[0] not in held]
        val = [r for r in rows if r[0] in held]

        def forward(items):
            b = {k: torch.stack([r[2][k] for r in items]).cuda() for k in items[0][2]}
            p = fixed_noise(len(items))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = velocity(
                    head,
                    b,
                    p.to(b["context"].dtype),
                    torch.zeros(len(items), dtype=torch.long, device="cuda"),
                ).float()
            pred = out[:, :, :6] + p[:, :, :6].to(b["context"].dtype).float()
            diff = pred - b["action"][:, :, :6].float()
            mask = (
                torch.arange(40, device="cuda")[None, :]
                < torch.tensor([r[1] for r in items], device="cuda")[:, None]
            )
            action = diff[mask].square().mean()
            loc = torch.stack([r[3] for r in items]).cuda()
            valid = loc[:, 2, None]
            spatial = ((out[:, :, 6:].mean(1) - loc[:, :2]).square() * valid).sum() / (
                2 * valid.sum().clamp_min(1)
            )
            # Compare trajectories at matched sequence positions for post-clearing examples.
            reach = torch.tensor([r[1] == 40 for r in items], device="cuda")
            spread = diff[reach, 12:33, :4]
            paired = (spread - spread.mean(0)).square().mean() if len(spread) > 1 else action.new_zeros(())
            return action, spatial, paired

        best = float("inf")
        trace = []
        for step in range(steps + 1):
            if step in (0, 1, 5, 10) or step % 25 == 0 or step == steps:
                with torch.no_grad():
                    score = float(np.mean([float(forward(group)[0]) for group in itertools.batched(val, 6)]))
                trace.append([step, score])
                if score < best:
                    best = score
                    robot = initial["robot"]
                    package = {
                        "parent": PARENT_SHA,
                        "robot": robot,
                        "stride": 4,
                        "crop": True,
                        "inference_steps": 1,
                        "input_weight": decoder.w1.detach().cpu(),
                        "input_bias": decoder.b1.detach().cpu(),
                        "weight": (decoder.w2 - original.layer2.W[robot, :, :6]).detach().cpu(),
                        "bias": (decoder.b2 - original.layer2.b[robot, :6]).detach().cpu(),
                        "attention_factors": {
                            k: (v[3].down.weight.detach().cpu(), v[3].up.weight.detach().cpu())
                            for k, v in installed.items()
                        },
                        "aux": {k: v.cpu() for k, v in decoder.aux.state_dict().items()},
                    }
                    torch.save(package, path.with_suffix(".tmp"))
                    path.with_suffix(".tmp").replace(path)
                print(stage, step, "validation", score, "best", best, flush=True)
            if step == steps:
                break
            opt.zero_grad(set_to_none=True)
            for _ in range(2):
                batch = [pool[i] for i in rng.integers(0, len(pool), size=6)]
                action, spatial, paired = forward(batch)
                loss = (action + 0.005 * spatial + 0.35 * paired) / 2
                loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(decoder.parameters()) + to_train, 1.0, error_if_nonfinite=True
            )
            opt.step()
    finally:
        head.action_decoder = original
        for parent, att, base, _ in installed.values():
            setattr(parent, att, base)
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "stage": stage,
                "validation": trace,
                "steps": steps,
                "held": sorted(held),
                "training_layouts": len({r[0] for r in pool}),
                "training_windows": len(pool),
                "admitted_misses": sorted(misses),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            },
            indent=2,
        )
    )


def run(checkpoint, data, curriculum, first_decoder, out):
    out.mkdir(parents=True, exist_ok=True)
    runtime = load_parent(checkpoint)
    source = out / "base.cache"
    if not source.exists():
        bank = encode(runtime, itertools.chain(home_rows(data, "first"), home_rows(curriculum, "curriculum")))
        torch.save(bank, source)
    old = torch.load(source, weights_only=True)
    held = {r[0] for r in old if r[0] >= 74000 and (r[0] - 74000) % 8 == 1}
    first = out / "round1.pt"
    if not first.with_suffix(".json").exists():
        start = torch.load(first_decoder, weights_only=True)
        if start["parent"] != PARENT_SHA or not start["crop"] or start["stride"] != 4:
            raise ValueError("Expected first-round native clock fit")
        train(runtime, old, held, start, first, 500, "round1", set())
    visit = out / "acquisition" / "round1"
    if not (visit / "actions.npz").is_file():
        evaluate(
            checkpoint, out / "acquisition", "acquisition", 24, [first], data, snapshots=True, runtime=runtime
        )
    trials = json.loads((visit / "trials.json").read_bytes())
    if trials["checkpoint"] != hashlib.sha256(first.read_bytes()).hexdigest():
        raise ValueError("Incorrect acquisition model")
    failed = {r["layout"] for r in trials["trials"] if not r["success"]}
    corrections = out / "takeovers"
    if not (corrections / "verified.json").exists():
        collect(visit, data, corrections)
    extra_path = out / "extra.cache"
    if not extra_path.exists():
        extra = encode(
            runtime,
            itertools.chain(home_rows(data, "second", failed), label_rows(corrections, "verified", 4, False)),
        )
        torch.save(extra, extra_path)
    extra = torch.load(extra_path, weights_only=True)
    pool = [r for r in old if r[0] not in held]
    rng = np.random.default_rng(765)
    replay = []
    for r in extra:
        same = [t for t in pool if t[1] == r[1]]
        replay.append(same[rng.integers(len(same))])
    prior = torch.load(first, weights_only=True)
    for label, new in (("round2", extra), ("replay", replay)):
        dest = out / f"{label}.pt"
        if not dest.with_suffix(".json").exists():
            train(
                runtime, old + 4 * new, held, prior, dest, 250, label, failed if label == "round2" else set()
            )
    for s in ("test", "repeat"):
        paths = [first, out / "round2.pt", out / "replay.pt"]
        if not all((out / s / p.stem / "actions.npz").exists() for p in paths):
            evaluate(checkpoint, out / s, s, 32, paths, data, controls=True, runtime=runtime)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "data", "curriculum", "first_decoder", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
