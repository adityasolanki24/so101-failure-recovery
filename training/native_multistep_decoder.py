"""Refit the existing native decoder while preserving four-step stochastic GR00T inference."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import torch
from native_decoder_fit import apply, fit, label_rows, select_state
from native_pair_model import PARENT_SHA, cached_features, load_parent
from torch.utils.data import default_collate
from transformers.feature_extraction_utils import BatchFeature


@torch.inference_mode()
def cache(policy, pre, examples):
    rows = []
    for group in itertools.batched(examples, 2):
        keys, windows = zip(*group)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            batch = pre(default_collate(windows))
            features = cached_features(policy, batch)
        for i, (layout, tick, used) in enumerate(keys):
            rows.append((layout, tick, used, {k: v[i].detach().cpu().clone() for k, v in features.items()}))
    return rows


@torch.inference_mode()
def endpoints(head, rows, seed, draws=1):
    features = []

    def capture(_, args):
        features.append(args[0][:, -40:].float().detach())

    handle = head.action_decoder.layer2.register_forward_pre_hook(capture)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    samples = []
    try:
        for _ in range(draws):
            for group in itertools.batched(rows, 4):
                b = {k: torch.stack([r[3][k] for r in group]).cuda() for k in group[0][3]}
                mask = BatchFeature(data={"image_mask": b["image"], "backbone_attention_mask": b["mask"]})
                noise = torch.randn(b["action"].shape, generator=generator, device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    output = head.get_action_with_features(
                        b["context"], b["state"], b["robot"], mask, BatchFeature(data={}), noise=noise
                    )
                if len(features) != 4:
                    raise ValueError("Expected four native decoder calls")
                mean = torch.stack(features).mean(0).cpu().half()
                features.clear()
                base = output.action_pred[:, :, :6].float().cpu()
                target = b["action"][:, :, :6].float().cpu()
                for i, (layout, tick, used, _) in enumerate(group):
                    samples.append(
                        {
                            "layout": layout,
                            "tick": tick,
                            "base": base[i, :used],
                            "target": target[i, :used],
                            "x": mean[i, :used],
                        }
                    )
    finally:
        handle.remove()
    return samples


def mse(rows):
    return float(torch.cat([r["target"] - r["base"] for r in rows]).square().mean())


def run(checkpoint, data, out, prior=None, misses=None, takeovers=None, runtime=None, replay_only=False):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    policy, pre, _ = runtime or load_parent(checkpoint)
    head = policy._groot_model.action_head
    if head.num_inference_timesteps != 4:
        raise ValueError("Different native solver")
    if prior:
        old = torch.load(prior.with_suffix(".cache"), weights_only=True)
        start = torch.load(prior, weights_only=True)
        trials = json.loads(misses.read_bytes())
        if trials["checkpoint"] != hashlib.sha256(prior.read_bytes()).hexdigest():
            raise ValueError("Mismatched acquisition policy")
        failed = {r["layout"] for r in trials["trials"] if not r["success"]}
        correction_rows = [(k, r) for k, r in label_rows(data, "second", 1, False, True) if k[0] in failed]
        if takeovers:
            correction_rows += list(label_rows(takeovers, "verified", 1, False, True))
        if replay_only:
            old_hold = set(sorted({r[0] for r in old})[1::5])
            pool = [r for r in old if r[0] not in old_hold]
            gen = torch.Generator().manual_seed(4104)
            extra = [
                pool[i] for i in torch.randint(len(pool), (len(correction_rows),), generator=gen).tolist()
            ]
        else:
            extra = cache(policy, pre, correction_rows)
        rows = old + extra
    else:
        failed = set()
        rows = cache(policy, pre, label_rows(data, "first", 1, False, True))
        robot = int(rows[0][3]["robot"])
        layer = select_state(policy)
        start = {
            "parent": PARENT_SHA,
            "stride": 1,
            "crop": False,
            "robot": robot,
            "inference_steps": 4,
            "random_noise": True,
            "weight": torch.zeros_like(layer.W[robot, :, :6], device="cpu"),
            "bias": torch.zeros_like(layer.b[robot, :6], device="cpu"),
        }
    path = out / "native4.pt"
    torch.save(rows, path.with_suffix(".cache"))
    # Keep the same old whole-layout validation subset in both rounds.
    hold = set(sorted({r[0] for r in rows if 62000 <= r[0] < 62032})[1::5])
    train = [r for r in rows if r[0] not in hold]
    val = [r for r in rows if r[0] in hold]
    original = apply(policy, start)
    best = start
    best_loss = mse(endpoints(head, val, 9103, 2))
    before = best_loss
    trace = []
    for iteration in range(6):
        # The average native activation is the direct derivative holding the
        # intermediate solver states fixed. Re-run the actual solver after each update.
        current = endpoints(head, train, 8179 + iteration, 2)
        dw, db = fit(current, 0.002)
        candidate = {**best, "weight": best["weight"] + 0.6 * dw, "bias": best["bias"] + 0.6 * db}
        apply(policy, candidate, original)
        score = mse(endpoints(head, val, 9103, 2))
        trace.append(
            {"iteration": iteration + 1, "train_endpoint_mse": mse(current), "validation_endpoint_mse": score}
        )
        if score < best_loss:
            best, best_loss = candidate, score
        else:
            apply(policy, best, original)
        print("native4", iteration + 1, "validation", score, "best", best_loss, flush=True)
    torch.save(best, path)
    (out / "native4.json").write_text(
        json.dumps(
            {
                "parent": PARENT_SHA,
                "checkpoint": hashlib.sha256(path.read_bytes()).hexdigest(),
                "old_validation_layouts": sorted(hold),
                "training_layouts": len({r[0] for r in train}),
                "admitted_misses": [] if replay_only else sorted(failed),
                "replay_only": replay_only,
                "training_windows": len(train),
                "before": before,
                "after": best_loss,
                "iterations": trace,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "out"):
        p.add_argument(name, type=Path)
    for name in ("prior", "misses", "takeovers"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--replay-only", action="store_true")
    run(**vars(p.parse_args()))
