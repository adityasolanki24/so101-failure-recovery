"""Matched ordinary and paired native-flow updates from the frozen V3 parent."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from native_pair_model import (
    PARENT_SHA,
    batch_at,
    install_adapters,
    load_parent,
    restore_adapter,
    velocity,
)


def matched_ids(bank):
    pairs = sorted({ep // 2 for group, ep, tick in bank if group == "shift" and tick == 33})
    if len(pairs) < 6:
        raise ValueError("Need independent training and validation pairs")
    for p in pairs:
        for side in (0, 1):
            assert ("shift", 2 * p + side, 33) in bank
    return pairs[:-2], pairs[-2:]


def phase_keys(p):
    return [("shift", 2 * p + s, 33) for s in (0, 1)]


def pair_loss(head, pair, noise):
    # Same noise, phase and state. Predict the between-scene difference across
    # the final 20 reach offsets for pan, lift and elbow.
    x = noise[:1].expand_as(pair["action"])
    t = torch.zeros(2, device=x.device, dtype=torch.long)
    pred = velocity(head, pair, x, t).float()
    gap = (pred[0] - pred[1]) - (pair["action"][0] - pair["action"][1])
    return gap[20:40, :3].square().mean()


@torch.no_grad()
def probe(head, bank, pairs):
    gen = torch.Generator(device="cuda").manual_seed(93017)
    losses = []
    for p in pairs:
        pair = batch_at(bank, phase_keys(p))
        for _ in range(4):
            noise = torch.randn(
                pair["action"][:1].shape, device="cuda", generator=gen, dtype=pair["action"].dtype
            )
            losses.append(float(pair_loss(head, pair, noise)))
    return sum(losses) / len(losses)


def run(checkpoint, cache, output, seed, steps, weight, lr, previous=None, corrections=None):
    output.mkdir(parents=True, exist_ok=False)
    bank = torch.load(cache, map_location="cpu", weights_only=True)
    if bool(previous) != bool(corrections):
        raise ValueError("Round two requires both a first-round adapter and a correction bank")
    if corrections:
        extra = torch.load(corrections, map_location="cpu", weights_only=True)
        if not extra or any(k[0] != "correction" for k in extra):
            raise ValueError("Missing verified learner-state corrections")
        bank.update(extra)
    train_pairs, validation_pairs = matched_ids(bank)
    policy, _, _ = load_parent(checkpoint)
    head = policy._groot_model.action_head
    torch.manual_seed(seed)
    rng = random.Random(seed)
    sample = batch_at(bank, phase_keys(train_pairs[0]))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        z = torch.zeros_like(sample["action"])
        t = torch.zeros(2, device="cuda", dtype=torch.long)
        frozen = velocity(head, sample, z, t)
        names = install_adapters(head)
        torch.testing.assert_close(velocity(head, sample, z, t), frozen, atol=0, rtol=0)
    initial_adapter = restore_adapter(head, previous) if previous else None
    tuned = {n: p for n, p in head.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(tuned.values(), lr=lr, weight_decay=0.01)
    by_episode = {}
    for key in bank:
        by_episode.setdefault(key[:2], []).append(key)
    replay = sorted(k for k in by_episode if k[0] == "replay")
    broad = sorted(k for k in by_episode if k[0] == "broad")
    fixes = sorted(k for k in by_episode if k[0] == "correction")
    shift = sorted(k for k in by_episode if k[0] == "shift" and k[1] // 2 in train_pairs)
    logs = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        initial = probe(head, bank, validation_pairs)
    for step in range(steps):
        pair_keys = phase_keys(rng.choice(train_pairs))
        replay_keys = [rng.choice(by_episode[rng.choice(replay)]) for _ in range(2 if fixes else 3)]
        if fixes:
            replay_keys.append(rng.choice(by_episode[rng.choice(fixes)]))
        new_episode = rng.choice(shift if not fixes and step % 4 == 3 else broad)
        batch = batch_at(bank, replay_keys + [rng.choice(by_episode[new_episode])] + pair_keys)
        a = batch["action"]
        eps = torch.randn_like(a)
        time = head.sample_time(len(a), a.device, a.dtype)
        w = time[:, None, None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            field = velocity(head, batch, (1 - w) * eps + w * a, (time * head.num_timestep_buckets).long())
            fm = (field[:, :, :6].float() - (a - eps)[:, :, :6]).square().mean()
            aux = torch.zeros((), device="cuda")
            if weight:
                aux = pair_loss(head, {k: v[-2:] for k, v in batch.items()}, eps[-2:-1])
            loss = fm + weight * aux
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(tuned.values(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 0 or (step + 1) % 40 == 0:
            logs.append(
                {
                    "step": step + 1,
                    "flow": float(fm.detach()),
                    "pair": float(aux.detach()),
                    "grad_norm": float(norm),
                }
            )
            print(logs[-1], flush=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        final = probe(head, bank, validation_pairs)
    path = output / "adapter.pt"
    torch.save({n: v.detach().cpu() for n, v in tuned.items()}, path)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    receipt = {
        "parent": PARENT_SHA,
        "previous_adapter": initial_adapter,
        "correction_episodes": len(fixes),
        "adapter_sha256": digest,
        "seed": seed,
        "steps": steps,
        "lr": lr,
        "pair_weight": weight,
        "train_pairs": train_pairs,
        "heldout_pairs": validation_pairs,
        "probe_before": initial,
        "probe_after": final,
        "trainable": sum(p.numel() for p in tuned.values()),
        "projections": names,
        "recorded_updates": logs,
        "zero_adapter_max_delta": 0,
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2))
    print("heldout_pair_mse", initial, final, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "cache", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--seed", type=int, default=4100)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--weight", type=float, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--corrections", type=Path)
    args = parser.parse_args()
    run(**vars(args))
