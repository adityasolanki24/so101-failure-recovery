"""Fit only the native GR00T embodiment decoder's final six output columns."""

import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from native_pair_data import window
from native_pair_model import PARENT_SHA, load_parent
from PIL import Image
from torch.utils.data import default_collate

from so101_recovery.volo.pick_gate import GATE

NOISE_SEED = 8049


def image_input(rgb, crop):
    if not crop:
        return rgb
    roi = rgb[136:280, 164:476] if crop == "workcell" else rgb[60:384, 104:536]
    return np.asarray(Image.fromarray(roi).resize((640, 480), Image.Resampling.BILINEAR))


def fixed_noise(batch_size):
    seed = torch.Generator(device="cuda").manual_seed(NOISE_SEED)
    noise = torch.randn((1, 40, 132), device="cuda", generator=seed)
    return noise.expand(batch_size, -1, -1).contiguous()


@contextmanager
def processor_edge(pre, edge):
    if edge is None:
        yield
        return
    (encoder,) = [
        s for s in pre.steps if hasattr(s, "image_target_size") and hasattr(s, "shortest_image_edge")
    ]
    old = encoder.image_target_size, encoder.shortest_image_edge
    encoder.image_target_size = [edge, edge]
    encoder.shortest_image_edge = edge
    try:
        yield
    finally:
        encoder.image_target_size, encoder.shortest_image_edge = old


def latent_noise(count):
    sample = fixed_noise(count).clone()
    sample[:, :, :6] = 0
    return sample


def label_rows(directory, group, stride, crop, include_intermediate=False):
    manifest = json.loads((directory / f"{group}.json").read_bytes())
    for episode in manifest["lessons"]:
        if "file" not in episode or (stride == 4 and not episode["stride4_verified"]):
            continue
        file = directory / episode["file"]
        if hashlib.sha256(file.read_bytes()).hexdigest() != episode["sha256"]:
            raise ValueError("Training lesson checksum mismatch")
        with np.load(file, allow_pickle=False) as z:
            for n, t in enumerate(z["ticks"]):
                t = int(t)
                takeover = episode.get("takeover", False)
                if stride == 4 and t not in ((0,) if takeover else (0, 32)):
                    continue
                if stride == 1 and t % 40 and not include_intermediate:
                    continue
                action = z["actions"][t + stride - 1 : t + 40 * stride : stride]
                yield (
                    (episode["layout"], t, 8 if stride == 4 and t == 0 and not takeover else 40),
                    window(
                        z["state"][n],
                        [image_input(z["front"][n], crop), z["wrist"][n]],
                        GATE["instruction"],
                        action,
                    ),
                )


@torch.inference_mode()
def encode(policy, pre, rows):
    import itertools

    head = policy._groot_model.action_head
    head.num_inference_timesteps = 1
    layer = head.action_decoder.layer2
    activations = []

    def capture(module, args):
        x, robot = args
        activations.append((x[:, -40:].detach().float().cpu(), robot.cpu()))

    handle = layer.register_forward_pre_hook(capture)
    result = []
    try:
        for batch in itertools.batched(rows, 2):
            keys, examples = zip(*batch)
            inp = pre(default_collate(examples))
            core = policy._groot_model
            _, ai = core.prepare_input(policy._filter_groot_inputs(inp, include_action=True))
            y = ai.action[:, :, :6].float().cpu()
            noise = fixed_noise(len(keys))
            prediction = policy.predict_action_chunk(inp, noise=noise).float().cpu()
            if len(activations) != 1 or y.shape != prediction.shape:
                raise ValueError("Expected exactly one native Euler step and six normalized target channels")
            x, robot = activations.pop()
            for i, (layout, t, used) in enumerate(keys):
                result.append(
                    {
                        "layout": layout,
                        "tick": t,
                        "x": x[i, :used].half().clone(),
                        "base": prediction[i, :used].clone(),
                        "target": y[i, :used].clone(),
                        "robot": int(robot[i]),
                    }
                )
    finally:
        handle.remove()
    return result


def fit(rows, alpha):
    x = torch.cat([r["x"] for r in rows]).double()
    residual = torch.cat([r["target"] - r["base"] for r in rows]).double()
    mean = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(0.025)
    x = (x - mean) / scale
    center = residual.mean(0)
    gram = x.T @ x
    gram.diagonal().add_(len(x) * alpha)
    weight = torch.linalg.solve(gram, x.T @ (residual - center)) / scale[:, None]
    return weight.float(), (center - mean @ weight).float()


def error(rows, w, b):
    diff = torch.cat([r["base"] + r["x"].float() @ w + b - r["target"] for r in rows])
    return float(diff.square().mean())


def tune(rows):
    layouts = sorted({r["layout"] for r in rows})
    held = set(layouts[1::5])
    train = [r for r in rows if r["layout"] not in held]
    val = [r for r in rows if r["layout"] in held]
    scores = {}
    for alpha in (0.0001, 0.001, 0.01, 0.1, 1.0):
        w, b = fit(train, alpha)
        scores[alpha] = error(val, w, b)
    return min(scores, key=scores.get), scores, sorted(held)


def select_state(policy):
    return policy._groot_model.action_head.action_decoder.layer2


@torch.no_grad()
def apply(policy, package, original=None):
    layer = select_state(policy)
    robot = package["robot"]
    w, b = layer.W[robot, :, :6], layer.b[robot, :6]
    if original is None:
        original = (w.detach().clone(), b.detach().clone())
    w.copy_(original[0] + package["weight"].to(w))
    b.copy_(original[1] + package["bias"].to(b))
    if "input_weight" in package:
        first = policy._groot_model.action_head.action_decoder.layer1
        first.W[robot].copy_(package["input_weight"].to(first.W))
        first.b[robot].copy_(package["input_bias"].to(first.b))
    policy._groot_model.action_head.num_inference_timesteps = package.get("inference_steps", 1)
    return original


def train(checkpoint, data, out, group="first", previous=None, misses=None, takeovers=None, runtime=None):
    torch.set_num_threads(3)
    out.mkdir(exist_ok=True, parents=True)
    policy, pre, _ = runtime or load_parent(checkpoint)
    configurations = [(s, c) for s in (1, 4) for c in (False, True)]
    if previous:
        primary = torch.load(previous, weights_only=True)
        configurations = [(primary["stride"], primary["crop"])]
    for stride, crop in configurations:
        label = f"s{stride}-" + ("crop" if crop else "full")
        rows = encode(policy, pre, label_rows(data, group, stride, crop))
        accepted = None
        if previous:
            trials = json.loads(misses.read_bytes())
            if hashlib.sha256(previous.read_bytes()).hexdigest() != trials["checkpoint"]:
                raise ValueError("Acquisition student differs from the preceding checkpoint")
            accepted = {r["layout"] for r in trials["trials"] if not r["success"]}
            rows = [r for r in rows if r["layout"] in accepted]
            if takeovers:
                rows += encode(policy, pre, label_rows(takeovers, "verified", stride, crop))
            old = torch.load(previous.with_suffix(".features"), weights_only=True)
            rows = old + rows
        robot = {r["robot"] for r in rows}
        if len(robot) != 1:
            raise ValueError("Need a single native embodiment")
        if previous:
            alpha = primary["alpha"]
            scores = {}
            held = []
        else:
            alpha, scores, held = tune(rows)
        w, b = fit(rows, alpha)
        package = {
            "parent": PARENT_SHA,
            "robot": robot.pop(),
            "stride": stride,
            "crop": crop,
            "weight": w,
            "bias": b,
            "noise_seed": NOISE_SEED,
            "alpha": alpha,
        }
        path = out / f"{label}.pt"
        torch.save(package, path)
        torch.save(rows, path.with_suffix(".features"))
        receipt = {
            "parent": PARENT_SHA,
            "checkpoint": hashlib.sha256(path.read_bytes()).hexdigest(),
            "layouts": len({r["layout"] for r in rows}),
            "training_rows": sum(len(r["x"]) for r in rows),
            "native_parameters": w.numel() + b.numel(),
            "alpha": alpha,
            "validation_losses": scores,
            "validation_layouts": held,
            "train_mse": error(rows, w, b),
            "stride": stride,
            "crop": crop,
            "verified_miss_ids": sorted(accepted) if accepted is not None else None,
        }
        path.with_suffix(".json").write_text(json.dumps(receipt, indent=2))
        print(
            label,
            receipt["layouts"],
            "layouts; validation",
            scores,
            "training",
            receipt["train_mse"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--group", default="first")
    p.add_argument("--previous", type=Path)
    p.add_argument("--misses", type=Path)
    p.add_argument("--takeovers", type=Path)
    train(**vars(p.parse_args()))
