"""Collect corrections from reached states, fit a native suffix, and test frozen policies."""

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
from continual_tasks import new_scene
from episodes import CFG, digest, read, write
from handoff import HANDOFF, advance, demonstration, labels, place_gate
from matched_frames import MatchedRenderer
from native_decoder_lessons import OFFSETS, commands, scene
from run_tracker import publish
from student import Student, rollout
from train import save_trial

ARMS = ("parent", "previous_fit", "new_fit", "mean", "teacher")
BANKS = ("a", "b")
COUNT = 8


def home(bank, split, i):
    name = f"native-transport-v1/{bank}/{split}"
    OFFSETS[name] = (
        210000 + BANKS.index(bank) * 10000 + (1000 if split == "test" else 0)
    )
    return scene(name, i)


def query_prefix(student, camera, row):
    sim = new_scene(row)
    try:
        gate = place_gate(sim)
        prefix = []
        for used in (8, 40):
            if gate.reason:
                break
            obs = camera.observation(sim)
            knots, *_ = student.query(obs, "pick")
            prefix.extend(
                advance(sim, gate, commands(knots[:used], sim.env.data.ctrl.copy(), 4))
            )
        ready = not gate.reason and sim.ticks == HANDOFF
        obs = camera.observation(sim) if ready else None
        return np.array(prefix), obs, digest(sim.integration_state())
    finally:
        sim.env.close()


def apply_suffix(row, prefix, state, knots=None, *, teach=False):
    sim = new_scene(row)
    try:
        gate = place_gate(sim)
        advance(sim, gate, prefix)
        if digest(sim.integration_state()) != state:
            raise ValueError("Native prefix replay disagreed at handoff")
        lifted = bool(gate.bilateral_lift)
        suffix = []
        if not gate.reason:
            if teach:
                suffix = demonstration(sim, gate)
            else:
                suffix = advance(
                    sim, gate, commands(knots[:27], sim.env.data.ctrl.copy(), 4)
                )
        return dict(
            **gate.metrics(), lifted_by_handoff=lifted, lifted=bool(gate.bilateral_lift)
        ), np.array(suffix).reshape(-1, 6)
    finally:
        sim.env.close()


def teacher_trial(row, prefix, state):
    result, raw = apply_suffix(row, prefix, state, teach=True)
    if not len(raw):
        return result, np.zeros((40, 6)), raw
    target = labels(raw)
    verified, tape = apply_suffix(row, prefix, state, target)
    return verified, target, tape


def collect(student, camera, bank, out):
    features, residuals, targets, accepted = [], [], [], []
    for i in range(96):
        path = out / "teaching" / bank / f"{i}.json"
        row = home(bank, "train", i)
        if not path.exists():
            prefix, obs, state = query_prefix(student, camera, row)
            pred = student.query(obs, "place")[0] if obs else None
            base, _ = apply_suffix(row, prefix, state, pred)
            ok = False
            teacher = None
            if obs and not base["success"]:
                teacher, knots, tape = teacher_trial(row, prefix, state)
                ok = teacher["success"]
                if ok:
                    _, x, pred, y = student.query(obs, "place", knots, capture=True)
                    path.parent.mkdir(exist_ok=True, parents=True)
                    np.savez_compressed(
                        path.with_suffix(".npz"),
                        x=x[:27].numpy(),
                        residual=(y - pred)[:27].numpy(),
                        knots=knots,
                        prefix=prefix,
                        actions=tape,
                        state=obs["observation.state"],
                        front=obs["observation.images.overhead"],
                        wrist=obs["observation.images.wrist"],
                    )
            write(
                path,
                {
                    "layout": row,
                    "parent": base,
                    "teacher": teacher,
                    "accepted": ok,
                    "handoff": state,
                },
            )
        record = read(path)
        if record["accepted"]:
            with np.load(path.with_suffix(".npz")) as saved:
                features.append(torch.from_numpy(saved["x"]))
                residuals.append(torch.from_numpy(saved["residual"]))
                targets.append(saved["knots"])
                frames = out / "frames"
                frames.mkdir(exist_ok=True)
                image_names = {}
                for key, source in (("overhead", "front"), ("wrist", "wrist")):
                    filename = f"{bank}-{i}-{key}.jpg"
                    if not cv2.imwrite(
                        str(frames / filename), saved[source][:, :, ::-1]
                    ):
                        raise OSError("Could not save tracker frame")
                    image_names[key] = filename
            accepted.append(row["id"])
            publish(
                out,
                "teacher",
                "running",
                f"Verified post-grasp correction in bank {bank}",
                round_id=1,
                done=len(accepted),
                total=COUNT,
                unit="lessons",
                layout=row["id"],
                **image_names,
            )
        if len(accepted) == COUNT:
            return (
                torch.cat(features),
                torch.cat(residuals),
                np.mean(targets, axis=0),
                accepted,
            )
    raise RuntimeError(f"Insufficient verified placements in {bank}: {len(accepted)}")


def fit(x, y, out, bank):
    torch.manual_seed(3049)
    x, y = x.cuda().float(), y.cuda().float()
    scale = x.square().mean(0).sqrt().clamp_min(0.05)
    x = x / scale
    net = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], 512),
        torch.nn.ReLU(),
        torch.nn.Linear(512, 6, bias=False),
    ).cuda()
    torch.nn.init.zeros_(net[2].weight)
    optim = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.0)
    losses = []
    for step in range(1000):
        loss = (net(x) - y).square().mean()
        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optim.step()
        if step in (0, 99, 399, 999):
            losses.append([step + 1, float(loss.detach())])
            publish(
                out,
                "train",
                "running",
                f"Optimizing native placement weights in bank {bank}",
                round_id=2,
                done=step + 1,
                total=1000,
                unit="optimizer steps",
                branch=bank,
                normalized_action_mse=losses[-1][1],
                output_weight_l2=float(net[2].weight.detach().norm()),
            )
    return {
        "first": (net[0].weight.detach().T / scale[:, None]).cpu().contiguous(),
        "bias": net[0].bias.detach().cpu(),
        "last": net[2].weight.detach().T.cpu().contiguous(),
    }, losses


def main(checkpoint, prior, out):
    out.mkdir(exist_ok=True, parents=True)
    publish(
        out,
        "setup",
        "complete",
        "Verified study settings and initialized the native checkpoint",
        round_id=0,
    )
    student = Student(checkpoint)
    weights, means = {}, {}
    with MatchedRenderer() as camera:
        for bank in BANKS:
            dest = out / "models" / bank
            dest.mkdir(parents=True, exist_ok=True)
            if not (dest / "frozen.json").exists():
                x, y, mean, accepted = collect(student, camera, bank, out)
                w, losses = fit(x, y, out, bank)
                torch.save(
                    dict(parent=CFG["parent_sha256"], units=student.units.cpu(), **w),
                    dest / "native.pt",
                )
                np.save(dest / "mean.npy", mean)
                write(
                    dest / "frozen.json",
                    {
                        "lessons": accepted,
                        "loss": losses,
                        "sha256": hashlib.sha256(
                            (dest / "native.pt").read_bytes()
                        ).hexdigest(),
                    },
                )
                publish(
                    out,
                    "train",
                    "complete",
                    f"Fitted the native transport weights for bank {bank}",
                    round_id=2,
                    losses=losses,
                    supervised_knots=len(x),
                )
            means[bank] = np.load(dest / "mean.npy")
            for arm, p in (
                ("new_fit", dest / "native.pt"),
                ("previous_fit", prior / "models" / bank / "misses.pt"),
            ):
                w = torch.load(p, weights_only=True, map_location="cpu")
                if w["parent"] != CFG["parent_sha256"] or not torch.equal(
                    w["units"], student.units.cpu()
                ):
                    raise ValueError("Incompatible checkpoint update")
                weights[bank, arm] = w
        write(
            out / "frozen.json",
            {"banks": {b: read(out / "models" / b / "frozen.json") for b in BANKS}},
        )
        for i in range(32):
            for bank in BANKS:
                folder = out / "test" / bank / str(i)
                if (folder / "complete.json").exists():
                    continue
                row = home(bank, "test", i)
                student.install(student.original)
                for task in ("pick", "place"):
                    base, actions, _ = rollout(student, camera, row, task)
                    save_trial(folder / f"direct-{task}.json", base, actions)
                prefix, obs, state = query_prefix(student, camera, row)
                np.savez_compressed(folder / "shared.npz", prefix=prefix)
                for arm in ARMS:
                    if arm == "teacher":
                        metrics, _, tape = teacher_trial(row, prefix, state)
                    else:
                        if arm == "mean":
                            knots = means[bank]
                        elif obs:
                            student.install(
                                student.original
                                if arm == "parent"
                                else weights[bank, arm]
                            )
                            knots = student.query(obs, "place")[0]
                        else:
                            knots = None
                        metrics, tape = apply_suffix(row, prefix, state, knots)
                    save_trial(
                        folder / f"{arm}.json",
                        {"layout": row, "handoff": state, "metrics": metrics},
                        tape,
                    )
                write(
                    folder / "complete.json",
                    {"layout": row["id"], "prefix_sha256": digest(prefix)},
                )
                publish(
                    out,
                    "evaluate",
                    "running",
                    f"Replayed all conditions on bank {bank}, layout {i + 1}",
                    round_id=3,
                    done=i * 2 + BANKS.index(bank) + 1,
                    total=64,
                    unit="held-out layouts",
                )
                print("evaluated", bank, i + 1, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "prior", "out"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    main(a.checkpoint, a.prior, a.out)
