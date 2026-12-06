"""Teach two copies of the verified pick checkpoint with matched placement budgets."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from episodes import CFG, USED, layout, read, teach, write
from matched_frames import MatchedRenderer
from run_tracker import publish
from student import Student, rollout

from so101_recovery.volo.learned_client import CAMERAS


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_trial(path, result, actions):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), actions=actions)
    write(path, result)


def select(student, camera, out, bank, branch, program):
    selected = []
    for i in range(CFG["max_candidates"]):
        row = layout(bank, branch, i)
        start = None
        if branch == "misses":
            path = out / "acquisition" / bank / f"{i}.json"
            if not path.exists():
                receipt, actions, _ = rollout(student, camera, row, "place")
                save_trial(path, receipt, actions)
            receipt = read(path)
            publish(
                out,
                "rollout",
                "running",
                f"Screened native placement attempt in bank {bank}",
                round_id=1,
                layout=row["id"],
                success=receipt["metrics"]["success"],
                termination=receipt["metrics"]["reason"],
                ticks=receipt["ticks"],
            )
            if receipt["metrics"]["success"]:
                continue
            start = receipt["start"]
        folder = out / "teaching" / bank / branch
        lesson = teach(row, folder, program, camera, start)
        if lesson["verified"]:
            selected.append(folder / f"{row['id']}.npz")
            publish(
                out,
                "teacher",
                "running",
                f"Verified {branch} teaching for bank {bank}",
                round_id=1,
                done=len(selected),
                total=CFG["training_examples"],
                unit="demonstrations",
                layout=row["id"],
                state_sha256=lesson["start"],
            )
        if len(selected) == CFG["training_examples"]:
            return selected
    raise RuntimeError(f"Teaching budget incomplete for {bank}/{branch}")


def tokens(student, files):
    place, paired = [], []
    for file in files:
        with np.load(file) as data:
            for i, used in enumerate(USED):
                obs = {
                    "observation.state": data["state"][i],
                    CAMERAS[0]: data["front"][i],
                    CAMERAS[1]: data["wrist"][i],
                }
                _, x, pred, y = student.query(
                    obs, "place", data["knots"][i], capture=True
                )
                _, old_x, _, _ = student.query(obs, "pick", capture=True)
                place.append((x[:used].clone(), (y - pred)[:used].clone()))
                paired.append(old_x[:used].clone())
    return (
        torch.cat([x for x, _ in place]),
        torch.cat([y for _, y in place]),
        torch.cat(paired),
    )


def fit(features, retention):
    x, residual, paired = features
    torch.manual_seed(3049)
    xs = [v.cuda().float() for v in (x, paired, retention)]
    targets = [
        residual.cuda(),
        torch.zeros(len(paired), 6, device="cuda"),
        torch.zeros(len(retention), 6, device="cuda"),
    ]
    scale = torch.cat(xs).square().mean(0).sqrt().clamp_min(0.05)
    xs = [v / scale for v in xs]
    net = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], 512),
        torch.nn.ReLU(),
        torch.nn.Linear(512, 6, bias=False),
    ).cuda()
    torch.nn.init.zeros_(net[2].weight)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.0)
    history = []
    for step in range(400):
        errors = [
            (net(v) - t).square().mean() for v, t in zip(xs, targets, strict=True)
        ]
        loss = 0.5 * errors[0] + 0.25 * (errors[1] + errors[2])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step in (0, 99, 199, 299, 399):
            history.append([step + 1, *[float(e.detach()) for e in errors]])
    weights = {
        "first": (net[0].weight.detach().T / scale[:, None]).cpu().contiguous(),
        "bias": net[0].bias.detach().cpu(),
        "last": net[2].weight.detach().T.cpu().contiguous(),
    }
    return weights, history


def main(checkpoint, out, program_path):
    program = program_path.read_text()
    student = Student(checkpoint)
    with MatchedRenderer() as camera:
        for bank in CFG["banks"]:
            student.install(student.original)
            anchors = []
            for i in range(CFG["replay_homes"]):
                row = layout(bank, "replay", i)
                receipt, actions, x = rollout(
                    student, camera, row, "pick", features=True
                )
                save_trial(out / "anchors" / bank / f"{i}.json", receipt, actions)
                anchors.extend(x)
            retention = torch.cat(anchors)
            for branch in ("misses", "fresh"):
                files = select(student, camera, out, bank, branch, program)
                features = tokens(student, files)
                weights, loss = fit(features, retention)
                folder = out / "models" / bank
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"{branch}.pt"
                torch.save(
                    dict(
                        units=student.units.cpu(),
                        parent=CFG["parent_sha256"],
                        **weights,
                    ),
                    path,
                )
                student.install(weights)
                # Verify the update in the normal native forward, then restore the same parent.
                with np.load(files[0]) as data:
                    obs = {
                        "observation.state": data["state"][1],
                        CAMERAS[0]: data["front"][1],
                        CAMERAS[1]: data["wrist"][1],
                    }
                _, _, after, _ = student.query(obs, "place")
                student.install(student.original)
                _, _, before, _ = student.query(obs, "place")
                change = float((after - before).abs().max())
                if not np.isfinite(change) or change == 0:
                    raise ValueError(
                        "Fitted native layers did not change the deployed actions"
                    )
                record = {
                    "bank": bank,
                    "branch": branch,
                    "sha256": file_hash(path),
                    "parent": CFG["parent_sha256"],
                    "teacher_sha256": file_hash(program_path),
                    "lessons": [p.stem for p in files],
                    "windows": len(files) * len(USED),
                    "knots": len(features[0]),
                    "anchor_knots": len(retention),
                    "optimization": loss,
                    "deployed_max_action_change": change,
                }
                write(path.with_suffix(".json"), record)
                publish(
                    out,
                    "train",
                    "complete",
                    f"Froze {branch} native weights for bank {bank}",
                    round_id=2,
                    checkpoint_sha256=record["sha256"],
                    supervised_knots=record["knots"],
                    deployed_max_action_change=change,
                    losses=loss,
                )
                print(bank, branch, record, flush=True)
    write(out / "frozen.json", {"banks": CFG["banks"], "parent": CFG["parent_sha256"]})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "out", "program"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    main(a.checkpoint, a.out, a.program)
