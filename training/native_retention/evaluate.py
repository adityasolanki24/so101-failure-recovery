"""Evaluate the frozen native branches on the same unseen homes under each instruction."""

import argparse
from pathlib import Path

import torch
from episodes import CFG, layout, read, write
from matched_frames import MatchedRenderer
from native_decoder_lessons import scene
from run_tracker import publish
from student import Student, rollout
from train import file_hash, save_trial

ARMS = ("parent", "misses", "fresh")
TASKS = ("pick", "place", "place_on_pick")


def main(checkpoint, out):
    frozen = read(out / "frozen.json")
    if frozen["parent"] != CFG["parent_sha256"]:
        raise ValueError("Wrong starting checkpoint")
    weights = {}
    for bank in CFG["banks"]:
        for arm in ARMS[1:]:
            path = out / "models" / bank / (arm + ".pt")
            if file_hash(path) != read(path.with_suffix(".json"))["sha256"]:
                raise ValueError("Changed trained weights")
            weights[bank, arm] = torch.load(path, weights_only=True)
    student = Student(checkpoint)
    with MatchedRenderer() as camera:
        reference = read(out / "reference.json")
        recorded, actions, _ = rollout(student, camera, scene("mass_test", 3), "pick")
        if (
            recorded["actions_sha256"] != reference["applied_actions_sha256"]
            or recorded["ticks"] != reference["ticks"]
            or recorded["metrics"]["reason"] != reference["reason"]
        ):
            raise ValueError("New evaluator did not reproduce the reference pickup")
        save_trial(out / "harness-reference.json", recorded, actions)
        for i in range(CFG["test_layouts"]):
            for bank in CFG["banks"]:
                row = layout(bank, "test", i)
                views = {}
                for arm in ARMS:
                    if arm != "parent" and not torch.equal(
                        weights[bank, arm]["units"], student.units.cpu()
                    ):
                        raise ValueError("Native hidden unit selection changed")
                    student.install(
                        student.original if arm == "parent" else weights[bank, arm]
                    )
                    predictions = {}
                    for task in TASKS:
                        path = out / "test" / bank / str(i) / f"{arm}-{task}.json"
                        if path.exists():
                            continue
                        receipt, actions, _ = rollout(
                            student,
                            camera,
                            row,
                            task,
                            views=views,
                            predictions=predictions,
                        )
                        receipt.update(arm=arm, bank=bank, index=i)
                        save_trial(path, receipt, actions)
            publish(
                out,
                "evaluate",
                "running",
                "Scored frozen weights on both instructions",
                round_id=3,
                done=i + 1,
                total=CFG["test_layouts"],
                unit="held-out layout pairs",
            )
            print("Finished held-out layout pair", i + 1, flush=True)
        # Diagnostic only. All trained weights stay frozen. These homes never
        # contribute to the held-out learning or retention estimates.
        for bank in CFG["banks"]:
            for branch in ARMS[1:]:
                fit = read(out / "models" / bank / (branch + ".json"))
                for name in fit["lessons"]:
                    sample = read(out / "teaching" / bank / branch / (name + ".json"))
                    for arm in ("parent", branch):
                        path = out / "revisit" / bank / branch / name / (arm + ".json")
                        if path.exists():
                            continue
                        student.install(
                            student.original if arm == "parent" else weights[bank, arm]
                        )
                        receipt, actions, _ = rollout(
                            student, camera, sample["layout"], "place"
                        )
                        if receipt["start"] != sample["start"]:
                            raise ValueError(
                                "Training revisit started from a different home"
                            )
                        save_trial(path, receipt, actions)
    write(
        out / "evaluated.json",
        {"trials": len(CFG["banks"]) * len(ARMS) * len(TASKS) * CFG["test_layouts"]},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    main(args.checkpoint, args.out)
