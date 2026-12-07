"""Run or verify a released placement head in one uninterrupted native rollout."""

import argparse
from pathlib import Path

import numpy as np
import torch
from bowl_cue import test_cue
from continual_tasks import new_scene
from episodes import CFG, digest, read, write
from handoff import advance, place_gate
from matched_frames import MatchedRenderer
from native_decoder_lessons import commands
from student import Student


def load_head(student, path):
    weights = torch.load(path, weights_only=True, map_location="cpu")
    if weights["parent"] != CFG["parent_sha256"] or not torch.equal(
        weights["units"], student.units.cpu()
    ):
        raise ValueError("Incompatible parent or native hidden units")
    return weights


def place(student, camera, row, head):
    sim = new_scene(row)
    try:
        gate = place_gate(sim)
        tape = []
        for tick, used in ((0, 8), (32, 40), (192, 27)):
            if gate.reason:
                break
            if sim.ticks != tick:
                raise ValueError("Unexpected query clock")
            student.install(head if tick == 192 else student.original)
            obs = camera.observation(sim)
            knots, *_ = student.query(obs, "place" if tick == 192 else "pick")
            tape.extend(
                advance(sim, gate, commands(knots[:used], sim.env.data.ctrl.copy(), 4))
            )
        return gate.metrics(), np.stack(tape)
    finally:
        sim.env.close()


def verify(checkpoint, out):
    student = Student(checkpoint)
    report = {}
    heads = {}
    with MatchedRenderer() as camera:
        for bank in ("a", "b"):
            model = load_head(student, out / "models" / bank / "native.pt")
            heads[bank] = model
            folder = out / "test" / bank / "0"
            r = read(folder / "new_fit.json")
            result, actions = place(student, camera, r["layout"], model)
            old = np.concatenate(
                (
                    np.load(folder / "shared.npz")["prefix"],
                    np.load(folder / "new_fit.npz")["actions"].reshape(-1, 6),
                )
            )
            np.testing.assert_array_equal(actions, old)
            if result["success"] != r["metrics"]["success"]:
                raise ValueError("Uninterrupted native rollout differs")
            attempts = []
            for path in sorted((out / "teaching" / bank).glob("*.json")):
                teaching = read(path)
                if teaching["accepted"]:
                    metrics, tape = place(student, camera, teaching["layout"], model)
                    attempts.append(
                        {
                            "layout": teaching["layout"]["id"],
                            "metrics": metrics,
                            "actions_sha256": digest(tape),
                        }
                    )
            report[bank] = {
                "layout": r["layout"]["id"],
                "ticks": len(actions),
                "actions_sha256": digest(actions),
                "metrics": result,
                "demonstration_revisits": attempts,
            }
        test_cue(student, camera, out, heads)
    write(out / "uninterrupted.json", report)
    print(
        {
            b: sum(r["metrics"]["success"] for r in v["demonstration_revisits"])
            for b, v in report.items()
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    sub = p.add_subparsers(dest="command", required=True)
    check = sub.add_parser("verify")
    check.add_argument("out", type=Path)
    run = sub.add_parser("place")
    run.add_argument("head", type=Path)
    run.add_argument(
        "layout", type=Path, help="JSON geometry or study trial containing a layout"
    )
    args = p.parse_args()
    if args.command == "verify":
        verify(args.checkpoint, args.out)
    else:
        student = Student(args.checkpoint)
        row = read(args.layout)
        with MatchedRenderer() as camera:
            score, tape = place(
                student, camera, row.get("layout", row), load_head(student, args.head)
            )
        print(score, digest(tape))
