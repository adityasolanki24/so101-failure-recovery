"""Run or verify a released placement head in one uninterrupted native rollout."""

import argparse
from pathlib import Path

import numpy as np
import torch
from bowl_cue import test_cue
from continual_tasks import new_scene
from episodes import CFG, digest, read, write
from frame_transport import locate_bowl, trial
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


def place(student, camera, row, head=None, *, profile=None):
    if (head is None) == (profile is None):
        raise ValueError("Choose a native head or a goal-relative profile")
    sim = new_scene(row)
    try:
        gate = place_gate(sim)
        tape = []
        for tick, used in ((0, 8), (32, 40), (192, 27)):
            if gate.reason:
                break
            if sim.ticks != tick:
                raise ValueError("Unexpected query clock")
            obs = camera.observation(sim)
            if tick == 192 and profile is not None:
                xy = locate_bowl(obs["observation.images.overhead"])
                goal = np.array(profile["fixed_goal"]) if xy is None else xy
                tape.extend(trial(sim, gate, profile, goal))
                break
            student.install(head if tick == 192 else student.original)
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
        frame_scores = read(out / "frame" / "scorecard.json")
        for bank in heads:
            chosen = next(
                (
                    r
                    for r in frame_scores["trials"]
                    if r["bank"] == bank and r["arms"]["visual"]["success"]
                ),
                next(r for r in frame_scores["trials"] if r["bank"] == bank),
            )
            key = Path("test") / bank / str(chosen["index"])
            layout = read(out / key / "new_fit.json")["layout"]
            result, actions = place(
                student, camera, layout, profile=read(out / "frame" / f"{bank}.json")
            )
            prefix = np.load(out / key / "shared.npz")["prefix"]
            suffix = np.load(out / "frame" / key / "visual.npz")["actions"]
            np.testing.assert_array_equal(actions, np.concatenate((prefix, suffix)))
            if result != chosen["arms"]["visual"]["metrics"]:
                raise ValueError("Uninterrupted goal-relative rollout differs")
            report[bank]["goal_relative"] = {
                "layout": layout["id"],
                "ticks": len(actions),
                "metrics": result,
                "actions_sha256": digest(actions),
            }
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
    for mode in ("place", "frame-place"):
        run = sub.add_parser(mode)
        run.add_argument(
            "weights", type=Path, help="Native .pt head or goal-relative .json profile"
        )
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
            policy = (
                {"head": load_head(student, args.weights)}
                if args.command == "place"
                else {"profile": read(args.weights)}
            )
            score, tape = place(student, camera, row.get("layout", row), **policy)
        print(score, digest(tape))
