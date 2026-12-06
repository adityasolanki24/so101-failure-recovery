"""Evaluate the pilot's native adapter on exactly matched V3 takeovers, without a teacher."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from continual_rounds import LiveTrial
from continual_student import Student
from continual_tasks import (
    COLORS,
    HORIZON,
    TASKS,
    TaskScore,
    geometry,
    instruction,
    new_scene,
)


def audit(checkpoint, adapter, out, protocol):
    student = Student(checkpoint)
    student.restore(torch.load(adapter, weights_only=True, map_location="cpu"))
    results = []
    for split in ("confirmation", "replication"):
        for index in range(2):
            row = geometry(protocol["name"] + "/" + split, index)
            for task in TASKS:
                for color in COLORS:
                    name = f"{split}-{index}-{task}-{color}"
                    with np.load(out / "native" / (name + ".npz")) as src:
                        prefix = src["actions"][:40]

                    def simulate(
                        query,
                        *,
                        row=row,
                        task=task,
                        color=color,
                        split=split,
                        index=index,
                        name=name,
                        prefix=prefix,
                    ):
                        sim = new_scene(row)
                        actions = []
                        try:
                            score = TaskScore(sim, task, color)
                            for a in prefix:
                                sim.step(a, score)
                                actions.append(a.copy())
                            if not score.reason:
                                with np.load(
                                    out / "native" / (name + "-prefix.npz")
                                ) as snap:
                                    if not np.array_equal(
                                        snap["state"], sim.integration_state()
                                    ):
                                        raise ValueError(
                                            "Mismatched adapter control takeover"
                                        )
                            while not score.reason and sim.ticks < HORIZON:
                                for a in query(
                                    sim.observation(),
                                    instruction(task, color),
                                    sim.ticks,
                                ):
                                    sim.step(a, score)
                                    actions.append(sim.env.data.ctrl.copy())
                                    if score.reason or sim.ticks >= HORIZON:
                                        break
                            verdict = score.metrics()
                        finally:
                            sim.env.close()
                        sim = new_scene(row)
                        try:
                            check = TaskScore(sim, task, color)
                            for a in actions:
                                sim.step(a, check)
                            if check.metrics() != verdict:
                                raise ValueError("Adapter control replay mismatch")
                        finally:
                            sim.env.close()
                        np.savez_compressed(
                            out / "scores" / (name + "-native-adapter.npz"),
                            actions=actions,
                        )
                        return dict(
                            arm="native-adapter",
                            split=split,
                            index=index,
                            layout=row["id"],
                            task=task,
                            color=color,
                            **verdict,
                        )

                    results.append(LiveTrial(row, simulate).execute(student))
                    (out / "adapter-control.json").write_text(json.dumps(results))
    (out / "adapter-control.done").write_text(
        hashlib.sha256(adapter.read_bytes()).hexdigest()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "adapter", "out", "protocol"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    audit(
        args.checkpoint, args.adapter, args.out, json.loads(args.protocol.read_bytes())
    )
