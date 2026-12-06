"""Measure the effect of the native prefix using identical frozen recovery heads and clocks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from continual_tasks import COLORS, TASKS, TaskScore, geometry, instruction, new_scene
from landmark_experiment import digest, write
from landmark_policy import execute
from run_tracker import publish


def run(out, protocol):
    folder = out / "neutral-prefix"
    folder.mkdir(exist_ok=True)
    paths = {t: out / "sequential" / f"misses-{t}.json" for t in TASKS}
    models = {t: json.loads(path.read_bytes()) for t, path in paths.items()}
    hashes = {t: digest(path) for t, path in paths.items()}
    rows = []
    for split in ("confirmation", "replication"):
        for i in range(protocol["splits"][split]):
            layout = geometry(protocol["name"] + "/" + split, i)
            for task in TASKS:
                for color in COLORS:
                    key = f"{split}-{i}-{task}-{color}"
                    scored = out / "scores" / (key + "-sequential-misses.json")
                    paired = json.loads(scored.read_bytes())
                    sim = new_scene(layout)
                    actions = []
                    try:
                        initial = hashlib.sha256(
                            sim.integration_state().tobytes()
                        ).hexdigest()
                        if initial != paired["start_sha256"]:
                            raise ValueError("Different initial physics state")
                        judge = TaskScore(sim, task, color)
                        home = sim.env.data.ctrl.copy()
                        for _ in range(protocol["prefix_ticks"]):
                            sim.step(home, judge)
                            actions.append(sim.env.data.ctrl.copy())
                        if not judge.reason:
                            execute(
                                models[task],
                                instruction(task, color),
                                sim,
                                judge,
                                protocol["total_ticks"],
                                actions,
                            )
                        verdict = judge.metrics()
                    finally:
                        sim.env.close()
                    sim = new_scene(layout)
                    try:
                        replay = TaskScore(sim, task, color)
                        for a in actions:
                            sim.step(a, replay)
                        if replay.metrics() != verdict:
                            raise ValueError("Neutral-prefix physical replay mismatch")
                    finally:
                        sim.env.close()
                    np.savez_compressed(folder / (key + ".npz"), actions=actions)
                    rows.append(
                        dict(
                            split=split,
                            index=i,
                            task=task,
                            color=color,
                            layout=layout["id"],
                            start_sha256=initial,
                            native_prefix_success=paired["success"],
                            home_command=home.tolist(),
                            ticks=len(actions),
                            **verdict,
                        )
                    )
            write(folder / "result.json", {"weights": hashes, "rows": rows})
            if (i + 1) % 4 == 0:
                publish(
                    out,
                    "evaluate",
                    "running",
                    "Hold home for 40 commands, then use the frozen student",
                    round_id=5,
                    done=len(rows),
                    total=96,
                    unit="paired prefix comparisons",
                )
    print(
        json.dumps(
            {
                task: sum(r["success"] for r in rows if r["task"] == task)
                for task in TASKS
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("protocol", type=Path)
    args = parser.parse_args()
    run(args.out.resolve(), json.loads(args.protocol.read_bytes()))
