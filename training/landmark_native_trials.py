"""Record the native V3 prefix and its autonomous continuation on each registered instruction."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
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
from run_tracker import publish

from so101_recovery.volo.learned_client import CAMERAS


def record(checkpoint, folder, protocol):
    out = folder / "native"
    out.mkdir(parents=True, exist_ok=True)
    (folder / "frames").mkdir(exist_ok=True)
    publish(folder, "setup", "running", "Loading frozen GR00T V3 on the L4", round_id=0)
    student = Student(checkpoint)
    publish(folder, "setup", "complete", "Native GR00T and VoLo ready", round_id=0)
    for split, layouts in protocol["splits"].items():
        for index in range(layouts):
            row = geometry(protocol["name"] + "/" + split, index)
            pair = None
            for task in TASKS:
                for color in COLORS:
                    name = f"{split}-{index}-{task}-{color}"
                    path = out / (name + ".json")
                    if path.exists():
                        if pair is None:
                            with np.load(out / (f"{split}-{index}-cameras.npz")) as z:
                                pair = [z[k] for k in ("overhead", "wrist")]
                        continue

                    def simulate(
                        query,
                        *,
                        row=row,
                        task=task,
                        color=color,
                        split=split,
                        index=index,
                        name=name,
                    ):
                        nonlocal pair
                        sim = new_scene(row)
                        try:
                            judge = TaskScore(sim, task, color)
                            actions = []
                            initial = hashlib.sha256(
                                sim.integration_state().tobytes()
                            ).hexdigest()
                            while sim.ticks < HORIZON and judge.reason is None:
                                obs = sim.observation()
                                if sim.ticks == 0:
                                    if pair is None:
                                        pair = [obs[k].copy() for k in CAMERAS]
                                        np.savez_compressed(
                                            out / (f"{split}-{index}-cameras.npz"),
                                            overhead=pair[0],
                                            wrist=pair[1],
                                        )
                                    obs.update(zip(CAMERAS, pair, strict=True))
                                for action in query(
                                    obs, instruction(task, color), sim.ticks
                                ):
                                    sim.step(action, judge)
                                    actions.append(sim.env.data.ctrl.copy())
                                    if sim.ticks == 40:
                                        sim.save_state(out / (name + "-prefix.npz"))
                                    if judge.reason or sim.ticks >= HORIZON:
                                        break
                            np.savez_compressed(
                                out / (name + ".npz"), actions=np.array(actions)
                            )
                            return dict(
                                layout=row["id"],
                                index=index,
                                split=split,
                                color=color,
                                task=task,
                                ticks=len(actions),
                                start_sha256=initial,
                                **judge.metrics(),
                            )
                        finally:
                            sim.env.close()

                    result = LiveTrial(row, simulate).execute(student)
                    tmp = path.with_suffix(".part")
                    tmp.write_text(json.dumps(result))
                    tmp.replace(path)
                    # Keep the fresh confirmation outcomes sealed until all candidate weights are frozen.
                    data = (
                        {"reason": result["reason"]} if split == "acquisition" else {}
                    )
                    publish(
                        folder,
                        "rollout",
                        "running",
                        f"Native V3 · {split} · {task} {color}",
                        round_id=0,
                        done=index * 6
                        + TASKS.index(task) * 2
                        + COLORS.index(color)
                        + 1,
                        total=layouts * 6,
                        unit="trials",
                        **data,
                    )
        (out / (split + ".ready")).write_text("complete")
    publish(
        folder,
        "rollout",
        "complete",
        "Native controls and takeover states recorded",
        round_id=0,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("protocol", type=Path)
    args = cli.parse_args()
    record(args.checkpoint, args.output, json.loads(args.protocol.read_bytes()))
