"""Re-execute all saved pickup commands, validating the terminal state and physical predicate."""

import argparse
from pathlib import Path

import numpy as np
from contexts import advance, other, read
from continual_tasks import TaskScore
from controller import begin, digest
from landmark_experiment import write
from train import wait
from transfer_so101 import Monitor, retained


def verify(cfg, out, bank):
    total = 0
    for i in range(cfg["layouts"]["test"]):
        for color in cfg["colors"]:
            folder = out / "test" / bank / f"{i}-{color}"
            for arm in cfg["arms"]:
                record = folder / (arm + "-final.json")
                wait(record)
                case = read(record)
                sim, _, origins, _, _, _ = begin(cfg, out, bank, "test", i, color, 0)
                try:
                    with np.load(folder / (arm + ".npz")) as z:
                        advance(sim, z["actions"], None)
                    if digest(sim.integration_state()) != case["end"]:
                        raise ValueError("Changed place state")
                    starts = {n: sim.object_pos(n).copy() for n in sim.objects}
                    held_color = other(color)
                    judge = Monitor(TaskScore(sim, "pick", held_color), False)
                    with np.load(folder / (arm + "-pick.npz")) as z:
                        advance(sim, z["actions"], judge)
                    held = retained(sim, "pick", held_color, starts)
                    placed = retained(sim, "place", color, origins)
                    if (
                        judge.judge.metrics() != case["pick"]
                        or held != case["held"]
                        or placed != case["bowl"]
                        or digest(sim.integration_state()) != case["end_state"]
                    ):
                        raise ValueError("Final pickup replay differs")
                    if (
                        bool(
                            case["push"]
                            and case["place"]["success"]
                            and case["pick"]["success"]
                            and held
                            and placed
                        )
                        != case["chain"]
                    ):
                        raise ValueError("Invalid full-chain verdict")
                    total += 1
                finally:
                    sim.env.close()
    write(out / f"pick-replay-{bank}.json", {"bank": bank, "verified": total})
    print(bank, total, "pickup command traces reproduced", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("bank")
    a = p.parse_args()
    verify(read(a.config), a.out, a.bank)
