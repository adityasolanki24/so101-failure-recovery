"""Time the earlier placement failures and compare three openings on development states."""

import argparse
from pathlib import Path

import numpy as np
from contexts import advance, files, other, read
from continual_tasks import geometry, new_scene
from controller import Stage, begin
from landmark_experiment import write
from physical_ai.control import end_effector_pose


def run(cfg, folder, earlier, output):
    prior = read(earlier / "three-stage/hybrid.json")
    original = []
    for r in prior:
        sim = new_scene(geometry("native-transfer-v1/three-stage", r["index"]))
        try:
            with np.load(
                earlier / "three-stage" / f"hybrid-{r['index']}-{r['case']}.npz"
            ) as z:
                actions = z["actions"]
            advance(sim, actions[:300], None)
            gate = Stage(sim, r["stages"][1][1])
            advance(sim, actions[300:600], gate)
            if gate.judge.metrics() != r["stage_scores"][1]:
                raise ValueError("Earlier baseline replay failed")
            original.append(
                {
                    "index": r["index"],
                    "case": r["case"],
                    "place": gate.judge.metrics(),
                    "terminal_tick": gate.terminal_tick,
                }
            )
        finally:
            sim.env.close()
    probes = []
    for i in (0, 1):
        for color in cfg["colors"]:
            for mode in ("native", "hold", "lift"):
                sim, _, origins, gate, _, _ = begin(
                    cfg, folder, "a", "base", i, color, 0
                )
                try:
                    with np.load(files(folder, "a", "base", i, color)) as z:
                        native = z["place"]
                    start = sim.tool_pos().copy()
                    ctrl = sim.env.data.ctrl.copy()
                    object_name = other(color) + "_block"
                    moved = []
                    for t in range(16):
                        if mode == "native":
                            a = native[t]
                        elif mode == "hold":
                            a = ctrl
                        else:
                            a = end_effector_pose(
                                sim.env,
                                start + [0, 0, min(0.06, 0.004 * (t + 1))],
                                gripper=0.52,
                                tool_z=[0, 0, 1],
                                max_delta=0.06,
                            )
                        sim.step(a, gate)
                        moved.append(
                            float(
                                np.linalg.norm(
                                    sim.object_pos(object_name) - origins[object_name]
                                )
                                * 1000
                            )
                        )
                    probes.append(
                        {
                            "index": i,
                            "color": color,
                            "mode": mode,
                            "distance_mm": moved,
                            "terminal_tick": gate.terminal_tick,
                        }
                    )
                finally:
                    sim.env.close()
    write(output, {"previous": original, "development": probes})
    print([(r["place"]["reason"], r["terminal_tick"]) for r in original], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("config", "folder", "earlier", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(read(a.config), a.folder, a.earlier, a.output)
