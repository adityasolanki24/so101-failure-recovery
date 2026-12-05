"""Replay recorded student and teacher commands and compare their gripper positions at the same time."""
import argparse
import json
from pathlib import Path

import numpy as np

from so101_recovery.volo.pick_gate import GATE, LAYOUTS, PickScene, PickScore, digest
from so101_recovery.volo.teacher_off_eval import HZ, read_mcap, read_result, sha


# End of the camera-clearing, above-target, descent and close stages of the original ASPIRE program.
WAYPOINTS = {33: "camera_clear", 78: "above_target", 116: "end_descent", 140: "end_close"}


def poses(layout, commands):
    scene = PickScene(layout, hz=HZ)
    score = PickScore(scene.object_pos(GATE["target"])[2])
    points = {}
    try:
        for action in commands:
            scene.step(action, score)
            if scene.ticks in WAYPOINTS:
                points[scene.ticks] = scene.tool_pos().copy()
            if score.reason or scene.ticks == max(WAYPOINTS):
                break
    finally:
        scene.env.close()
    return points


def compare(teacher, runs):
    states = {p: json.loads((p / "run.json").read_text()) for p in runs}
    rows = []
    for i, layout in LAYOUTS.items():
        if layout["split"] != "development":
            continue
        source = teacher / f"layout-{i}"
        evidence = json.loads((source / "manifest.json").read_text())
        if not evidence["approved"] or sha(source / "transitions.npz") != evidence["sha256"]["transitions.npz"]:
            raise ValueError("Unverified demonstration")
        with np.load(source / "transitions.npz", allow_pickle=False) as data:
            ref = poses(i, data["action"])
        for path, run in states.items():
            report = read_result(path, i, digest(run))
            if report["initial_state_sha256"] != evidence["initial_state_sha256"] or run["gate"] != GATE:
                raise ValueError("Starting scenes differ")
            mcap = path / f"layout-{i}" / "episode.mcap"
            actual = poses(i, (row["applied_action_rad"] for topic, _, row in read_mcap(mcap) if topic == "/so101/control"))
            for tick, xyz in actual.items():
                rows.append({"layout": i, "run": path.name, "phase": WAYPOINTS[tick], "tick": tick,
                             "distance_to_teacher_mm": float(1000 * np.linalg.norm(xyz - ref[tick]))})
    summary = {}
    for run in runs:
        summary[run.name] = {}
        for phase in WAYPOINTS.values():
            values = [row["distance_to_teacher_mm"] for row in rows if row["run"] == run.name and row["phase"] == phase]
            if values:
                summary[run.name][phase] = {"layouts": len(values), "mean_mm": round(float(np.mean(values)), 2)}
    return {"scope": "Development only. Time-aligned tool position from actual applied commands; task pass uses the separate frozen judge.",
            "phases_ticks": WAYPOINTS, "control_hz": HZ, "summary": summary, "layouts": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("teacher", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = compare(args.teacher, args.runs)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))
