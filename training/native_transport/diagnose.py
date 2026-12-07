"""Replay paired placement actions with one recorded source per native query window."""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from continual_tasks import TaskScore, new_scene


def run(row, actions, teacher):
    sim = new_scene(row)
    try:
        gate = TaskScore(sim, "place", "red", bowl_xy=row["bowl_xy"])
        traces = []
        for tick in range(300):
            tape = teacher if actions[tick] is None else actions[tick]
            sim.step(tape[min(tick, len(tape) - 1)], gate)
            traces.append(sim.tool_pos().copy())
            if gate.reason:
                break
        return {
            "success": gate.metrics()["success"],
            "lift": bool(gate.bilateral_lift),
            "reason": gate.metrics()["reason"],
        }, np.stack(traces)
    finally:
        sim.env.close()


def diagnose(source):
    cases = []
    with ZipFile(source) as z:
        for bank in ("a", "b"):
            for arm in ("misses", "fresh"):
                fit = json.loads(z.read(f"run/models/{bank}/{arm}.json"))
                for home in fit["lessons"]:
                    prefix = f"run/teaching/{bank}/{arm}/{home}"
                    row = json.loads(z.read(prefix + ".json"))["layout"]
                    with np.load(BytesIO(z.read(prefix + ".npz"))) as a:
                        teacher = a["actions"]
                    p = f"run/revisit/{bank}/{arm}/{home}/{arm}"
                    with np.load(BytesIO(z.read(p + ".npz"))) as a:
                        student = a["actions"]
                    reference, trace = run(row, [None] * 300, teacher)
                    results = {"TTT": reference}
                    for label in ("SSS", "STT", "TST", "TTS", "SST", "TSS"):
                        tape = [
                            None
                            if label[int(t >= 32) + int(t >= 192)] == "T"
                            else student
                            for t in range(300)
                        ]
                        result, pose = run(row, tape, teacher)
                        results[label] = result
                        if label == "SSS":
                            n = min(len(trace), len(pose))
                            err = np.linalg.norm(trace[:n] - pose[:n], axis=1) * 1000
                            first = next(
                                (
                                    i + 1
                                    for i in range(n - 3)
                                    if np.all(err[i : i + 4] > 5)
                                ),
                                None,
                            )
                            result["first_5mm_4ticks"] = first
                            result["tool_mm_tick32"] = float(err[min(31, n - 1)])
                    cases.append(
                        {"bank": bank, "arm": arm, "home": home, "outcomes": results}
                    )
    totals = {
        label: {
            metric: sum(c["outcomes"][label][metric] for c in cases)
            for metric in ("success", "lift")
        }
        for label in cases[0]["outcomes"]
    }
    return {"cases": cases, "counts": totals}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive")
    p.add_argument("out")
    a = p.parse_args()
    if a.archive.startswith("https:"):
        from urllib.request import urlopen

        source = BytesIO(urlopen(a.archive, timeout=90).read())
        h = hashlib.sha256(source.getbuffer()).hexdigest()
    else:
        source = Path(a.archive)
        with source.open("rb") as stream:
            h = hashlib.file_digest(stream, "sha256").hexdigest()
    if h != "182a6163f9587b80c30da0e528cbd8ef2bcc79c9f344d5fc0fe50ff7c9d2150c":
        raise ValueError("Unexpected preceding study")
    report = diagnose(source)
    if a.out == "-":
        print(json.dumps(report), flush=True)
    else:
        Path(a.out).write_text(json.dumps(report))
        print(report["counts"], flush=True)
