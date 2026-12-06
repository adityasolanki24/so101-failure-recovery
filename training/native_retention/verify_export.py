"""Reload a fully exported native checkpoint and reproduce both first held-out trials."""

import argparse
from pathlib import Path

import numpy as np
from episodes import read, write
from matched_frames import MatchedRenderer
from student import Student, rollout


def verify(checkpoint, out):
    metadata = read(checkpoint / "native_retention.json")
    bank, arm = metadata["bank"], metadata["branch"]
    student = Student(checkpoint, exported_sha256=metadata["weights_sha256"])
    checked = {}
    with MatchedRenderer() as camera:
        for task in ("pick", "place"):
            start = out / "test" / bank / "0" / f"{arm}-{task}.json"
            truth = read(start)
            result, actions, _ = rollout(student, camera, truth["layout"], task)
            if any(result[k] != truth[k] for k in result):
                raise ValueError("Reloaded native policy changed the recorded trial")
            with np.load(start.with_suffix(".npz")) as z:
                np.testing.assert_array_equal(actions, z["actions"])
            checked[task] = {
                "layout": truth["layout"]["id"],
                "ticks": len(actions),
                "native_queries": len(result["queries"]),
                "success": result["metrics"]["success"],
                "actions_sha256": result["actions_sha256"],
            }
    write(out / "export-replay.json", dict(**metadata, trials=checked))
    print(checked, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    verify(a.checkpoint, a.out)
