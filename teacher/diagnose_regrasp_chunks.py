"""Compare the first native action chunk with the verified teacher at each exact V5 takeover."""

import argparse
import json
from pathlib import Path

import numpy as np

from so101_recovery.volo.episode_log import read_mcap
from so101_recovery.volo.teacher_off_eval import sha, write_json

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/evidence"


def compare():
    data = json.loads((EVIDENCE / "groot-v5-onpolicy-dataset.json").read_bytes())
    matched = json.loads((EVIDENCE / "groot-v6-regrasp-evaluation.json").read_bytes())
    paired = matched["cohorts"]["training_takeovers_40"]
    rows = []
    for slot, source in enumerate(data["sources"], 1):
        lesson = ROOT / f"outputs/v5-onpolicy-teaching/source/trial-{slot}"
        manifest = json.loads((lesson / "manifest.json").read_bytes())
        if (
            sha(lesson / "manifest.json") != source["source_manifest_sha256"]
            or sha(lesson / "transitions.npz") != manifest["sha256"]["transitions.npz"]
        ):
            raise ValueError("Changed teacher source")
        with np.load(lesson / "transitions.npz") as arr:
            initial = arr["observation.state"][0]
            teacher = arr["action"][:40]
        entry = {"slot": slot, "teacher_manifest_sha256": source["source_manifest_sha256"], "arms": {}}
        for arm in ("v5", "v6"):
            path = ROOT / f"outputs/teacher-off/onpolicy-grasp/{arm}/trial-{slot}/episode.mcap"
            ref = paired[arm]["trials"][slot - 1]
            if (
                ref["initial_state_sha256"] != manifest["source"]["integration_sha256"]
                or sha(path) != ref["mcap_sha256"]
            ):
                raise ValueError("Different native and teacher takeovers")
            _, _, first = next(iter(read_mcap(path, ["/so101/learned_chunk"])))
            np.testing.assert_array_equal(first["state_rad"], initial)
            actions = np.array(first["actions_rad"])
            if actions.shape != teacher.shape or teacher.shape != (40, 6):
                raise ValueError("Unexpected native horizon")
            difference = actions - teacher
            entry["arms"][arm] = {
                "arm_mae_deg": float(np.rad2deg(np.abs(difference[:, :5]).mean())),
                "gripper_mae_rad": float(np.abs(difference[:, 5]).mean()),
                "mcap_sha256": ref["mcap_sha256"],
            }
        rows.append(entry)
    means = {
        arm: {
            k: float(np.mean([r["arms"][arm][k] for r in rows])) for k in ("arm_mae_deg", "gripper_mae_rad")
        }
        for arm in ("v5", "v6")
    }
    return {
        "method": "Post-hoc comparison at three training takeovers. Absolute error of the first sampled 40-command prediction against the teacher's applied trajectory. Each model had the same start; later closed-loop observations may diverge. Five arm joints are reported in degrees and gripper aperture in radians.",
        "mean_across_three": means,
        "trials": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    result = compare()
    write_json(parser.parse_args().output, result)
    print(json.dumps(result["mean_across_three"], indent=2))
