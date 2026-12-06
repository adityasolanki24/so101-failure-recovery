"""Compare the frozen original-pipeline run using paired home starts and saved-state recovery."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from eval_original_loop import first_cameras, homes, recover

from so101_recovery.volo.learned_client import to_model_units
from so101_recovery.volo.pick_gate import LAYOUTS, digest
from so101_recovery.volo.teacher_off_eval import read_result, sha, write_json


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def paired(before, after):
    gained = sum(b["success"] and not a["success"] for a, b in zip(before, after, strict=True))
    lost = sum(a["success"] and not b["success"] for a, b in zip(before, after, strict=True))
    n = gained + lost
    exact = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(lost, gained) + 1)) / 2**n)
    return {
        "gained": gained,
        "lost": lost,
        "net_percentage_points": 100 * (gained - lost) / len(before),
        "two_sided_exact_mcnemar_p": exact,
    }


def compare(root):
    cohort = homes()
    LAYOUTS.update({r["id"]: r for r in cohort})
    source = root / "collection"
    teacher = read(source / "result.json")
    attempt = source / f"attempt-{len(teacher['attempts'])}"
    lesson = read(attempt / "manifest.json")
    train = read(root / "training_receipt.json")
    deployment = read(root / "candidate-descriptor.json")
    checks = read(root / "parameter_checks.json")
    for fragment, changed in (
        ("action_decoder", True),
        ("model.proj_out_1", True),
        ("language_model.layers.0", False),
        ("visual.blocks.0", False),
    ):
        (group,) = [values for name, values in checks.items() if fragment in name]
        require((group["changed"] > 0) == changed, f"Unexpected numerical weight change in {fragment}")
    exports = read(source / "dataset/meta/teaching_sources.json")
    (record,) = exports["sources"]
    approved = teacher["attempts"][-1]
    source_hash = teacher["source_student_mcap_sha256"]
    require(
        approved["verdict"]["success"] and source_hash == record["source_mcap_sha256"],
        "Teacher did not verify a correction for the recorded miss",
    )
    require(
        sha(attempt / "program.py") == approved["program_sha256"] == record["program_sha256"],
        "Changed teacher program",
    )
    require(
        train["source_manifest_sha256"] == sha(source / "dataset/meta/teaching_sources.json"),
        "Dataset differs from the training manifest",
    )
    require(
        train["training_episode_frames"] == record["frames"] == teacher["training_episode"]["frames"],
        "Inconsistent training episode length",
    )
    require(
        train["candidate_weights_sha256"] == read(root / "serving_ready.json")["weights_sha256"],
        "Exported checkpoint differs from the training receipt",
    )
    require(
        train["candidate_weights_sha256"] != train["parent_weights_sha256"],
        "Candidate and parent weights are identical",
    )
    replay = read(root / "continuous-replay.json")
    hosted = read(source / f"alloy-{len(teacher['attempts'])}.json")["outcome"]
    require(
        replay["physics_samples"] == lesson["independent_physics_samples"]
        and replay["lift_m"] == approved["verdict"]["lift_m"]
        and replay["success"] == hosted["success"]
        and hosted["program_sha256"] == approved["program_sha256"],
        "Continuous MuJoCo replay or hosted Alloy verification differs",
    )
    require(
        deployment["weights_sha256"] == train["candidate_weights_sha256"]
        and deployment["optimizer_steps"] == train["steps"],
        "Wrong deployment for the saved training run",
    )
    pins = {
        "base": exports["baseline_artifact"],
        "v3": lesson["source"]["policy"],
        "updated": deployment["artifact_identity"],
    }
    require(len(set(pins.values())) == 3, "Duplicate checkpoint identities")
    rows, score = {}, {}
    for arm, pin in pins.items():
        directory = root / f"home-{arm}"
        bundle = read(directory / "scores.json")
        manifest = read(directory / "run.json")
        require(manifest["policy"]["artifact_identity"] == pin, "Home audit found another deployment")
        require(bundle["checkpoint"] == pin, "Wrong checkpoint for the home cohort")
        require([r["layout_id"] for r in bundle["trials"]] == [r["id"] for r in cohort], "Wrong home cohort")
        for i, (r, geometry) in enumerate(zip(bundle["trials"], cohort, strict=True)):
            raw = read_result(directory, geometry["id"], digest(manifest))
            cameras = first_cameras(directory / f"layout-{geometry['id']}" / "episode.mcap")
            require({**raw, "initial_camera_sha256": cameras} == r, "Archived home evidence differs")
            require(
                r["seed"] == geometry["seed"] and r["teacher_actions"] == 0,
                "Home start or teacher-off condition differs",
            )
            if arm != "base":
                ref = rows["base"][i]
                require(
                    all(ref[k] == r[k] for k in ("seed", "initial_state_sha256", "initial_camera_sha256")),
                    "Initial state or camera pair differs between checkpoints",
                )
        rows[arm] = bundle["trials"]
        score[arm] = sum(r["success"] for r in bundle["trials"])
    trials = [
        {
            "layout": r["layout_id"],
            "seed": r["seed"],
            "initial_state_sha256": r["initial_state_sha256"],
            "initial_camera_sha256": r["initial_camera_sha256"],
            "arms": {
                arm: {
                    k: seq[i][k] for k in ("reason", "success", "max_lift_m", "longest_hold_s", "mcap_sha256")
                }
                for arm, seq in rows.items()
            },
        }
        for i, r in enumerate(rows["base"])
    ]
    recovery = {}
    with np.load(attempt / "transitions.npz") as labels:
        target = to_model_units(labels["action"][:40])
    for arm in ("v3", "updated"):
        folder = root / f"recovery-{arm}"
        saved = read(folder / "scores.json")
        require(
            saved["checkpoint"] == pins[arm] and len(saved["trials"]) == 3,
            "Wrong checkpoint or number of recovery trials",
        )
        result = []
        for draw, trace in enumerate(saved["trials"]):
            require(trace["source"] == sha(attempt / "manifest.json"), "Wrong recovery source")
            require(
                trace["queries"][0]["state"] == lesson["source"]["terminal_integration_state_sha256"],
                "Recovery start differs from the taught state",
            )
            require(sha(folder / f"draw-{draw}.npz") == trace["raw_sha256"], "Changed recovery trajectory")
            with np.load(folder / f"draw-{draw}.npz") as raw:
                replayed, _, controls = recover(attempt, None, raw["chunks"])
                require(all(trace[k] == v for k, v in replayed.items()), "Recovery physics replay differs")
                np.testing.assert_array_equal(controls, raw["applied"])
                error = np.abs(to_model_units(raw["chunks"][0]) - target)
            result.append(
                {k: trace[k] for k in ("success", "reason", "lift_m", "hold_s", "applied_sha256")}
                | {
                    "first_chunk_arm_mae_deg": float(error[:, :5].mean()),
                    "first_chunk_gripper_mae_pp": float(error[:, 5].mean()),
                }
            )
        recovery[arm] = result
    return {
        "protocol": "training/original_loop_repeat.json",
        "source_student": read(attempt / "failure.json"),
        "teacher_attempts": teacher["attempts"],
        "continuous_replay": replay,
        "training": train,
        "sampled_parameters": checks,
        "checkpoint_artifacts": pins,
        "unseen_homes": {
            "layouts": len(cohort),
            "picked": score,
            "updated_vs_v3": paired(rows["v3"], rows["updated"]),
            "trials": trials,
        },
        "trained_state_recovery": recovery,
    }


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("run", type=Path)
    arg.add_argument("output", type=Path)
    opt = arg.parse_args()
    write_json(opt.output, compare(opt.run))
