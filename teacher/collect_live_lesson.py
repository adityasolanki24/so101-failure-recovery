"""Run the V3 layout-2 pick, supervise a miss with ASPIRE, verify it in Alloy, and export the lesson."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from aspire_pick import write_json
from build_review import build
from hold_grid_boundary import capture
from live_candidate import V3
from live_candidate import run as author
from live_hold import record

from so101_recovery.volo.pick_gate import digest
from so101_recovery.volo.teacher_off_eval import read_result

ROOT = Path(__file__).resolve().parents[1]


def collect(out, source, skill, model, attempts, dataset_python, alloy_python, prefix):
    out.mkdir(parents=True, exist_ok=True)
    source = (source or out / "student").resolve()
    settings = {"source": str(source), "artifact": V3, "layout": 2, "teacher_model": model,
                "alloy_prefix": prefix, "skill_checkout": str(skill.resolve()), "attempt_limit": attempts}
    config = out / "collection.json"
    if config.exists() and json.loads(config.read_bytes()) != settings:
        raise ValueError("Cannot change an existing collection's source, author, attempt limit or destination")
    write_json(config, settings)
    if not (source / "layout-2/metadata.json").exists():
        # The VoLo frontend creates a rendering context on its own thread.
        # Give the teacher a fresh process-level GLFW context after the handoff.
        subprocess.run(
            [sys.executable, "-m", "so101_recovery.volo.teacher_off_eval", "run",
             "--out", str(source), "--layouts", "2"],
            env={**os.environ, "VOLO_VLA_EXPECTED_ARTIFACT": V3},
            check=True,
        )
    run = json.loads((source / "run.json").read_bytes())
    if run["policy"]["artifact_identity"] != V3 or run["contract"]["teacher"] != "disabled":
        raise ValueError("Expected an independent V3 rollout")
    parent = read_result(source, 2, digest(run))
    session = {"source_student_mcap_sha256": parent["mcap_sha256"], "student_success": parent["success"],
               "student_reason": parent["reason"], "attempts": []}
    previous = None
    for number in range(1, attempts+1):
        if parent["success"]:
            break
        source_trial = out / f"attempt-{number}"
        if not (source_trial / "manifest.json").exists():
            author(source, source_trial, skill, model, previous)
        manifest = json.loads((source_trial / "manifest.json").read_bytes())
        if manifest["source"]["source_mcap_sha256"] != parent["mcap_sha256"] or manifest["model"] != model:
            raise ValueError("Recovery attempted on a different source or with another model")
        review = out / f"review-{number}"
        if not review.exists():
            build(source_trial, review)
        receipt = out / f"alloy-{number}.json"
        subprocess.run([alloy_python, ROOT/"examples/publish_recovery_review.py", review, receipt,
                        "--prefix", f"{prefix.rstrip('/')}/attempt-{number}"], check=True)
        actual = json.loads(receipt.read_bytes())
        if (actual["outcome"]["program_sha256"] != manifest["sha256"]["program.py"]
                or actual["outcome"]["success"] != manifest["verdict"]["success"]):
            raise ValueError("Hosted teacher verdict or generated program differs")
        session["attempts"].append({"model": model, "verdict": manifest["verdict"], "alloy": actual["inspect"],
                                    "program_sha256": actual["outcome"]["program_sha256"]})
        write_json(out/"result.json", session)
        if manifest["verdict"]["success"]:
            hold, data = out/"hold", out/"dataset"
            if not hold.exists():
                record(source_trial, hold)
            if not data.exists():
                grid = capture(source_trial, hold, out/"grid-boundary")
                subprocess.run([dataset_python, ROOT/"training/export_live_recovery.py", source_trial, hold, data,
                                "--aspire", skill, "--repo-id",
                                "local/so101-live-aspire-layout2-" + manifest["sha256"]["program.py"][:16],
                                *(["--grid-boundary", grid] if grid is not None else [])], check=True)
            episode, = json.loads((data/"meta/teaching_sources.json").read_bytes())["sources"]
            if episode["source_mcap_sha256"] != parent["mcap_sha256"] or episode["program_sha256"] != manifest["sha256"]["program.py"]:
                raise ValueError("Exported lesson does not descend from the student's failure and approved teacher")
            session["training_episode"] = {"path": str(data), "frames": episode["frames"],
                                           "applied_recovery_controls": episode["approved_raw_controls"]}
            break
        previous = source_trial
    write_json(out/"result.json", session)
    return session


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, help="Reuse an existing V3 rollout instead of querying the live service")
    parser.add_argument("--skill", type=Path, default=Path("outputs/aspire-source"))
    parser.add_argument("--model", default="gpt-6.2-astra")
    parser.add_argument("--attempts", type=int, default=3, choices=range(1, 7))
    parser.add_argument("--dataset-python", default=sys.executable, help="Interpreter with LeRobot 0.4.4")
    parser.add_argument("--alloy-python", default=sys.executable, help="Interpreter with authenticated Alloy SDK")
    parser.add_argument("--alloy-prefix", required=True, help="Team storage prefix for this collection")
    args = parser.parse_args()
    print(json.dumps(collect(args.out, args.source, args.skill, args.model, args.attempts, args.dataset_python,
                             args.alloy_python, args.alloy_prefix), indent=2))
