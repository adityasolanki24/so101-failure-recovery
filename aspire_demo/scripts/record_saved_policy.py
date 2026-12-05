"""Re-record a previously successful LLM policy at the dataset control frequency.

Uses the saved failed-state snapshot and restricted executor; no API calls.
The resulting trajectory is a new simulation replay, not the historical trace.
"""

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env import World
from env.world import write_json
from harness.dataset import dataset_class, export_recordings
from harness.recording import sha256
from harness.runner import held_out, run_attempt
from telemetry.session import RecoverySession


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source_attempt",
        type=Path,
        help="Successful attempt_XX containing the original API response",
    )
    parser.add_argument("--output", type=Path, default=Path("logs/policy_replays"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("datasets"))
    parser.add_argument("--no-upload", action="store_true")
    parser.add_argument("--telemetry-hz", type=float, default=30)
    parser.add_argument("--camera-hz", type=float, default=5)
    parser.add_argument(
        "--test-seeds",
        type=int,
        nargs="+",
        help="New-state validation replays, exported separately",
    )
    args = parser.parse_args()
    source = args.source_attempt.resolve()
    original = json.loads((source / "result.json").read_text())
    if (
        not original["success"]
        or not original["execution"]["completed"]
        or not original["physical_result"]["success"]
    ):
        parser.error(
            "The original attempt must be a physically successful LLM recovery"
        )
    response = json.loads((source / "llm_response.json").read_text())
    candidate = json.loads(response["choices"][0]["message"]["content"])
    code = (source / "generated_policy.py").read_text()
    if candidate["code"] != code:
        parser.error("Saved policy does not match the original LLM response")
    snapshot = source.parent / "failed_state"
    metadata = json.loads((snapshot / "metadata.json").read_text())
    if original["start_fingerprint"] != metadata["fingerprint"]:
        parser.error("Original result does not match the failed-state snapshot")
    if args.test_seeds and (
        len(set(args.test_seeds)) != len(args.test_seeds)
        or metadata["seed"] in args.test_seeds
        or len(args.test_seeds) > 20
    ):
        parser.error(
            "Select up to 20 unique validation seeds, excluding the original seed"
        )
    dataset_class()
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = args.output.resolve() / tag
    run_dir.mkdir(parents=True)
    shutil.copytree(snapshot, run_dir / "failed_state")
    source_archive = run_dir / "source_llm"
    source_archive.mkdir()
    for name in (
        "llm_response.json",
        "generated_policy.py",
        "result.json",
        "start.json",
    ):
        shutil.copy2(source / name, source_archive / name)
    args.manual = False
    args.task, args.failure, args.seed = (
        metadata["task"],
        metadata["failure"],
        metadata["seed"],
    )
    args.model = response.get("model")
    args.timeout, args.max_calls, args.max_steps = 90, 60, 18000
    telemetry = RecoverySession(args, run_dir)
    telemetry.metadata.update(
        controller="saved_llm_policy_replay",
        source_response_sha256=sha256(source / "llm_response.json"),
        api_calls=0,
    )
    world = None
    result = None
    run_summary = {
        "run_dir": str(run_dir),
        "seed": metadata["seed"],
        "snapshot_fingerprint": metadata["fingerprint"],
        "attempts": [],
        "status": "running",
        "api_calls": 0,
    }
    replays = []
    try:
        world = World(progress=print)
        world.telemetry = telemetry
        telemetry.event(
            "saved_policy_replay",
            {
                "source_attempt": str(source),
                "code": code,
                "diagnosis": candidate.get("diagnosis"),
                "source_response_sha256": sha256(source / "llm_response.json"),
                "api_calls": 0,
            },
        )
        result, _ = run_attempt(
            world,
            run_dir / "failed_state",
            code,
            run_dir / "attempt_01",
            recording_provenance="llm_generated",
            dataset_split="train",
        )
        if result["success"] and args.test_seeds:
            replays = held_out(
                world, code, args.test_seeds, args, run_dir / "skill_new_states"
            )
        run_summary.update(
            status="replay_verified" if result["success"] else "replay_failed",
            attempts=[result],
            new_state_replays=replays,
        )
    except BaseException as error:
        run_summary.update(
            status="interrupted"
            if isinstance(error, KeyboardInterrupt)
            else "replay_failed",
            error=str(error),
            attempts=[result] if result is not None else [],
        )
        raise
    finally:
        try:
            if world is not None:
                world.telemetry = None
            try:
                telemetry.finish(run_summary)
            except Exception as error:
                run_summary["alloy"] = {
                    "state": "recording_failed",
                    "error": telemetry.producer.sanitizer.text(str(error)),
                    "folder": str(telemetry.folder),
                }
        finally:
            try:
                if world is not None:
                    world.close()
            finally:
                if run_summary.get("alloy", {}).get("state") != "recording_failed":
                    telemetry.upload(run_summary)
                write_json(run_dir / "summary.json", run_summary)
    summary = {
        "collection_method": "new_simulation_replay_of_saved_llm_policy",
        "source_attempt": str(source),
        "source_response_sha256": sha256(source / "llm_response.json"),
        "provider_model": response.get("model"),
        "result": result,
        "run_dir": str(run_dir),
        "api_calls": 0,
        "new_state_replays": replays,
        "alloy": run_summary.get("alloy"),
    }
    write_json(run_dir / "summary.json", summary)
    if not result["success"]:
        raise SystemExit(
            "Replay failed physical verification; no training dataset exported"
        )
    trajectory = Path(result["trajectory"])
    manifest = json.loads((trajectory / "manifest.json").read_text())
    manifest.update(
        {
            k: v
            for k, v in summary.items()
            if k
            in (
                "collection_method",
                "source_attempt",
                "source_response_sha256",
                "provider_model",
                "api_calls",
            )
        }
    )
    write_json(trajectory / "manifest.json", manifest)
    summary["dataset"] = export_recordings(
        [trajectory], args.dataset_dir / tag / "train", split="train"
    )
    successful = [
        r["trajectory"] for r in replays if r["success"] and r.get("trajectory")
    ]
    if successful:
        summary["validation_dataset"] = export_recordings(
            successful, args.dataset_dir / tag / "validation", split="validation"
        )
    write_json(run_dir / "summary.json", summary)
    print(
        json.dumps(
            {
                "train": summary["dataset"],
                "validation": summary.get("validation_dataset"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
