"""Admit verified recovery trajectories only after their Alloy episode is indexed."""

import json
import time
from pathlib import Path

from env.world import write_json
from telemetry.recorder import sha256


def queue_datasets(args, summary, groups):
    """Save a durable export request without exporting before telemetry closes."""
    root = Path(summary["run_dir"]).resolve()
    selected = {}
    for split, results in groups.items():
        if split not in {"train", "validation", "manual"}:
            raise ValueError(f"Unknown dataset split: {split}")
        entries = []
        for result in results:
            if not result.get("success") or not result.get("trajectory"):
                continue
            trajectory = Path(result["trajectory"]).resolve()
            if trajectory.name != "trajectory" or not trajectory.is_relative_to(root):
                raise ValueError("Trajectory is outside this run")
            stage = trajectory.parent.relative_to(root).as_posix()
            entries.append(
                {
                    "stage": stage,
                    "result_sha256": sha256(trajectory.parent / "result.json"),
                    "manifest_sha256": sha256(trajectory / "manifest.json"),
                }
            )
        if entries:
            selected[split] = entries
    summary["datasets"] = []
    if selected:
        summary["dataset_request"] = {
            "schema": "so101.alloy_dataset_admission.v1",
            "output_root": str(Path(args.dataset_dir).resolve()),
            "groups": selected,
        }
        summary["dataset_status"] = "awaiting_alloy"
    else:
        summary["dataset_status"] = "no_verified_demonstrations"


def admit_datasets(summary, *, wait_seconds=120, poll_seconds=4):
    """Check the hosted outcome and export only the selected successful suffixes.

    The local physics gate remains authoritative. Alloy must independently expose
    the same successful attempt events from the byte-verified diagnostic episode.
    A pending upload or ingestion leaves the request resumable from summary.json.
    """
    request = summary.get("dataset_request")
    if not request:
        return True
    root = Path(summary["run_dir"]).resolve()
    summary_path = root / "summary.json"
    alloy = summary.get("alloy", {})
    if alloy.get("state") != "uploaded" or not alloy.get("recording_complete"):
        summary["dataset_status"] = "awaiting_alloy"
        summary["dataset_admission_error"] = (
            "Alloy upload or local recording is incomplete"
        )
        write_json(summary_path, summary)
        return False

    from telemetry.upload import verify_ingestion

    folder = Path(alloy["folder"])
    try:
        metadata = json.loads((folder / "metadata.json").read_text())
    except (OSError, ValueError) as exc:
        summary["dataset_status"] = "failed"
        summary["dataset_admission_error"] = (
            f"Local Alloy episode cannot be read: {exc}"
        )
        write_json(summary_path, summary)
        return False
    if (
        metadata.get("episode_id") != alloy.get("episode_id")
        or metadata.get("summary", {}).get("dataset_request") != request
    ):
        summary["dataset_status"] = "failed"
        summary["dataset_admission_error"] = (
            "Dataset request differs from the finalized Alloy episode"
        )
        write_json(summary_path, summary)
        return False
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            verified = verify_ingestion(folder)
        except Exception as exc:
            summary["dataset_status"] = "failed"
            summary["dataset_admission_error"] = f"{type(exc).__name__}: {exc}"
            write_json(summary_path, summary)
            return False
        if verified.get("ingestion_verified") and verified.get("outcome_verified"):
            break
        if (
            verified.get("verification_error")
            or verified.get("ingestion_error")
            or verified.get("ingestion_status") == "ready"
            and not verified.get("ingestion_verified")
            or verified.get("ingestion_verified")
            and not verified.get("outcome_verified")
        ):
            summary["dataset_status"] = "failed"
            summary["dataset_admission_error"] = (
                verified.get("verification_error")
                or "Hosted outcome differs from the successful local attempt"
            )
            write_json(summary_path, summary)
            return False
        if time.monotonic() >= deadline:
            summary["dataset_status"] = "awaiting_alloy"
            summary["dataset_admission_error"] = verified.get(
                "detail", "Alloy ingestion is pending"
            )
            write_json(summary_path, summary)
            return False
        time.sleep(min(poll_seconds, max(0, deadline - time.monotonic())))

    from .dataset import export_recordings

    receipt = {
        "schema": "so101.alloy_ingestion_receipt.v1",
        "episode_id": alloy["episode_id"],
        "file_id": verified["file_id"],
        "storage_key": verified["storage_key"],
        "recording_sha256": verified["recording_sha256"],
        "metadata_sha256": verified["metadata_sha256"],
        "successful_stages": verified["successful_stages"],
    }
    summary["alloy"]["dataset_receipt"] = receipt
    completed = {item["split"] for item in summary.get("datasets", [])}
    try:
        for split, entries in request["groups"].items():
            if split in completed:
                continue
            recordings = []
            for entry in entries:
                stage = (root / entry["stage"]).resolve()
                if (
                    not stage.is_relative_to(root)
                    or stage.relative_to(root).as_posix() != entry["stage"]
                ):
                    raise ValueError("Dataset request contains an invalid stage")
                trajectory = stage / "trajectory"
                if (
                    sha256(stage / "result.json") != entry["result_sha256"]
                    or sha256(trajectory / "manifest.json") != entry["manifest_sha256"]
                ):
                    raise ValueError(
                        f"Source changed after Alloy upload: {entry['stage']}"
                    )
                if entry["stage"] not in receipt["successful_stages"]:
                    raise ValueError(f"Alloy did not confirm success: {entry['stage']}")
                recordings.append(trajectory)
            output = Path(request["output_root"]) / root.name / split
            if output.exists():
                provenance = json.loads(
                    (output / "meta" / "recovery_sources.json").read_text()
                )
                if (
                    provenance.get("alloy_receipt") != receipt
                    or provenance.get("split") != split
                    or [
                        source["manifest_sha256"]
                        for source in provenance.get("sources", [])
                    ]
                    != [entry["manifest_sha256"] for entry in entries]
                ):
                    raise ValueError(
                        f"Existing dataset has different provenance: {output}"
                    )
                exported = {
                    "root": str(output),
                    "split": split,
                    "episodes": len(entries),
                    "frames": sum(source["frames"] for source in provenance["sources"]),
                    "format": "LeRobot v3.0",
                }
            else:
                print(
                    f"Exporting Alloy-verified {split} demonstrations: {output}",
                    flush=True,
                )
                exported = export_recordings(
                    recordings, output, split=split, alloy_receipt=receipt
                )
            summary["datasets"].append(exported)
            write_json(summary_path, summary)
        summary["dataset_status"] = "exported"
        summary.pop("dataset_admission_error", None)
        write_json(summary_path, summary)
        return True
    except Exception as exc:
        summary["dataset_status"] = "failed"
        summary["dataset_admission_error"] = f"{type(exc).__name__}: {exc}"
        write_json(summary_path, summary)
        return False


def resume(run_directory, *, wait_seconds=120):
    """Retry a pending upload/ingestion and export without rerunning the robot."""
    run_directory = Path(run_directory).resolve()
    summary = json.loads((run_directory / "summary.json").read_text())
    if not summary.get("dataset_request"):
        raise ValueError("This run has no pending dataset request")
    if Path(summary["run_dir"]).resolve() != run_directory:
        raise ValueError("Run summary path does not match the requested directory")
    if summary.get("dataset_status") == "exported":
        return summary
    from telemetry.upload import enqueue_and_upload

    folder = Path(summary["alloy"]["folder"])
    if summary["alloy"].get("state") != "uploaded":
        manifest = enqueue_and_upload(folder)
        summary["alloy"].update(
            state=manifest["state"], path=manifest["path"], error=manifest.get("error")
        )
    admit_datasets(summary, wait_seconds=wait_seconds)
    write_json(run_directory / "summary.json", summary)
    return summary
