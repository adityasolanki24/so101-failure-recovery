"""Alloy admission must fail closed before a LeRobot dataset is written."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

from env.world import write_json
from harness import dataset, dataset_admission
from telemetry import upload
from telemetry.recorder import sha256


def selected_run(tmp_path):
    run = tmp_path / "logs" / "run-001"
    attempt = run / "attempt_01"
    trajectory = attempt / "trajectory"
    trajectory.mkdir(parents=True)
    write_json(attempt / "result.json", {"success": True})
    write_json(trajectory / "manifest.json", {"physical_success": True})
    summary = {"run_dir": str(run), "status": "llm_verified", "attempts": []}
    dataset_admission.queue_datasets(
        SimpleNamespace(dataset_dir=tmp_path / "datasets"),
        summary,
        {"train": [{"success": True, "trajectory": str(trajectory)}]},
    )
    return run, summary


def test_export_waits_for_hosted_episode_and_remains_resumable(tmp_path, monkeypatch):
    run, summary = selected_run(tmp_path)
    summary["alloy"] = {
        "state": "retry_pending",
        "folder": str(tmp_path / "episode"),
        "recording_complete": True,
        "episode_id": "episode-001",
    }
    monkeypatch.setattr(
        dataset,
        "export_recordings",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("Dataset must not be exported before Alloy confirmation")
        ),
    )
    assert dataset_admission.admit_datasets(summary, wait_seconds=0) is False
    assert summary["dataset_status"] == "awaiting_alloy"
    assert (
        json.loads((run / "summary.json").read_text())["dataset_request"]
        == summary["dataset_request"]
    )


def test_only_exact_hosted_success_is_exported_with_provenance(tmp_path, monkeypatch):
    run, summary = selected_run(tmp_path)
    episode = tmp_path / "episode"
    episode.mkdir()
    write_json(
        episode / "metadata.json",
        {
            "episode_id": "episode-001",
            "summary": {"dataset_request": summary["dataset_request"]},
        },
    )
    summary["alloy"] = {
        "state": "uploaded",
        "folder": str(episode),
        "recording_complete": True,
        "episode_id": "episode-001",
    }
    calls = []

    def fake_export(recordings, output, *, split, alloy_receipt):
        calls.append((recordings, output, split, alloy_receipt))
        return {"root": str(output), "split": split}

    monkeypatch.setattr(dataset, "export_recordings", fake_export)
    monkeypatch.setattr(
        upload,
        "verify_ingestion",
        lambda folder: {
            "ingestion_verified": True,
            "outcome_verified": True,
            "file_id": "hosted-file",
            "storage_key": "uploads/sdk-uploads/so101/aspire/episode-001/recording.mcap",
            "recording_sha256": "mcap-hash",
            "metadata_sha256": "metadata-hash",
            "successful_stages": ["attempt_01"],
        },
    )
    assert dataset_admission.admit_datasets(summary, wait_seconds=0)
    assert summary["dataset_status"] == "exported"
    assert len(calls) == 1 and calls[0][2] == "train"
    assert calls[0][3]["file_id"] == "hosted-file"
    assert calls[0][3]["episode_id"] == "episode-001"
    assert dataset_admission.admit_datasets(summary, wait_seconds=0)
    assert len(calls) == 1  # Repeating admission never duplicates the dataset.
    assert (
        json.loads((run / "summary.json").read_text())["dataset_status"] == "exported"
    )


def test_hosted_event_must_confirm_the_selected_success(tmp_path, monkeypatch):
    _, summary = selected_run(tmp_path)
    episode = tmp_path / "episode"
    episode.mkdir()
    write_json(
        episode / "metadata.json",
        {
            "episode_id": "episode-001",
            "recording_complete": True,
            "success": True,
            "validation": {"topics": {"/task/events": {"messages": 2}}},
            "summary": {"dataset_request": summary["dataset_request"]},
        },
    )
    (episode / "recording.mcap").write_bytes(b"fixture")
    checksums = {
        name: sha256(episode / name) for name in ("metadata.json", "recording.mcap")
    }
    monkeypatch.setattr(
        upload,
        "expected_files",
        lambda folder: (json.loads((episode / "metadata.json").read_text()), checksums),
    )
    monkeypatch.setattr(
        upload, "configuration", lambda: ("https://fixture.invalid", "fixture-key")
    )
    monkeypatch.setattr(upload, "ROOT", tmp_path)
    (tmp_path / ".uploads").mkdir()
    write_json(
        tmp_path / ".uploads" / "episode-001.json",
        {
            "state": "uploaded",
            "remote_sha256_verified": True,
            "sha256": checksums,
            "path": "so101/aspire/episode-001",
        },
    )

    class FakeSQL:
        success = False
        duplicate_failure = False

        def fetch(self, query, params):
            if "file_list" in query:
                return [
                    {
                        "file_id": "hosted-file",
                        "ingestion_status": "ready",
                        "ingestion_error": None,
                    }
                ]
            events = [
                {
                    "data": {
                        "event": "attempt_result",
                        "payload": {
                            "stage": "attempt_01",
                            "success": self.success,
                            "execution": {"completed": True},
                            "physical_result": {"success": self.success},
                        },
                    }
                },
                {"data": {"event": "run_end", "payload": {"success": True}}},
            ]
            if self.duplicate_failure:
                events.insert(
                    1,
                    {
                        "data": {
                            "event": "attempt_result",
                            "payload": {
                                "stage": "attempt_01",
                                "success": False,
                                "execution": {"completed": True},
                                "physical_result": {"success": False},
                            },
                        }
                    },
                )
            return events

        def fetchval(self, query, params):
            return 2

    sql = FakeSQL()
    monkeypatch.setattr("alloy.sql.connect", lambda **kwargs: nullcontext(sql))
    assert upload.verify_ingestion(episode)["ingestion_verified"] is True
    assert upload.verify_ingestion(episode)["outcome_verified"] is False
    sql.success = True
    verified = upload.verify_ingestion(episode)
    assert verified["outcome_verified"] is True
    assert verified["successful_stages"] == ["attempt_01"]
    assert verified["recording_sha256"] == checksums["recording.mcap"]
    sql.duplicate_failure = True
    assert upload.verify_ingestion(episode)["outcome_verified"] is False
