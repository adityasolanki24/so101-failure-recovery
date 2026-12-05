"""Upload finalized episodes outside control; retain a durable, retryable local manifest."""

import argparse
import json
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse

from .common import ROOT, settings, write_json
from .privacy import Sanitizer
from .recorder import sha256, validate_recording


class UploadConflict(RuntimeError):
    pass


def configuration():
    values = settings()
    return tuple(
        (values.get(name) or "").strip() for name in ("ALLOY_DATA_URL", "ALLOY_API_KEY")
    )


def expected_files(folder: Path):
    metadata = json.loads((folder / "metadata.json").read_text())
    if not (folder / "recording.mcap").is_file():
        raise ValueError(
            "No finalized recording.mcap; partial recordings are never uploaded"
        )
    validate_recording(folder / "recording.mcap")
    if set(path.name for path in folder.iterdir()) != {
        "recording.mcap",
        "metadata.json",
    }:
        raise ValueError(
            "Episode upload folder must contain only recording.mcap and metadata.json"
        )
    return metadata, {
        name: sha256(folder / name) for name in ("metadata.json", "recording.mcap")
    }


def remote_files(store, remote_path):
    token = None
    files = []
    while True:
        page = store.list_files(
            path=remote_path, recursive=True, continuation_token=token
        )
        files.extend(page.files)
        token = page.next_token
        if token is None:
            return files


def transfer(store, folder: Path, remote_path: str, checksums: dict):
    """Download/check duplicates; resume a partial upload without silently overwriting."""
    prefix = f"uploads/sdk-uploads/{remote_path}/"
    present = remote_files(store, remote_path)
    verified = set()
    with tempfile.TemporaryDirectory(prefix="so101-verify-") as temporary:
        for item in present:
            if not item.key.startswith(prefix):
                raise UploadConflict("Remote listing returned an unexpected prefix")
            name = item.key[len(prefix) :]
            if name not in checksums:
                raise UploadConflict(f"Unexpected remote file in episode: {name}")
            target = Path(temporary) / name
            store.download_file(item.key, target)
            if sha256(target) != checksums[name]:
                raise UploadConflict(
                    f"Remote checksum differs for {name}; no files overwritten"
                )
            verified.add(name)
        if not present:
            store.upload_folder(str(folder), path=remote_path, overwrite=False)
        else:
            for name in ("metadata.json", "recording.mcap"):
                if name not in verified:
                    store.upload_file(
                        str(folder / name), path=remote_path, overwrite=False
                    )
        final = remote_files(store, remote_path)
        if {item.key for item in final} != {prefix + name for name in checksums}:
            raise RuntimeError(
                "Upload returned but expected remote keys are not all visible"
            )
        for item in final:
            name = item.key[len(prefix) :]
            if item.size != (folder / name).stat().st_size:
                raise UploadConflict(f"Remote size differs for {name}")
            if name not in verified:
                target = Path(temporary) / name
                store.download_file(item.key, target)
                if sha256(target) != checksums[name]:
                    raise UploadConflict(
                        f"Remote checksum verification failed for {name}"
                    )
    return {
        "prefix": prefix,
        "keys": sorted(item.key for item in final),
        "remote_sha256_verified": True,
        "ingestion_verified": False,
        "camera_replay_verified": False,
        "mission_verified": False,
    }


def enqueue_and_upload(
    folder: Path,
    *,
    disabled=False,
    manifests=None,
    attempts=3,
    connect=None,
    sleep=time.sleep,
):
    folder = folder.resolve()
    manifests = manifests or ROOT / ".uploads"
    manifests.mkdir(parents=True, exist_ok=True)
    metadata, checksums = expected_files(folder)
    episode_id = metadata["episode_id"]
    remote_path = f"so101/aspire/{episode_id}"
    manifest_path = manifests / f"{episode_id}.json"
    manifest = {
        "episode_id": episode_id,
        "local_folder": str(folder),
        "path": remote_path,
        "sha256": checksums,
        "state": "pending",
        "attempts": 0,
    }
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous["sha256"] != checksums:
            raise UploadConflict(
                "Finalized local episode changed since upload was queued"
            )
        manifest = previous
    url, key = configuration()
    sanitizer = Sanitizer()
    if disabled:
        manifest.update(state="local_only", error=None)
    elif not url or not key:
        manifest.update(
            state="pending_credentials",
            error="Configure ALLOY_API_KEY and ALLOY_DATA_URL",
        )
    elif urlparse(url).scheme != "https":
        manifest.update(
            state="configuration_error",
            error="ALLOY_DATA_URL must be the HTTPS Catalog endpoint",
        )
    else:
        if connect is None:
            try:
                from alloy import storage
            except ImportError:
                manifest.update(
                    state="pending_sdk",
                    error="Run uv sync --frozen to install alloy-sdk",
                )
                write_json(manifest_path, manifest)
                return manifest
            connect = storage.connect
        for attempt in range(attempts):
            manifest["attempts"] += 1
            try:
                with connect(base_url=url, api_key=key, timeout=30) as store:
                    remote = transfer(store, folder, remote_path, checksums)
                manifest.update(state="uploaded", error=None, **remote)
                break
            except UploadConflict as error:
                manifest.update(state="conflict", error=sanitizer.text(str(error)))
                break
            except Exception as error:
                manifest.update(
                    state="retry_pending",
                    error=sanitizer.text(f"{type(error).__name__}: {error}"),
                )
                write_json(manifest_path, manifest)
                if attempt + 1 < attempts:
                    sleep(min(2**attempt, 8))
    write_json(manifest_path, manifest)
    print(f"Alloy upload {episode_id}: {manifest['state']}", flush=True)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("upload")
    one.add_argument("episode_folder", type=Path)
    verify = sub.add_parser(
        "verify", help="Check Alloy ingestion and actual decoded topic counts"
    )
    verify.add_argument("episode_folder", type=Path)
    admit = sub.add_parser(
        "admit", help="Resume Alloy verification and export a pending LeRobot dataset"
    )
    admit.add_argument("run_directory", type=Path)
    sub.add_parser("flush")
    sub.add_parser("status")
    args = parser.parse_args()
    if args.command == "upload":
        manifest = enqueue_and_upload(args.episode_folder)
        return 0 if manifest["state"] == "uploaded" else 2
    if args.command == "verify":
        result = verify_ingestion(args.episode_folder)
        print(json.dumps(result, indent=2))
        return 0 if result.get("ingestion_verified") else 2
    if args.command == "admit":
        from harness.dataset_admission import resume

        summary = resume(args.run_directory)
        print(
            json.dumps(
                {
                    "dataset_status": summary.get("dataset_status"),
                    "datasets": summary.get("datasets", []),
                    "error": summary.get("dataset_admission_error"),
                },
                indent=2,
            )
        )
        return 0 if summary.get("dataset_status") == "exported" else 2
    for path in sorted((ROOT / ".uploads").glob("*.json")):
        manifest = json.loads(path.read_text())
        if args.command == "flush" and manifest["state"] not in {
            "uploaded",
            "local_only",
            "conflict",
        }:
            try:
                manifest = enqueue_and_upload(Path(manifest["local_folder"]))
            except Exception as error:
                print(
                    Sanitizer().text(
                        f"{manifest['episode_id']}: {type(error).__name__}: {error}"
                    )
                )
                continue
        print(f"{manifest['episode_id']}  {manifest['state']}")
    return 0


def verify_ingestion(folder: Path):
    """The installed account uses Alloy's documented Source Registry SQL catalog."""
    from alloy import sql

    metadata, checksums = expected_files(folder)
    identifier = metadata["episode_id"]
    url, key = configuration()
    manifest_path = ROOT / ".uploads" / f"{identifier}.json"
    manifest = json.loads(manifest_path.read_text())
    mcap_key = f"uploads/sdk-uploads/{manifest['path']}/recording.mcap"
    result = {
        "ingestion_verified": False,
        "outcome_verified": False,
        "camera_replay_verified": False,
        "mission_verified": False,
    }
    if (
        manifest.get("state") != "uploaded"
        or not manifest.get("remote_sha256_verified")
        or manifest.get("sha256") != checksums
    ):
        result["verification_error"] = (
            "The uploaded Alloy episode has not passed remote byte verification"
        )
        return result
    try:
        with sql.connect(base_url=url, api_key=key, timeout=30) as db:
            rows = db.fetch(
                "SELECT file_id,ingestion_status,ingestion_error FROM alloy.mesh.file_list "
                "WHERE r2_key = $key LIMIT 1",
                params={"key": sql.param.utf8(mcap_key)},
            )
            if not rows:
                result["detail"] = "Uploaded file is not indexed in the SQL catalog yet"
            else:
                row = rows[0]
                result.update(row)
                if row["ingestion_status"] == "ready":
                    expected = metadata["validation"]["topics"]
                    # Alloy's typed messages view requires one equality topic
                    # filter in each query; an IN filter is not equivalent here.
                    actual = {}
                    for topic in expected:
                        actual[topic] = db.fetchval(
                            "SELECT count(*) FROM alloy.mesh.messages "
                            "WHERE file_id = $file AND topic = $topic",
                            params={
                                "file": sql.param.utf8(row["file_id"]),
                                "topic": sql.param.utf8(topic),
                            },
                        )
                    result["decoded_message_counts"] = actual
                    result["ingestion_verified"] = all(
                        actual.get(topic) == stats["messages"]
                        for topic, stats in expected.items()
                    )
                    if result["ingestion_verified"] and metadata.get("summary", {}).get(
                        "dataset_request"
                    ):
                        events = db.fetch(
                            "SELECT data FROM alloy.mesh.messages "
                            "WHERE file_id = $file AND topic = '/task/events' ORDER BY log_time",
                            params={"file": sql.param.utf8(row["file_id"])},
                        )
                        run_ends = []
                        attempts = {}
                        for item in events:
                            data = item["data"]
                            if hasattr(data, "as_py"):
                                data = data.as_py()
                            if isinstance(data, str):
                                data = json.loads(data)
                            payload = data["payload"]
                            if hasattr(payload, "as_py"):
                                payload = payload.as_py()
                            if isinstance(payload, str):
                                payload = json.loads(payload)
                            if data["event"] == "run_end":
                                run_ends.append(payload.get("success"))
                            elif data["event"] == "attempt_result":
                                passed = (
                                    payload.get("success") is True
                                    and payload.get("execution", {}).get("completed")
                                    is True
                                    and payload.get("physical_result", {}).get(
                                        "success"
                                    )
                                    is True
                                )
                                attempts.setdefault(payload.get("stage"), []).append(
                                    passed
                                )
                        required = [
                            entry["stage"]
                            for entries in metadata["summary"]["dataset_request"][
                                "groups"
                            ].values()
                            for entry in entries
                        ]
                        result["successful_stages"] = sorted(
                            stage
                            for stage, decisions in attempts.items()
                            if stage is not None and decisions == [True]
                        )
                        result["outcome_verified"] = (
                            metadata.get("recording_complete") is True
                            and metadata.get("success") is True
                            and run_ends == [True]
                            and len(required) == len(set(required))
                            and set(required) <= set(result["successful_stages"])
                        )
                        result["storage_key"] = mcap_key
                        result["recording_sha256"] = checksums["recording.mcap"]
                        result["metadata_sha256"] = checksums["metadata.json"]
    except Exception as error:
        result["verification_error"] = Sanitizer().text(
            f"{type(error).__name__}: {error}"
        )
    manifest.update(result)
    write_json(manifest_path, manifest)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
