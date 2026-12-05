"""Publish scored student rollouts to hosted Alloy and verify the indexed outcome and control counts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time
from urllib.parse import quote

from alloy import sql, storage
from alloy_storage import credentials


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def put(store, path, folder):
    key = f"uploads/sdk-uploads/{folder}/{path.name}"
    try:
        store.upload_file(path, path=folder, overwrite=False)
    except storage.AlloyStorageConflictError:
        pass  # Resuming an immutable upload still requires a byte-for-byte readback.
    with tempfile.TemporaryDirectory() as temp:
        copy = Path(temp) / path.name
        store.download_file(key, copy)
        if file_digest(copy) != file_digest(path):
            raise ValueError(f"Hosted bytes differ for {key}")
    return key


def verify_index(config, key, meta):
    n = meta["model_queries"]
    expected = {"/camera/overhead": n, "/camera/wrist": n, "/so101/control": meta["control_ticks"],
                "/so101/learned_chunk": n, "/so101/pick_outcome": 1}
    with sql.connect(**config) as db:
        deadline = time.monotonic() + 360
        while time.monotonic() < deadline:
            rows = db.fetch("SELECT file_id, ingestion_status, ingestion_error FROM alloy.mesh.file_list WHERE r2_key=$key",
                            params={"key": sql.param.utf8(key)})
            if len(rows) == 1 and rows[0]["ingestion_status"] == "ready":
                break
            if any(row["ingestion_error"] for row in rows):
                raise RuntimeError(f"Ingestion failed for {key}: {rows}")
            time.sleep(4)
        else:
            raise TimeoutError(f"Alloy indexing still pending for {key}")
        file_id = rows[0]["file_id"]
        params = {"id": sql.param.utf8(file_id)}
        outcome, = db.fetch("SELECT data['success'] AS success, data['reason'] AS reason, "
                            "data['teacher_actions'] AS teacher_actions, data['max_lift_m'] AS max_lift_m, "
                            "data['longest_hold_s'] AS longest_hold_s FROM alloy.mesh.messages "
                            "WHERE file_id=$id AND topic='/so101/pick_outcome'", params=params)
        # Alloy resolves the typed message schema from a single literal topic filter.
        counts = {topic: db.fetchval(f"SELECT count(*) FROM alloy.mesh.messages WHERE file_id=$id AND topic='{topic}'",
                                     params=params) for topic in expected}
    mismatches = {}
    for k, value in outcome.items():
        # Indexed JSON may round its last binary digit differently from Python.
        if k in {"max_lift_m", "longest_hold_s"} and isinstance(value, (float, int)):
            if math.isclose(meta[k], value, rel_tol=0, abs_tol=2 * math.ulp(meta[k])):
                continue
        if meta[k] != value:
            mismatches[k] = (meta[k], value)
    if counts != expected or mismatches:
        raise ValueError(f"Indexed values differ for {key}: outcomes={mismatches}, counts={counts}, expected={expected}")
    return {"file_id": file_id, "verdict": outcome, "topic_counts": counts}


def publish(root, prefix, layouts):
    run = json.loads((root / "run.json").read_bytes())
    run_sha = hashlib.sha256(json.dumps(run, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if run["contract"]["teacher"] != "disabled" or len(set(layouts)) != len(layouts):
        raise ValueError("Expected distinct teacher-off trials")
    config = credentials()
    with storage.connect(**config) as store:
        put(store, root / "run.json", prefix)

    def episode(i):
        folder = root / f"layout-{i}"
        meta = json.loads((folder / "metadata.json").read_bytes())
        mcap = folder / "episode.mcap"
        if (meta["run_sha256"] != run_sha or meta["layout_id"] != i or meta["teacher_actions"] != 0
                or file_digest(mcap) != meta["mcap_sha256"]):
            raise ValueError(f"Invalid local trial in {folder}")
        with storage.connect(**config) as store:
            remote_folder = f"{prefix}/{folder.name}"
            key = put(store, mcap, remote_folder)
            put(store, folder / "metadata.json", remote_folder)
        receipt = verify_index(config, key, meta)
        encoded = quote(quote(key.removeprefix("uploads/"), safe=""), safe="")
        print(f"Hosted verdict verified for layout {i}", flush=True)
        return {"layout": i, "sha256": meta["mcap_sha256"], "storage_key": key,
                "inspect": f"https://aus.usealloy.ai/storage/data?modal=inspect&files={encoded}&size={mcap.stat().st_size}",
                **receipt}

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(episode, layouts))
    return {"policy": run["policy"]["artifact_identity"], "run_sha256": run_sha, "layouts": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--prefix", required=True)
    p.add_argument("--layouts", type=int, nargs="+", required=True)
    args = p.parse_args()
    result = publish(args.run, args.prefix.rstrip("/"), args.layouts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(args.out)
