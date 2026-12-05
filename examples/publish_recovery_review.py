"""Upload an ASPIRE review package, then verify the model provenance, verdict and episode length in Alloy SQL."""
import argparse
import json
import math
from pathlib import Path
import tempfile
import time
from urllib.parse import quote
from zipfile import ZipFile

from alloy import sql, storage
from alloy_storage import credentials
from publish_pick_evaluation import file_digest, put


def publish(directory, prefix):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    checksums = json.loads((directory / "checksums.json").read_bytes())
    live = manifest["schema"] in ("so101.live_model_aspire_recovery.v1", "so101.grasp_branch_demo.v1")
    ticks = manifest["teacher_ticks"] if live else manifest["ticks"]
    config = credentials()
    for name in ("review.mcap", "manifest.json", "source.zip"):
        if file_digest(directory / name) != checksums[name]["sha256"]:
            raise ValueError(f"Review package changed: {name}")
    hosted = {}
    with storage.connect(**config) as store:
        for name in ("review.mcap", "manifest.json"):
            key = put(store, directory / name, prefix)
            hosted[name] = checksums[name]["sha256"]
            if name == "review.mcap":
                review_key = key
        if live:
            with ZipFile(directory / "source.zip") as archive, tempfile.TemporaryDirectory() as tmp:
                provenance = {name: json.loads(archive.read(name)) for name in (
                    "authorship.json", "failure.json", "response.json", "aspire_trace.json")}
                provenance["program.py"] = archive.read("program.py").decode("utf8")
                sidecar = Path(tmp) / "model-program.json"
                sidecar.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf8")
                put(store, sidecar, prefix)
                hosted[sidecar.name] = file_digest(sidecar)
    with sql.connect(**config) as db:
        params = {"key": sql.param.utf8(review_key)}
        deadline = time.monotonic() + 360
        while time.monotonic() < deadline:
            files = db.fetch("SELECT file_id, ingestion_status, ingestion_error FROM alloy.mesh.file_list WHERE r2_key=$key",
                             params=params)
            if len(files) == 1 and files[0]["ingestion_status"] == "ready":
                break
            if any(f["ingestion_error"] for f in files):
                raise RuntimeError(f"Alloy indexing failed for {review_key}")
            time.sleep(4)
        else:
            raise TimeoutError(f"Alloy indexing pending for {review_key}")
        file_id = files[0]["file_id"]
        params = {"id": sql.param.utf8(file_id)}
        fields = ["lift_m", "hold_s", "ticks", "first_pick", "source_manifest_sha256", "base_mcap_sha256"]
        if live:
            fields.extend(("success", "reason", "model", "program_sha256"))
        select = ", ".join(f"data['{field}'] AS {field}" for field in fields)
        outcome, = db.fetch(f"SELECT {select} FROM alloy.mesh.messages WHERE file_id=$id AND topic='/so101/review/outcome'", params=params)
        counts = {topic: db.fetchval(f"SELECT count(*) FROM alloy.mesh.messages WHERE file_id=$id AND topic='{topic}'",
                                     params=params) for topic in ("/camera/overhead", "/camera/wrist", "/so101/review/teacher_action")}
    expected = {"ticks": ticks, "first_pick": not live, "source_manifest_sha256": checksums["manifest.json"]["sha256"],
                "base_mcap_sha256": manifest["source"]["source_mcap_sha256"] if live else manifest["baseline"]["mcap_sha256"]}
    if live:
        expected.update(success=manifest["verdict"]["success"], reason=manifest["verdict"]["reason"],
                        model=manifest["model"], program_sha256=manifest["sha256"]["program.py"])
    if any(outcome[k] != v for k, v in expected.items()) or any(c != ticks for c in counts.values()):
        raise ValueError("Hosted outcome, provenance or synchronized topic lengths differ from the source")
    for field in ("lift_m", "hold_s"):
        local = manifest["verdict"][field]
        if not math.isclose(outcome[field], local, rel_tol=0, abs_tol=2 * math.ulp(local)):
            raise ValueError(f"Indexed physical measurement changed: {field}")
    encoded = quote(quote(review_key.removeprefix("uploads/"), safe=""), safe="")
    return {"file_id": file_id, "outcome": outcome, "topic_counts": counts, "hosted_readback_sha256": hosted,
            "source_archive_sha256": checksums["source.zip"]["sha256"],
            "inspect": f"https://aus.usealloy.ai/storage/data?modal=inspect&files={encoded}&size={checksums['review.mcap']['bytes']}"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--prefix", required=True)
    args = parser.parse_args()
    receipt = publish(args.review, args.prefix.rstrip("/"))
    tmp = args.receipt.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt, indent=2) + "\n")
    tmp.replace(args.receipt)
    print(receipt["inspect"])
