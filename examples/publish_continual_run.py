"""Upload the recorded training and evaluation timeline to Alloy and check its indexed counts."""

import argparse
import base64
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from alloy import sql, storage
from alloy_storage import credentials
from mcap.writer import Writer
from publish_pick_evaluation import file_digest, put


def publish(folder, prefix):
    events = [json.loads(line) for line in (folder / "events.jsonl").read_bytes().splitlines() if line]
    if not events[-1]["data"].get("run_finished"):
        raise ValueError("Run has not finished")
    path = folder / "continual-run.mcap"
    counts = Counter()
    with path.open("wb") as stream:
        w = Writer(stream)
        w.start()
        channels = {}
        event_type = {
            "type": "object",
            "properties": {
                "stage": {"type": "string"},
                "state": {"type": "string"},
                "message": {"type": "string"},
                "round": {"type": "integer"},
                "data": {"type": "object"},
                "time": {"type": "string"},
            },
        }
        sid = w.register_schema("so101.TrainingEvent", "jsonschema", json.dumps(event_type).encode())
        topic = "/so101/continual/events"
        channels[topic] = w.register_channel(topic, "json", sid)
        image_schema = {
            "type": "object",
            "properties": {"format": {"type": "string"}, "data": {"type": "string"}},
        }
        sid = w.register_schema("so101.CameraFrame", "jsonschema", json.dumps(image_schema).encode())
        for cam in ("overhead", "wrist"):
            key = "/camera/" + cam
            channels[key] = w.register_channel(key, "json", sid)
        for event in events:
            t = int(datetime.fromisoformat(event["time"]).timestamp() * 1e9)
            w.add_message(channels[topic], t, json.dumps(event).encode(), t, counts[topic])
            counts[topic] += 1
            data = event["data"]
            frames = {"overhead": data["camera"]} if data.get("camera") else {}
            if event["stage"] == "teacher" and "overhead" in data:
                frames = {n: "frames/" + data[n] for n in ("overhead", "wrist")}
            for name, rel in frames.items():
                frame = (folder / rel).read_bytes()
                key = "/camera/" + name
                raw = json.dumps(
                    {"format": "jpeg", "data": base64.b64encode(frame).decode("ascii")}
                ).encode()
                w.add_message(channels[key], t, raw, t, counts[key])
                counts[key] += 1
        w.finish()
    config = credentials()
    with storage.connect(**config) as store:
        key = put(store, path, prefix)
    with sql.connect(**config) as db:
        until = time.monotonic() + 240
        while time.monotonic() < until:
            rows = db.fetch(
                "SELECT file_id, ingestion_status, ingestion_error FROM alloy.mesh.file_list WHERE r2_key=$key",
                params={"key": sql.param.utf8(key)},
            )
            if len(rows) == 1 and rows[0]["ingestion_status"] == "ready":
                break
            if rows and rows[0]["ingestion_error"]:
                raise RuntimeError(rows[0]["ingestion_error"])
            time.sleep(3)
        else:
            raise TimeoutError("Alloy ingestion is pending")
        for topic, expected in counts.items():
            actual = db.fetchval(
                f"SELECT count(*) FROM alloy.mesh.messages WHERE file_id=$id AND topic='{topic}'",
                params={"id": sql.param.utf8(rows[0]["file_id"])},
            )
            if actual != expected:
                raise ValueError(f"Hosted {topic} count differs")
    link = (
        "https://aus.usealloy.ai/storage/data?modal=inspect&files="
        + quote(quote(key.removeprefix("uploads/"), safe=""), safe="")
        + f"&size={path.stat().st_size}"
    )
    return {
        "file_id": rows[0]["file_id"],
        "key": key,
        "sha256": file_digest(path),
        "counts": dict(counts),
        "url": link,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--prefix", required=True)
    args = p.parse_args()
    result = publish(args.folder, args.prefix)
    (args.folder / "alloy-receipt.json").write_text(json.dumps(result, indent=2))
    print(result["url"])
