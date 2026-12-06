"""Mirror an experiment through an SSH-forwarded worker for the local side panel."""

import argparse
import json
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

from run_tracker import events


def mirror(worker, folder):
    endpoint = urlsplit(worker)
    if endpoint.scheme != "http" or endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Use a loopback SSH-forwarded HTTP endpoint")
    folder.mkdir(exist_ok=True, parents=True)
    frames = folder / "frames"
    frames.mkdir(exist_ok=True)
    existing = events(folder)
    seen = {e["time"] for e in existing}

    def fetch(name):
        with urlopen(worker.rstrip("/") + "/" + name, timeout=8) as response:
            return response.read()

    def image(name):
        leaf = name.removeprefix("frames/")
        if not leaf.endswith(".jpg") or not all(
            c.isascii() and (c.isalnum() or c in "._-") for c in leaf
        ):
            raise ValueError("Unexpected camera filename")
        target = frames / leaf
        if not target.exists():
            pending = target.with_suffix(".part")
            pending.write_bytes(fetch(name))
            pending.replace(target)

    def controls(cam):
        leaf = Path(cam).stem + ".npz"
        target = folder / leaf
        if not target.exists():
            pending = target.with_suffix(".part")
            pending.write_bytes(fetch(leaf))
            pending.replace(target)

    # Backfill observations already seen by a restarted live viewer.
    for e in existing:
        if e["data"].get("camera"):
            controls(e["data"]["camera"])
    if existing and existing[-1]["data"].get("run_finished"):
        return

    while True:
        try:
            raw = fetch("events.jsonl")
            for line in raw.splitlines(keepends=True):
                if not line.endswith(b"\n"):
                    continue
                event = json.loads(line)
                data = event["data"]
                if event["time"] in seen:
                    continue
                if data.get("camera"):
                    image(data["camera"])
                    controls(data["camera"])
                if event["stage"] == "teacher" and "overhead" in data:
                    image(data["overhead"])
                    image(data["wrist"])
                with (folder / "events.jsonl").open("ab") as out:
                    out.write(line)
                seen.add(event["time"])
                if data.get("run_finished"):
                    return
        except OSError as exc:
            print(f"Waiting for the worker connection: {exc}", flush=True)
        time.sleep(1.5)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("worker")
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    mirror(args.worker, args.folder)
