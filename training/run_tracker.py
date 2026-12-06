"""Read-only live view of a local experiment event stream."""

import argparse
import json
import re
from datetime import UTC, datetime
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

STAGES = ("setup", "rollout", "teacher", "verify", "train", "evaluate", "decision")
STATES = ("running", "complete", "blocked", "failed", "skipped")


def publish(folder, stage, state, message, *, round_id=0, **data):
    if stage not in STAGES or state not in STATES:
        raise ValueError("Unknown experiment stage or state")
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    event = {
        "time": datetime.now(UTC).isoformat(),
        "stage": stage,
        "state": state,
        "round": round_id,
        "message": message,
        "data": data,
    }
    raw = (json.dumps(event, ensure_ascii=True, allow_nan=False) + "\n").encode()
    with (folder / "events.jsonl").open("ab", buffering=0) as out:
        out.write(raw)
    return event


@lru_cache(maxsize=1024)
def motor_sample(path, modified):
    import numpy as np

    with np.load(path, allow_pickle=False) as store:
        controls = store["actions"]
        if controls.ndim != 2 or controls.shape[1] != 6 or not len(controls):
            raise ValueError("Expected a physical six-joint control recording")
        return {
            "ticks": len(controls),
            "first": controls[0].round(5).tolist(),
            "last": controls[-1].round(5).tolist(),
        }


def events(folder, *, with_controls=False):
    path = folder / "events.jsonl"
    if not path.exists():
        return []
    lines = path.read_bytes().splitlines(keepends=True)
    records = [json.loads(line) for line in lines if line.endswith(b"\n")]
    if with_controls:
        for record in records:
            cam = record["data"].get("camera", "")
            if isinstance(cam, str) and re.fullmatch(r"frames/[a-zA-Z0-9_-]+\.jpg", cam):
                controls = folder / (Path(cam).stem + ".npz")
                if controls.is_file():
                    record["data"]["motor_sample"] = motor_sample(controls, controls.stat().st_mtime_ns)
    return records


def serve(folder, port):
    page = Path(__file__).resolve().parents[1] / "docs" / "run-tracker.html"

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            uri = urlsplit(self.path).path
            if uri in ("/", "/run-tracker.html"):
                body, mime = page.read_bytes(), "text/html; charset=utf-8"
            elif uri == "/events":
                body = json.dumps(
                    {"run": folder.name, "events": events(folder, with_controls=True)}
                ).encode()
                mime = "application/json"
            elif uri == "/camera.jpg" and (folder / "camera.jpg").exists():
                body, mime = (folder / "camera.jpg").read_bytes(), "image/jpeg"
            elif uri.startswith("/frames/") and uri.endswith(".jpg"):
                name = uri.removeprefix("/frames/")
                if not name or not all(c.isascii() and (c.isalnum() or c in "-_.") for c in name):
                    self.send_error(404)
                    return
                path = folder / "frames" / name
                if not path.is_file() and re.fullmatch(
                    r"r\d+-takeover-\d+\.(overhead|wrist)\.jpg", name
                ):
                    path = folder / name
                if not path.is_file():
                    self.send_error(404)
                    return
                body, mime = path.read_bytes(), "image/jpeg"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def log_message(self, *args):
            pass

    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--port", type=int, default=8767)
    args = cli.parse_args()
    serve(args.folder.resolve(), args.port)
