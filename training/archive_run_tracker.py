"""Export a completed worker timeline and deduplicated camera exposures for GitHub Pages."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

from run_tracker import events


def archive(source, out):
    timeline = events(source, with_controls=True)
    if not timeline or not timeline[-1]["data"].get("run_finished"):
        raise ValueError("A recorded run needs a terminal event")
    out.mkdir(parents=True, exist_ok=True)
    names, images = {}, {}
    for e in timeline:
        data = e["data"]
        keys = [data["camera"]] if data.get("camera") else []
        if e["stage"] == "teacher" and "overhead" in data:
            keys.extend(["frames/" + data["overhead"], "frames/" + data["wrist"]])
        for key in keys:
            if key in names:
                continue
            leaf = key.removeprefix("frames/")
            if key != "frames/" + leaf or not leaf.endswith(".jpg") or Path(leaf).name != leaf:
                raise ValueError("Unexpected frame path")
            path = source / key
            if not path.is_file():
                path = source / leaf
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            names[key] = digest
            if digest not in images:
                images[digest] = base64.b64encode(raw).decode("ascii")
    (out / "frames.json").write_text(json.dumps({"names": names, "jpeg": images}, separators=(",", ":")))
    (out / "events.json").write_text(
        json.dumps({"run": source.name, "events": timeline}, separators=(",", ":"))
    )
    return {"events": len(timeline), "camera_references": len(names), "distinct_images": len(images)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(archive(args.source, args.out))
