"""Package only the audited runs and pinned weights, omitting superseded setup diagnostics."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from run_tracker import publish


def pack(root, protocol, archive):
    run = root / "run"
    sections = {
        name: json.loads((run / (name + "-audit.json")).read_bytes())
        for name in ("meta", "so", "mt50", "router", "variants", "takeover")
    }
    videos = ("metaworld.mp4", "so101-chains.mp4")
    if (
        not all((run / video).is_file() for video in videos)
        or len(sections["mt50"]["counts"]) != 50
    ):
        raise ValueError("The evidence is incomplete")
    receipts = {
        n: json.loads((root / (n + "-sources.json")).read_bytes())
        for n in ("public", "smol", "smol-vlm")
    }
    public = {
        "protocol": json.loads(protocol.read_bytes()),
        "full": sections["mt50"],
        "meta": sections["meta"],
        "so": sections["so"],
        "router": sections["router"],
        "variants": sections["variants"],
        "takeover": sections["takeover"],
        "published_models": receipts,
    }
    (run / "scorecard.json").write_text(
        json.dumps(public, separators=(",", ":")), encoding="utf8"
    )
    journal = run / "events.jsonl"
    events = [json.loads(s) for s in journal.read_bytes().splitlines()]
    if not events[-1]["data"].get("run_finished"):
        publish(
            run,
            "decision",
            "complete",
            "Audited native and public-policy benchmarks complete",
            round_id=5,
            run_finished=True,
            metaworld_tasks=50,
            paired_full_suite_starts=500,
            native_motor_parameters=sections["so"]["misses"]["learned_parameters"],
        )
    with zipfile.ZipFile(
        archive.with_suffix(".part"),
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=4,
    ) as z:
        z.write(protocol, "protocol.json")
        for n in receipts:
            z.write(root / (n + "-sources.json"), "sources/" + n + ".json")
        for p in sorted(run.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(run)
            first = rel.parts[0]
            if first in ("features", "matched", "corrections"):
                continue
            if first == "metaworld" and not (
                p.name.startswith("smolvla") or p.name.startswith("expert")
            ):
                continue
            z.write(p, "run/" + rel.as_posix())
    archive.with_suffix(".part").replace(archive)
    with archive.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    print(archive.name, archive.stat().st_size, checksum, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "protocol", "archive"):
        p.add_argument(k, type=Path)
    pack(**vars(p.parse_args()))
