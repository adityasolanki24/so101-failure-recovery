"""Package the protocols, teacher programs, learned heads and every audited trajectory."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from contexts import read
from train import RETRACT


def pack(initial, final, src, destination):
    result = read(final / "scorecard.json")
    cfg = result["protocol"]
    verified = sum(
        read(final / f"pick-replay-{bank}.json")["verified"] for bank in cfg["banks"]
    )
    if verified != len(result["rows"]):
        raise ValueError("Incomplete final-pick replays")
    film = final / "comparison.mp4"
    if not film.stat().st_size:
        raise ValueError("Missing replay video")
    result["diagnostic"] = read(final / "timing.json")
    result["initial_feasibility"] = {}
    for bank in cfg["banks"]:
        lessons = [
            read(p)
            for p in sorted((initial / "teaching" / bank / "base").glob("*.json"))
        ]
        result["initial_feasibility"][bank] = {
            "attempts": len(lessons),
            "verified": sum(r["verified"] for r in lessons),
            "verdicts": [
                {
                    k: r[k]
                    for k in ("color", "index", "terminal_tick", "place", "push_kept")
                }
                for r in lessons
            ],
        }
    result["separately_verified_pickups"] = verified
    (final / "published.json").write_text(
        json.dumps(result, separators=(",", ":")), encoding="utf8"
    )
    tmp = destination.with_suffix(".partial")
    with zipfile.ZipFile(
        tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4
    ) as z:
        for name in ("protocol-initial.json", "protocol.json", "program.py"):
            z.write(src / name, "source/" + name)
        z.writestr(
            "source/teacher-as-executed.py", RETRACT + (src / "program.py").read_text()
        )
        for a, b in (
            (initial / "frames", "frames"),
            (initial / "contexts", "contexts"),
            (initial / "teaching", "six-command-feasibility"),
            *((final / n, n) for n in ("teaching", "acquisition", "models", "test")),
        ):
            for p in sorted(a.rglob("*")):
                if p.is_file():
                    z.write(p, b + "/" + p.relative_to(a).as_posix())
        for name in (
            "timing.json",
            "frame-sources.json",
            "published.json",
            "comparison.mp4",
            "events.jsonl",
            *[f"pick-replay-{b}.json" for b in cfg["banks"]],
        ):
            z.write(final / name, name)
    tmp.replace(destination)
    with destination.open("rb") as f:
        h = hashlib.file_digest(f, "sha256").hexdigest()
    print(h, destination.stat().st_size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("initial", "final", "src", "destination"):
        p.add_argument(k, type=Path)
    pack(**vars(p.parse_args()))
