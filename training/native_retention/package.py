"""Bundle native weight slices, demonstrations, evidence and the exact protocol."""

import argparse
import hashlib
import time
import zipfile
from pathlib import Path

from episodes import read


def pack(out, src, dest):
    for _ in range(600):
        if (out / "export-replay.json").exists():
            break
        time.sleep(2)
    export = read(out / "export-replay.json")
    if set(export["trials"]) != {"pick", "place"}:
        raise ValueError("Incomplete full-checkpoint export verification")
    report = read(out / "scorecard.json")
    if report["verified_trials"] != 576 or not (out / "comparison.mp4").stat().st_size:
        raise ValueError("Incomplete evidence")
    for bank in report["protocol"]["banks"]:
        for arm in ("misses", "fresh"):
            path = out / "models" / bank / (arm + ".pt")
            if (
                hashlib.sha256(path.read_bytes()).hexdigest()
                != report["training"][bank][arm]["sha256"]
            ):
                raise ValueError("Model checksum mismatch")
    with zipfile.ZipFile(
        dest.with_suffix(".partial"),
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=3,
    ) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                z.write(p, "run/" + p.relative_to(out).as_posix())
        for p in sorted(src.iterdir()):
            if p.suffix in (".py", ".json"):
                z.write(p, "source/" + p.name)
    dest.with_suffix(".partial").replace(dest)
    with dest.open("rb") as stream:
        print(
            hashlib.file_digest(stream, "sha256").hexdigest(),
            dest.stat().st_size,
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "src", "dest"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    pack(a.out, a.src, a.dest)
