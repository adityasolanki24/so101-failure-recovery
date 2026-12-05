"""Package the exact teacher evidence consumed by the single-task visual imitation fit."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from so101_recovery.volo.teacher_off_eval import sha


def package(roots, dest):
    folders = sorted((p for root in roots for p in root.glob("scene-*")), key=lambda p: p.name)
    if [p.name for p in folders] != [f"scene-{i:03d}" for i in range(96)]:
        raise ValueError("Expected the 96 separately registered expert training scenes")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(dest, "x", ZIP_DEFLATED, compresslevel=2) as archive:
        for folder in folders:
            trace = json.loads((folder / "aspire_trace.json").read_bytes())
            anchor = round(30 * trace["localizations"][-1]["time_s"])
            for name in ("manifest.json", "aspire_trace.json", "transitions.npz", "rgb_sha256.json",
                         f"overhead/frame_{anchor:06d}.png"):
                archive.write(folder / name, f"accepted/{folder.name}/{name}")
    print(f"{dest.stat().st_size} bytes, SHA-256 {sha(dest)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()
    package(args.sources, args.destination)
