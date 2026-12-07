"""Archive native deltas, teacher demonstrations, action tapes and physics receipts."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


def pack(lab, root):
    base = lab / "run"
    if not all(
        (base / name).is_file()
        for name in (
            "scorecard.json",
            "spatial-scorecard.json",
            "reward-confirmation.json",
        )
    ):
        raise ValueError("All final scorecards are required")
    sources = sorted(p for p in (lab / "src").iterdir() if p.suffix in {".py", ".json"})
    entries = [(path, "source/" + path.name) for path in sources]
    entries += [
        (path, path.relative_to(lab).as_posix())
        for path in sorted(base.rglob("*"))
        if path.is_file()
        and path.suffix in {".json", ".jsonl", ".pt", ".npz", ".jpg", ".features"}
    ]
    historical = root / "mass-study"
    names = [
        "original.features",
        "new.features",
        "routing.pt",
        "round1.pt",
        "round2.pt",
        "lessons/second.json",
    ]
    reward = json.loads((base / "weights/reward4.json").read_bytes())
    for layout in reward["source_states"]:
        names.extend(
            f"acquisition/round1/snapshots/{layout}.{ext}" for ext in ("npz", "json")
        )
    entries.extend(
        (historical / name, "historical/mass-study/" + name) for name in names
    )
    manifest = {}
    target = lab / "native-continual-pick-study.zip"
    pending = target.with_suffix(".pending")
    with zipfile.ZipFile(
        pending, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4
    ) as archive:
        for path, name in entries:
            with path.open("rb") as fp:
                manifest[name] = hashlib.file_digest(fp, "sha256").hexdigest()
            archive.write(path, name)
        archive.writestr(
            "SHA256SUMS.json", json.dumps(manifest, sort_keys=True, indent=2)
        )
    with zipfile.ZipFile(pending) as archive:
        if archive.testzip() is not None:
            raise ValueError("Corrupt compressed evidence")
    pending.replace(target)
    with target.open("rb") as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()
    receipt = {
        "asset": target.name,
        "bytes": target.stat().st_size,
        "sha256": digest,
        "hashed_files": len(manifest),
    }
    (lab / "archive.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lab", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    pack(args.lab, args.root)
