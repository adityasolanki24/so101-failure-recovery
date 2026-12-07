"""Bundle the frozen heads, supervised windows and evidence of physical replay."""

import argparse
import hashlib
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from run_tracker import publish


def pack(out, source, dest):
    report = json.loads((out / "scorecard.json").read_bytes())
    frame = json.loads((out / "frame" / "scorecard.json").read_bytes())
    if frame["replayed"] != 64:
        raise ValueError("Incomplete goal-relative comparison")
    verify = json.loads((out / "uninterrupted.json").read_bytes())
    if report["replayed"] != 448 or any(
        len(verify[b]["demonstration_revisits"]) != 8 for b in ("a", "b")
    ):
        raise ValueError("Incomplete verification")
    for bank, record in report["training"].items():
        if (
            hashlib.sha256(
                (out / "models" / bank / "native.pt").read_bytes()
            ).hexdigest()
            != record["sha256"]
        ):
            raise ValueError("Unexpected model")
    runtime = {"platform": platform.platform(), "python": platform.python_version()}
    for name in ("torch", "mujoco", "numpy", "transformers", "lerobot"):
        try:
            runtime[name] = version(name)
        except PackageNotFoundError:
            runtime[name] = "source checkout"
    (out / "runtime.json").write_text(json.dumps(runtime, indent=2))
    if not (out / "comparison.mp4").stat().st_size:
        raise ValueError("Missing video")
    if (
        not (out / "frame" / "comparison.mp4").stat().st_size
        or not (out / "bowl-cue.json").is_file()
    ):
        raise ValueError("Incomplete secondary evidence")
    publish(
        out,
        "decision",
        "complete",
        "Verified the native head, the camera intervention and the goal-relative controller",
        round_id=4,
        run_finished=True,
        native=report["counts"],
        goal_relative=frame["counts"],
    )
    with ZipFile(dest.with_suffix(".partial"), "w", ZIP_DEFLATED, compresslevel=3) as z:
        for file in sorted(out.rglob("*")):
            if (
                file.is_file()
                and not file.is_symlink()
                and file.resolve() != dest.resolve()
            ):
                z.write(file, "run/" + file.relative_to(out).as_posix())
        for file in sorted(source.iterdir()):
            if file.suffix in (".json", ".py"):
                z.write(file, "source/" + file.name)
    dest.with_suffix(".partial").replace(dest)
    with dest.open("rb") as stream:
        receipt = {
            "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
            "bytes": dest.stat().st_size,
        }
    print(json.dumps(receipt))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "source", "dest"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    pack(a.out, a.source, a.dest)
