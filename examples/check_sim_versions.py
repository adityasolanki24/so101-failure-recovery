"""Check the scoped simulator, camera, recording and proxy dependencies against the reference run."""
from importlib.metadata import PackageNotFoundError, version
import platform
from pathlib import Path
import sys


def main():
    file = Path(__file__).resolve().parents[1] / "requirements-sim-constraints.txt"
    issues = []
    count = 0
    for line in file.read_text(encoding="utf8").splitlines():
        if not line or line.startswith("#"):
            continue
        name, expected = line.split("==")
        try:
            actual = version(name)
        except PackageNotFoundError:
            actual = "missing"
        if actual != expected:
            issues.append(f"{name}: expected {expected}, found {actual}")
        count += 1
    print(f"Python {platform.python_version()} ({platform.system()}); reference was CPython 3.12.4 on Windows.")
    if sys.version_info[:2] != (3, 12):
        issues.append("The reference environment requires Python 3.12.")
    if issues:
        raise SystemExit("\n".join(issues))
    print(f"All {count} scoped package versions match the recorded simulation environment.")


if __name__ == "__main__":
    main()
