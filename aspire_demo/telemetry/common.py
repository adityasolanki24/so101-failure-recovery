"""Private configuration and atomic sidecars; no dependency on the sibling project."""

import json
import os
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]


def settings():
    # The demo's private file overrides the optional repository-wide file.
    values = {}
    for path in (ROOT.parent / ".env", ROOT / ".env"):
        values.update(dotenv_values(path, interpolate=False))
    return {**values, **os.environ}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)
