#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if command -v uv >/dev/null 2>&1; then
    uv sync --frozen --extra test --extra dataset --quiet
else
    if [[ ! -x .venv/bin/python ]]; then
        python3 -m venv .venv
    fi
    .venv/bin/python -m pip install --quiet -r requirements.txt
    .venv/bin/python -m pip install --quiet -r requirements-dataset.txt
fi
.venv/bin/python scripts/fetch_assets.py
exec .venv/bin/python -m demo "$@"
