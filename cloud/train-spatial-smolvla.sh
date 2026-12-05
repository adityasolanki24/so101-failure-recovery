#!/usr/bin/env bash
# Run on the isolated L4 after the original LeRobot dataset and pinned source code arrive.
set -euo pipefail
cd "${1:?experiment workspace required}"
py="${PYTHON:-/opt/hack/venv/bin/python}"
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/spatial-code/src"
mkdir -p spatial-code
"$py" -m zipfile -e spatial-native.zip spatial-code
"$py" - <<'PY'
import hashlib, json
from pathlib import Path
root = Path("dataset-calibrated-v4-expanded")
expected = json.loads(Path("expanded-files.json").read_bytes())
for name, pin in expected.items():
    with (root / name).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != pin:
            raise ValueError(f"Expanded release differs at {name}")
print(f"Verified all {len(expected)} members of the approved release", flush=True)
PY
if [[ ! -f dataset-spatial112/meta/teaching_sources.json ]]; then
    "$py" -u spatial-code/training/prepare_spatial_dataset.py dataset-calibrated-v4-expanded dataset-spatial112
fi
if [[ ! -f base-spatial112/smolvla_adaptation.json ]]; then
    "$py" -u spatial-code/training/prepare_smolvla.py dataset-spatial112 base-spatial112 --spatial
fi
"$py" -u spatial-code/training/finetune_smolvla.py base-spatial112 dataset-spatial112 spatial-tuned \
    --device cuda --steps 1500 --batch-size 16 --learning-rate 0.0001 --save-every 500
