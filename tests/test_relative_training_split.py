"""Check both persisted auxiliary manifest formats before fitting GR00T relative statistics."""

import json
import shutil
from pathlib import Path

import pytest


def test_primary_and_expanded_training_split(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(repo / "training"))
    from prepare_relative_groot import PRIMARY_SPLIT, SPLITS, verify_training_episodes

    meta = tmp_path / "meta"
    meta.mkdir()
    rows = []
    for sha, (name, keys) in SPLITS.items():
        shutil.copyfile(repo / "teacher" / name, meta / name)
        split = json.loads((meta / name).read_text())
        row = {
            "source_kind": "auxiliary_synthetic_expert_first_attempt",
            "split": "auxiliary_training",
            "seed": split[keys[0]][0],
        }
        if sha != PRIMARY_SPLIT:
            row["split_sha256"] = sha
        rows.append(row)
    expanded = rows[-1]["split_sha256"]
    manifest = {
        "auxiliary_experts": {"split_sha256": expanded},
        "earlier_auxiliary_cohorts": [{"split_sha256": PRIMARY_SPLIT}],
        "sources": rows,
    }
    verify_training_episodes(tmp_path, manifest)
    rows[0]["seed"] = -1
    with pytest.raises(ValueError, match="outside the training split"):
        verify_training_episodes(tmp_path, manifest)


def test_main_gate_excludes_unseen_layouts(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "training"))
    from prepare_relative_groot import verify_training_episodes

    with pytest.raises(ValueError, match="outside development"):
        verify_training_episodes(tmp_path, {"sources": [{"layout_id": 7}]})
