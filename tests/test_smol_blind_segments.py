from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "teacher"))
from compare_smol_blind_segments import BLIND, classify_interruptions, completed_prefix


def test_segmented_prefix_never_replays_or_picks_from_completed_trials(tmp_path):
    original, resumed = tmp_path / "first", tmp_path / "replacement"
    (original / "layout-30").mkdir(parents=True)
    (resumed / "layout-31").mkdir(parents=True)
    segments = [(original, {}), (resumed, {})]
    assert list(completed_prefix([30, 31, 32], segments)) == [30, 31]
    (resumed / "layout-30").mkdir()
    with pytest.raises(ValueError, match="duplicate"):
        completed_prefix([30, 31, 32], segments)


def test_segmented_prefix_rejects_a_missing_earlier_verdict(tmp_path):
    (tmp_path / "layout-32").mkdir()
    with pytest.raises(ValueError, match="contiguous"):
        completed_prefix([30, 31, 32], [(tmp_path, {})])


def test_winning_restarted_trial_is_excluded_from_uninterrupted_first_attempts():
    rows = [{"layout_id": i, "base": {"success": False}, "tuned": {"success": i == 31}} for i in (30, 31)]
    result = {"cohort": BLIND, "artifacts": {"base": "a", "tuned": "b"}, "layouts": rows,
              "pending": [32], "planned_layouts": 3}
    ledger = {"schema": "so101.smolvla_blind_interruptions.v1", "original_policy": "a", "selected_policy": "b",
              "events": [{"next_layout": 31}]}
    classify_interruptions(result, ledger)
    assert result["uninterrupted_first_attempts"] == {"layout_ids": [30], "trials": 1, "base": 0, "tuned": 0}
    assert result["finalized_after_restart"]["tuned"] == 1
    assert result["tuned_first_attempt_success_bounds"] == [0, 2]

