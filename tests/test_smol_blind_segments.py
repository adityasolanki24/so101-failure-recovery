from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "teacher"))
from compare_smol_blind_segments import completed_prefix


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

