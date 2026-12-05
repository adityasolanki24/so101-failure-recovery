"""Check isolated auxiliary scene registration without requesting any blind predictions."""
from pathlib import Path

import pytest

from so101_recovery.volo.pick_gate import LAYOUTS


def test_blind_geometry_is_frozen_before_any_policy_calls(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "teacher"))
    from eval_auxiliary import LAYOUT_SET_SHA, SPLIT_SHA, protocol

    settings = protocol()
    assert len(settings["layouts"]) == 32
    assert settings["split_sha256"] == SPLIT_SHA
    assert settings["layout_set_sha256"] == LAYOUT_SET_SHA


def test_three_way_intervals_and_paired_wins_on_synthetic_outcomes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "teacher"))
    from eval_auxiliary import aggregate

    # These flags are artificial and no evaluation picture or action is generated.
    rows = [{"original":{"success":False}, "v3":{"success":i==0}, "v4":{"success":i==1}} for i in range(32)]
    totals, paired = aggregate(rows)
    low, high = totals["original"]["binomial_95pct"]
    assert low == 0 and high == pytest.approx(1 - .025**(1/32))
    assert paired["v3_to_v4"] == {"gained":1, "lost":1, "rate_delta":0}


def test_auxiliary_registry_restores_canonical_gate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "teacher"))
    from eval_auxiliary import registered

    previous = dict(LAYOUTS)
    synthetic = {"id": 99999, "split": "unit_test_only"}
    with pytest.raises(RuntimeError):
        with registered([synthetic]) as ids:
            assert ids == [99999] and LAYOUTS[99999] is synthetic
            raise RuntimeError("Interrupted run")
    assert LAYOUTS == previous
    with pytest.raises(ValueError, match="overlap"):
        with registered([previous[0]]):
            pass
