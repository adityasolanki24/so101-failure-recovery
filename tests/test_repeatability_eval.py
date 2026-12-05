import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "teacher"))
import eval_repeatability as repeat
from so101_recovery.volo.learned_client import SEMANTICS, SERVER_CAMERAS, unit_profile_metadata


def test_twelve_unique_postselected_slots_and_original_requires_v3_first(tmp_path):
    p = repeat.verified()
    assert p["layout_order_per_arm"] == [0, 1, 1, 0, 0, 1]
    assert len({repeat.slot_dir(tmp_path, a, i) for a in p["arm_order"] for i in range(6)}) == 12
    with pytest.raises(FileNotFoundError):
        repeat.evaluate(tmp_path, p, "original")


def test_prior_winning_recording_cannot_count_again(tmp_path, monkeypatch):
    p = repeat.verified()
    d = repeat.slot_dir(tmp_path, "v3", 0)
    d.mkdir(parents=True)
    policy = {"artifact_identity": p["artifacts"]["v3"], "action_hz": 30, "horizon": 40,
              "semantics": SEMANTICS, "model_cameras": list(SERVER_CAMERAS), **unit_profile_metadata()}
    (d / "run.json").write_text(json.dumps(repeat.slot_settings(p, "v3", 0, policy)))
    origin = p["layout_origins"]["0"]
    monkeypatch.setattr(repeat, "read_result", lambda *_: {
        "initial_state_sha256": origin["initial_state_sha256"], "mcap_sha256": origin["v3_mcap_sha256"]})
    with pytest.raises(ValueError, match="new recording"):
        repeat.read_slot(tmp_path, p, "v3", 0)
