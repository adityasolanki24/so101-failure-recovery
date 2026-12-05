"""Test the recovery-only clock and carried grasp state without a learned service."""
from copy import deepcopy

import numpy as np
import pytest

from so101_recovery.volo.episode_log import read_mcap
from so101_recovery.volo.teacher_off_eval import PickTrial, audit_recording


class _TestBranch(PickTrial):
    def prepare(self, sim, score):
        action = sim.env.data.ctrl.copy()
        action[-1] = -.13
        for _ in range(3):
            sim.step(action, score)
        assert score.closed and not score.reason
        self.prefix_score = deepcopy(score)
        return {"recovery_snapshot": {"case": "test-only", "offset_tick": sim.ticks, "offset_s": sim.env.data.time}}


class _OpenJawProbe:
    def reset(self, seed):
        self.seed = seed

    def act(self, obs, instruction):
        assert self.seed == 4100
        self.observed = obs["observation.state"].copy()
        actions = np.tile(self.observed, (40, 1))
        actions[:, -1] = .75
        return actions


def test_snapshot_reobserves_and_carries_original_clock_and_closure(tmp_path):
    branch = _TestBranch(0, tmp_path)
    probe = _OpenJawProbe()
    report = branch.execute(probe)
    assert report["control_ticks"] == report["model_queries"] == 1
    assert report["reason"] == "reopened_before_hold"
    assert report["duration_s"] == pytest.approx(.105)
    path = tmp_path / "episode.mcap"
    _, _, chunk = next(read_mcap(path, ["/so101/learned_chunk"]))
    assert chunk["tick"] == 3
    np.testing.assert_array_equal(probe.observed, chunk["state_rad"])
    audit_recording(path, report, prefix_score=deepcopy(branch.prefix_score))
    with pytest.raises(ValueError, match="original verified prefix"):
        audit_recording(path, report)
