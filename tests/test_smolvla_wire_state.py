"""Check the optional spatial trace through the stdio request/reply boundary."""
import numpy as np
import pytest

from so101_recovery.volo.learned_client import CAMERAS, STATE
from so101_recovery.volo.smolvla_client import SmolVLAPolicyClient
from so101_recovery.volo.spatial_observation import spatial_state


@pytest.mark.parametrize("change_echo", [False, True])
def test_spatial_trace_uses_returned_worker_state(change_echo):
    source = SmolVLAPolicyClient.__new__(SmolVLAPolicyClient)
    source.spatial = True
    source._policy = None
    overhead = np.zeros((480, 640, 3), np.uint8)
    overhead[210:225, 320:335, 0] = 200
    obs = {STATE: np.zeros(6, np.float32), CAMERAS[0]: overhead, CAMERAS[1]: np.zeros_like(overhead)}
    actual = spatial_state(obs[STATE], overhead)

    def reply(request):
        np.testing.assert_array_equal(request["model_state"], actual)
        echoed = actual.copy()
        if change_echo:
            echoed[-1] = 0
        return {"actions": np.zeros((50, 6), np.float32).tolist(), "model_state": echoed.tolist()}

    source._exchange = reply
    if change_echo:
        with pytest.raises(RuntimeError, match="trace differs"):
            source.act(obs, "pick")
        assert source.last_model_state is None
    else:
        assert source.act(obs, "pick").shape == (50, 6)
        np.testing.assert_array_equal(source.last_model_state, actual)
