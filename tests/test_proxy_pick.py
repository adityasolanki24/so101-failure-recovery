from types import SimpleNamespace

import pytest
from vlm_orchestrator.strategies.base import SessionState, StrategyContext

from so101_recovery.volo.proxy_pick import PickSupervisor


@pytest.mark.parametrize(("failure", "held", "route"), [
    ("missed_grasp", None, "teacher"),
    ("missed_grasp", "blue_block", "abort"),
    ("collision", None, "abort"),
])
def test_proxy_routes_only_supported_recovery(failure, held, route):
    backend = SimpleNamespace(policy=SimpleNamespace(sim=None))
    strategy = PickSupervisor(StrategyContext(vlm=None), backend)
    state = SessionState()
    evidence = {"class": failure, "skill": "pick", "object": "red_block", "holding": held}
    request, state = strategy.process({"rescue_request": evidence}, state)
    assert state.grasp_tool_active
    reply = state.grasp_tool_executor.step(request, state)
    assert reply["route"] == route
    assert reply["actions"].shape == (0, 6)
    if route == "abort":
        with pytest.raises(ValueError):
            state.grasp_tool_executor.step({"teacher_skill": "pick"}, state)
    _, state = strategy.process({"step_instruction": "place the red block in the bowl"}, state)
    assert not state.grasp_tool_active
    assert state.grasp_tool_executor is None
