"""Live display and streaming fixtures; no API calls and no desktop required."""

from contextlib import nullcontext
import io
import json

import pytest

from demo.live import LiveSession, partial_json_field
from harness.llm import LLM


@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"diagnosis":"initial","code":"move_to_', "move_to_"),
        ('{"code":"observe()\\nset_gripper(1.0)', "observe()\nset_gripper(1.0)"),
        ('{"code":"x = \\"', 'x = "'),
        ('{"diagnosis":"hello"}', ""),
        ('{"code":"\\u00e9', "é"),
        ('{"code":"a\\u00', "a"),
    ],
)
def test_partial_code_is_decoded_from_actual_stream(text, expected):
    assert partial_json_field(text, "code") == expected


def sse(chunks, done=True):
    lines = ["data: " + json.dumps(chunk) + "\n\n" for chunk in chunks]
    if done:
        lines.append("data: [DONE]\n\n")
    return io.BytesIO("".join(lines).encode())


def test_streamed_tokens_and_usage_are_preserved(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-only")
    client = LLM("fixture", "https://example.invalid/v1")
    texts = ['{"diagnosis":"fixture",', '"code":"observe()"}']
    chunks = [
        {
            "id": "fixture-id",
            "choices": [{"delta": {"content": t}, "finish_reason": None}],
        }
        for t in texts
    ]
    chunks += [
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"total_tokens": 12}},
    ]
    observed = []
    result = client._read_stream(sse(chunks), observed.append, tmp_path)
    assert observed == [texts[0], "".join(texts)]
    assert json.loads(result["choices"][0]["message"]["content"])["code"] == "observe()"
    assert result["usage"] == {"total_tokens": 12}
    assert (tmp_path / "llm_stream_partial.json.txt").read_text() == "".join(texts)


def test_truncated_stream_cannot_execute_partial_code(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-only")
    client = LLM("fixture", "https://example.invalid/v1")
    response = sse(
        [
            {
                "choices": [
                    {"delta": {"content": '{"code":"observe()'}, "finish_reason": None}
                ]
            }
        ],
        done=False,
    )
    with pytest.raises(RuntimeError, match="incomplete"):
        client._read_stream(response, lambda text: None, tmp_path)
    assert (
        tmp_path / "llm_stream_partial.json.txt"
    ).read_text() == '{"code":"observe()'


def test_viewer_uses_an_independent_state(monkeypatch):
    from env import World
    import mujoco as mj
    import mujoco.viewer

    class FakeViewer:
        def __init__(self, model, data):
            self.data = data
            self.cam = mj.MjvCamera()
            self.opt = mj.MjvOption()

        def lock(self):
            return nullcontext()

        def sync(self):
            self.data.qpos[0] += 1  # emulate a user editing the viewer copy

        def is_running(self):
            return True

        def close(self):
            pass

    monkeypatch.setattr(
        mj.viewer, "launch_passive", lambda model, data, **kw: FakeViewer(model, data)
    )
    world = World()
    session = LiveSession()
    try:
        world.reset(7)
        before = world.integration_state().copy()
        fingerprint = world.fingerprint()
        session.bind(world)
        import numpy as np

        np.testing.assert_array_equal(before, world.integration_state())
        assert world.fingerprint() == fingerprint
        assert session.view_model is not world.model
        assert session.view_data is not world.data
        assert session.frames is not None
        session.stop.set()
        with pytest.raises(KeyboardInterrupt):
            session.tick(world)
    finally:
        session.close()
        world.close()
