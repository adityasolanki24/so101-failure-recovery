"""Exercise fresh processes: same-process tests can mask GL import-order bugs."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "imports",
    ["import demo; import harness.runner", "import harness.runner", "import tools"],
)
def test_entry_points_select_egl_before_importing_mujoco(imports):
    environment = dict(os.environ)
    environment.pop("MUJOCO_GL", None)
    environment.pop("PYOPENGL_PLATFORM", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            imports
            + "; from mujoco import gl_context; print(gl_context.GLContext.__module__)",
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "mujoco.egl"


def test_explicit_backend_is_preserved():
    environment = dict(os.environ, MUJOCO_GL="glfw")
    environment.pop("PYOPENGL_PLATFORM", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import demo; import harness.runner; from mujoco import gl_context; print(gl_context.GLContext.__module__)",
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "mujoco.glfw"


def test_ctrl_c_during_startup_records_interruption(monkeypatch, tmp_path):
    from harness import runner

    def interrupted_world(**kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "World", interrupted_world)
    args = SimpleNamespace(
        task=runner.DEFAULT_TASK, failure="missed", manual=True, output=tmp_path
    )
    summary, code = runner.run(args)
    assert code == 130
    assert summary["status"] == "interrupted"
    recorded = json.loads((Path(summary["run_dir"]) / "summary.json").read_text())
    assert recorded["status"] == "interrupted"
    assert recorded["aspire_success"] is False


def test_partial_renderer_cleanup_after_ctrl_c(monkeypatch):
    import mujoco
    from env.world import _SafeRenderer

    def interrupted_init(self, *args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(mujoco.Renderer, "__init__", interrupted_init)
    # The inherited destructor must also work on this partially built object.
    with pytest.raises(KeyboardInterrupt):
        _SafeRenderer(None)
