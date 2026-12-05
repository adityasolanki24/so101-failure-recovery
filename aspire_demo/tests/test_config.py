"""Local .env loading uses fixture keys and never makes API calls."""

import os
import sys

import pytest

from demo.config import load_local_env


@pytest.fixture(autouse=True)
def clean_config(monkeypatch):
    for name in ["OPENAI_API_KEY", "LLM_API_KEY", "LLM_MODEL", "OPENAI_BASE_URL"]:
        monkeypatch.delenv(name, raising=False)


def test_loads_local_key_model_and_endpoint(tmp_path):
    file = tmp_path / ".env"
    file.write_text(
        'OPENAI_API_KEY="fixture-only-key"\nLLM_MODEL=fixture-model\nOPENAI_BASE_URL=https://example.invalid/v1\n'
    )
    assert load_local_env(file)
    assert os.environ["OPENAI_API_KEY"] == "fixture-only-key"
    assert os.environ["LLM_MODEL"] == "fixture-model"
    assert os.environ["OPENAI_BASE_URL"] == "https://example.invalid/v1"


def test_exported_environment_has_precedence(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "exported-fixture-key")
    file = tmp_path / ".env"
    file.write_text("OPENAI_API_KEY=file-fixture-key\n")
    load_local_env(file)
    assert os.environ["OPENAI_API_KEY"] == "exported-fixture-key"


def test_path_is_project_relative_not_working_directory(monkeypatch, tmp_path):
    file = tmp_path / "project.env"
    file.write_text("LLM_MODEL=fixture-model\n")
    monkeypatch.setattr("demo.config.PROJECT_ENV", file)
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    load_local_env()
    assert os.environ["LLM_MODEL"] == "fixture-model"


def test_file_is_data_without_interpolation_or_shell_execution(tmp_path):
    marker = tmp_path / "should-not-exist"
    value = "${UNDEFINED_FIXTURE_VAR}-$(touch " + marker.as_posix() + ")"
    file = tmp_path / ".env"
    file.write_text('OPENAI_API_KEY="' + value + '"\n')
    load_local_env(file)
    assert os.environ["OPENAI_API_KEY"] == value
    assert not marker.exists()


def test_cli_loads_config_before_running_without_printing_key(
    monkeypatch, tmp_path, capsys
):
    from demo import __main__ as cli

    file = tmp_path / ".env"
    file.write_text("OPENAI_API_KEY=fixture-do-not-print\nLLM_MODEL=fixture-model\n")
    monkeypatch.setattr("demo.config.PROJECT_ENV", file)
    monkeypatch.setattr(sys, "argv", ["demo", "--manual"])

    def fake_run(args):
        assert os.environ["OPENAI_API_KEY"] == "fixture-do-not-print"
        assert os.environ["LLM_MODEL"] == "fixture-model"
        return {
            "status": "fixture",
            "aspire_success": False,
            "run_dir": str(tmp_path),
        }, 0

    monkeypatch.setattr(cli, "run", fake_run)
    with pytest.raises(SystemExit) as exited:
        cli.main()
    assert exited.value.code == 0
    assert "fixture-do-not-print" not in capsys.readouterr().out
