import json
import pytest
from harness.library import promote, retrieve
from harness.runner import validate_task


def test_no_failed_or_manual_skill_promotion(tmp_path):
    with pytest.raises(ValueError):
        promote(
            tmp_path,
            "observe()",
            {"provenance": "llm_generated", "physical_result": {"success": False}},
            "failed",
        )
    with pytest.raises(ValueError):
        promote(
            tmp_path,
            "observe()",
            {"provenance": "manual", "physical_result": {"success": True}},
            "manual",
        )
    with pytest.raises(ValueError, match="re-localize"):
        promote(
            tmp_path,
            "move_to_pose([.2,.1,.08])",
            {"provenance": "llm_generated", "physical_result": {"success": True}},
            "fixed",
        )
    assert list(tmp_path.iterdir()) == []


def test_retrieval_ignores_unverified_entries(tmp_path):
    d = tmp_path / "bad"
    d.mkdir()
    (d / "skill.md").write_text("red cube missed grasp")
    (d / "validation.json").write_text(
        json.dumps({"physical_result": {"success": False}})
    )
    assert retrieve(tmp_path, "red cube", "missed grasp") == []


def test_other_tasks_rejected():
    validate_task("Put the red cube in the box.")
    with pytest.raises(ValueError):
        validate_task("Put the blue cube in the box")


def test_localization_must_actually_ground_motion(tmp_path):
    from harness.library import grounded_motion_sources
    from pathlib import Path

    code = Path("examples/manual_recovery.py").read_text()
    assert grounded_motion_sources(code) == {"red_cube", "box"}
    fake = 'a=localize_object("red cube")\nb=localize_object("green box")\nmove_to_pose([.2,.1,.08])'
    with pytest.raises(ValueError, match="re-localize"):
        promote(
            tmp_path,
            fake,
            {"provenance": "llm_generated", "physical_result": {"success": True}},
            "fixture",
        )
