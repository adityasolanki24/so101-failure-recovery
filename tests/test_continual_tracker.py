import json
from pathlib import Path

import pytest


def test_tracker_waits_for_complete_events_and_deduplicates_frames(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "training"))
    from archive_run_tracker import archive
    from run_tracker import events, publish

    source = tmp_path / "study"
    camera = source / "frames"
    camera.mkdir(parents=True)
    for filename in ("a.jpg", "b.jpg"):
        (camera / filename).write_bytes(b"same exposure")
        publish(source, "rollout", "running", "Measured view", round_id=1, camera="frames/" + filename)
    with pytest.raises(ValueError, match="terminal"):
        archive(source, tmp_path / "recording")
    publish(source, "decision", "complete", "Retained checkpoint", round_id=1, run_finished=True)
    with (source / "events.jsonl").open("ab") as dst:
        dst.write(b'{"unflushed":')
    result = archive(source, tmp_path / "recording")
    assert len(events(source)) == 3
    assert result == {"events": 3, "camera_references": 2, "distinct_images": 1}
    pictures = json.loads((tmp_path / "recording" / "frames.json").read_bytes())
    assert pictures["names"]["frames/a.jpg"] == pictures["names"]["frames/b.jpg"]


def test_wrong_object_fails_the_named_block_task(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "teacher"))
    from continual_tasks import TaskScore, geometry, new_scene

    from so101_recovery.volo.pick_gate import LAYOUTS

    row = geometry("test", 2)
    monkeypatch.setitem(LAYOUTS, row["id"], row)
    sim = new_scene(row)
    try:
        score = TaskScore(sim, "pick", "blue")
        # Move a distractor far enough that an apparent lift of the requested block cannot pass.
        sim.env.data.body("red_block").xpos[0] += 0.04
        score.observe(0.5, 0.08, True, True, 0.0)
        assert score.reason == "moved another block"
        assert not score.metrics()["success"]
    finally:
        sim.env.close()
