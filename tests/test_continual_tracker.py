import json
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError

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


@pytest.mark.parametrize("prefix", ["", "frames/"])
def test_mirror_follows_teaching_images_in_both_worker_layouts(tmp_path, monkeypatch, prefix):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "training"))
    import mirror_tracker
    from run_tracker import events, publish

    worker, local = tmp_path / "worker", tmp_path / "local"
    publish(worker, "teacher", "running", "Captured grasp", overhead="front.jpg", wrist="wrist.jpg")
    publish(worker, "decision", "complete", "Finished", run_finished=True)
    # Distinct events may share a timestamp on a coarser system clock.
    records = events(worker)
    records[1]["time"] = records[0]["time"]
    (worker / "events.jsonl").write_bytes(b"".join((json.dumps(e) + "\n").encode() for e in records))
    files = {
        "events.jsonl": (worker / "events.jsonl").read_bytes(),
        prefix + "front.jpg": b"front",
        prefix + "wrist.jpg": b"wrist",
    }
    origin = "http://127.0.0.1:19052/"

    def open_worker(url, timeout):
        path = url.removeprefix(origin)
        if path not in files:
            raise HTTPError(url, 404, "Missing", {}, None)
        return BytesIO(files[path])

    monkeypatch.setattr(mirror_tracker, "urlopen", open_worker)
    monkeypatch.setattr(mirror_tracker.time, "sleep", lambda _: pytest.fail("Incomplete mirror"))
    mirror_tracker.mirror(origin, local)
    assert (local / "frames" / "front.jpg").read_bytes() == b"front"
    assert (local / "frames" / "wrist.jpg").read_bytes() == b"wrist"
    assert events(local) == events(worker)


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


def test_placement_judge_scores_the_configured_bowl(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "teacher"))
    from continual_tasks import TaskScore, geometry, new_scene

    from so101_recovery.volo.pick_gate import LAYOUTS

    row = geometry("variable-bowl", 0)
    row["bowl_xy"] = [0.27, -0.10]
    monkeypatch.setitem(LAYOUTS, row["id"], row)
    sim = new_scene(row)
    try:
        actual = TaskScore(sim, "place", "red", bowl_xy=row["bowl_xy"])
        fixed = TaskScore(sim, "place", "red")
        block = sim.env.data.body("red_block").xpos
        block[2] += 0.05
        for score in (actual, fixed):
            score.observe(0.1, block[2], True, True, 0.0)
        block[:] = [*row["bowl_xy"], 0.01]
        for time in (0.2, 0.6):
            for score in (actual, fixed):
                score.observe(time, block[2], False, False, 1.0)
        assert actual.metrics()["success"]
        assert not fixed.metrics()["success"]
    finally:
        sim.env.close()
