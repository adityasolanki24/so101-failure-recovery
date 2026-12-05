"""VoLo SO-101 unit tests: planner, monitor rules on synthetic telemetry, records, Alloy layout. No MuJoCo needed."""
import json

import numpy as np
import pytest

from so101_recovery.volo.alloy import compare_rows, latest_decisions
from so101_recovery.volo.failures import FailureClass as F, Step
from so101_recovery.volo.monitor import MonitorConfig, StepWatch, classify
from so101_recovery.volo.planner import rule_plan

OBJECTS = ["red_block", "blue_block", "green_block"]


def test_rule_plan_named_colours():
    steps = rule_plan("put the red block and the blue block in the bowl", OBJECTS)
    assert [(s.skill, s.object) for s in steps] == [("pick", "red_block"), ("place", "red_block"),
                                                    ("pick", "blue_block"), ("place", "blue_block")]
    assert steps[1].target == "bowl" and steps[3].instruction == "place the blue block in the bowl"


def test_rule_plan_both_is_ambiguous_with_three_blocks():
    with pytest.raises(ValueError):
        rule_plan("put both blocks in the bowl", OBJECTS)
    assert len(rule_plan("put both blocks in the bowl", OBJECTS[:2])) == 4


def test_rule_plan_needs_a_target():
    with pytest.raises(ValueError):
        rule_plan("pick up the red block", OBJECTS)


def sample(t, *, q=None, cmd=None, qd=None, load=None, aperture=.7, cmd_aperture=.7):
    q = np.zeros(6) if q is None else np.asarray(q, float)
    return {"t": t, "q": q, "cmd": q if cmd is None else np.asarray(cmd, float),
            "qd": np.zeros(6) if qd is None else np.asarray(qd, float),
            "load": np.zeros(6) if load is None else np.asarray(load, float),
            "aperture": aperture, "cmd_aperture": cmd_aperture}


def moving(t):
    """A joint sweep so the stuck rule stays quiet."""
    return np.array([.3 * np.sin(t), .2 * t, 0, 0, 0, 0])


def run(watch, samples):
    for s in samples:
        if watch.update(s):
            break
    return watch


def test_missed_grasp_when_gripper_closes_on_nothing():
    cfg = MonitorConfig()
    ss = [sample(i / 25, q=moving(i / 25)) for i in range(20)]
    ss += [sample((20 + i) / 25, q=moving((20 + i) / 25), aperture=max(0., .7 - .1 * i), cmd_aperture=0.)
           for i in range(20)]
    w = run(StepWatch("pick", cfg), ss)
    assert w.done and F.MISSED_GRASP in w.flags


def test_good_grasp_then_drop_mid_carry():
    cfg = MonitorConfig()
    ss = [sample(i / 25, q=moving(i / 25), aperture=.14, cmd_aperture=0.) for i in range(15)]   # holding a block
    ss += [sample((15 + i) / 25, q=moving((15 + i) / 25), aperture=0., cmd_aperture=0.) for i in range(5)]
    w = run(StepWatch("pick", cfg), ss)
    assert F.DROPPED in w.flags and F.MISSED_GRASP not in w.flags


def test_good_grasp_finishes_cleanly():
    cfg = MonitorConfig()
    ss = [sample(i / 25, q=moving(i / 25), aperture=.14, cmd_aperture=0.) for i in range(60)]
    w = run(StepWatch("pick", cfg), ss)
    assert w.done and not w.flags and w.end_reason == "grasped and lifted"


def test_collision_needs_sustained_strain_not_just_load():
    cfg = MonitorConfig()
    # saturated load while moving normally: not a collision
    busy = [sample(i / 25, q=moving(i / 25), qd=[1, 1, 0, 0, 0, 0], load=[1, 1, 0, 0, 0, 0]) for i in range(30)]
    assert F.COLLISION not in run(StepWatch("pick", cfg), busy).flags
    # pinned against the table: high load, far from target, not moving
    q = np.zeros(6)
    pinned = [sample(i / 25, q=q, cmd=q + [0, .06, 0, 0, 0, 0], load=[0, 1, 0, 0, 0, 0]) for i in range(12)]
    w = run(StepWatch("pick", cfg), pinned)
    assert F.COLLISION in w.flags and w.flags[F.COLLISION][2]["joint"] == 1


def test_stuck_when_nothing_moves_for_the_window():
    cfg = MonitorConfig(stuck_window_s=2.0)
    w = run(StepWatch("place", cfg), [sample(i / 25, aperture=.14, cmd_aperture=0.) for i in range(60)])
    assert F.STUCK in w.flags


def test_stuck_when_oscillating_in_place():
    cfg = MonitorConfig(stuck_window_s=2.0)
    ss = [sample(i / 25, q=[.12 * (-1) ** (i // 3), 0, 0, 0, 0, 0], aperture=.14, cmd_aperture=0.) for i in range(60)]
    w = run(StepWatch("place", cfg), ss)
    assert F.STUCK in w.flags and "oscillating" in w.flags[F.STUCK][1]


def finished_place():
    cfg = MonitorConfig()
    ss = [sample(i / 25, q=moving(i / 25), aperture=.14, cmd_aperture=0.) for i in range(10)]
    ss += [sample((10 + i) / 25, q=moving((10 + i) / 25), aperture=.6, cmd_aperture=.7) for i in range(30)]
    return run(StepWatch("place", cfg), ss)


def test_classify_camera_classes_and_precedence():
    pick = Step(0, "pick", "red_block")
    place = Step(1, "place", "red_block", "bowl")
    w = run(StepWatch("pick"), [sample(i / 25, q=moving(i / 25), aperture=.14, cmd_aperture=0.) for i in range(60)])
    assert classify(pick, w, {"holding": "red_block", "moved": []}, 2.).ok
    v = classify(pick, w, {"holding": "green_block", "moved": []}, 2.)
    assert v.failure == F.WRONG_OBJECT
    v = classify(pick, w, {"holding": "red_block", "moved": ["green_block"]}, 2.)
    assert v.failure == F.KNOCKED
    wp = finished_place()
    v = classify(place, wp, {"in_target": False, "moved": ["green_block"]}, 3.)
    assert v.failure == F.MISSED_TARGET and v.fired == ["missed_target", "knocked"]


def test_routes():
    assert F.WRONG_PLAN.route == F.PERCEPTION.route == "code_fix"
    assert F.DROPPED.route == "retrain"


def test_latest_decision_wins():
    recs = [{"episode_id": "e1", "decision": "approved", "decided_at": "20261205T010000Z"},
            {"episode_id": "e1", "decision": "rejected", "decided_at": "20261205T020000Z"},
            {"episode_id": "e2", "decision": "approved", "decided_at": "20261205T010000Z"}]
    d = latest_decisions(recs)
    assert d["e1"]["decision"] == "rejected" and d["e2"]["decision"] == "approved"


def test_compare_rows_per_policy():
    rows = [{"policy": "vla", "ok": True, "duration_s": 2., "path_rad": 1., "max_load": 1., "mean_abs_load": .2,
             "jerk": 10.}, {"policy": "vla", "ok": False, "duration_s": 4., "path_rad": 3., "max_load": 1.,
                            "mean_abs_load": .4, "jerk": 30.},
            {"policy": "agent", "ok": True, "duration_s": 3., "path_rad": 2., "max_load": .5, "mean_abs_load": .1,
             "jerk": 5.}]
    c = compare_rows(rows)
    assert c["vla"]["n"] == 2 and c["vla"]["ok_rate"] == .5 and c["vla"]["duration_s"] == 3.
    assert c["agent"]["ok_rate"] == 1.


def test_local_store_push_approve_roundtrip(tmp_path):
    pytest.importorskip("mcap")
    from so101_recovery.volo.alloy import LocalAlloyStore
    from so101_recovery.volo.episode_log import EpisodeLog

    log = EpisodeLog(tmp_path / "ep" / "run1" / "e1", "e1")
    log.telemetry(sample(0.), "vla", 0)
    log.event("/volo/step_summary", .1, {"policy": "vla", "step": 0, "ok": False, "duration_s": 1.,
                                         "path_rad": 1., "max_load": 1., "mean_abs_load": .3, "jerk": 9.})
    rec = {"episode_ref": "so101/episodes/run1/e1", "failure_class": "dropped", "step": {"index": 0}}
    log.event("/volo/failure", .2, rec)
    log.close({"run_id": "run1", "failures": [rec], "outcome": "failure"})

    store = LocalAlloyStore(tmp_path / "alloy")
    ref = store.push_episode(tmp_path / "ep" / "run1" / "e1")
    assert ref == "so101/episodes/run1/e1"
    assert store.find_episode("e1") == ref
    assert store.failures(failure_class="dropped")[0]["episode_ref"] == ref
    assert store.query("SELECT value FROM alloy.mesh.file_meta WHERE key = 'outcome'")[0]["value"] == "failure"
    msgs = store.query("SELECT data FROM messages WHERE topic = '/volo/failure'")
    assert json.loads(msgs[0]["data"])["failure_class"] == "dropped"
    assert store.compare()["vla"]["n"] == 1
    assert store.approved_episodes() == []
    store.approve("e1", reviewer="test", reason="clean")
    assert store.approved_episodes() == [ref]
    store.reject("e1", reviewer="test", reason="changed my mind")
    assert store.approved_episodes() == []
    with pytest.raises(FileExistsError):
        store.push_episode(tmp_path / "ep" / "run1" / "e1")
