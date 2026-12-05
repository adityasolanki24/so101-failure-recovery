"""Compare three fresh GR00T recovery rollouts per checkpoint on one saved development failure."""
import argparse
import base64
import hashlib
import json
import re
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from so101_recovery.volo.episode_log import read_mcap
from so101_recovery.volo.learned_client import LearnedPolicyClient
from so101_recovery.volo.pick_gate import GATE, GATE_SHA, PickScene, PickScore, digest
from so101_recovery.volo.teacher_off_eval import Evidence, read_result, sha, validate_admission, write_json

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = ROOT / "outputs/teacher-off/groot-native-v3"
LESSON = ROOT / "outputs/live-aspire-v3/attempt-2"
OUTPUT = ROOT / "outputs/live-teacher-off-layout2"
V3 = "sha256:539008dd5a7d2a9fe2a2277c62557e58d3288af1aaa6847b789777213b6fb2b2"
RUN = "e02504fe84b26e1ee6a78b428ca6bb2e852770a14da968165b7de79a32014cbd"
MCAP = "fab0d4986b2d3b9848e52b6298156f6af3b79709ed9c57caf5e9102803c64f51"
SNAPSHOT = "a0c5b374ae7233eb1bab4fca0fed9f2933c0b6c82beca938f50993b77ae7aa8f"
INTEGRATION = "beb48adaa16c05304b8a8405f4370f1cb586bc6318fdce7792258c77683c2d8d"
IMAGES = {"overhead": "1422e8b51f85db2ddb6f0bd510983ce09898dbf7e9a9058af353f11af2f89335",
          "wrist": "77f28097db593bcb2acc87ba9bfc20344fc45b8d3da00c20e35019cc3ed40b24"}
SNAP = ORIGIN / "layout-2/final_state.npz"
PROTOCOL = {"schema": "so101.live_lesson_teacher_off.v1", "arms": ["v3", "v5"], "slots": [1, 2, 3],
    "parent_policy": V3, "v3_run_sha256": RUN, "v3_episode_mcap_sha256": MCAP, "v3_snapshot_sha256": SNAPSHOT,
    "initial_integration_sha256": INTEGRATION, "initial_png_sha256": IMAGES, "layout_id": 2, "split": "development",
    "source_absolute_s": 3.570, "source_control_tick": 108, "source_physics_tick": 714, "original_red_z_m": .0101,
    "recovery_horizon_s": 8., "absolute_deadline_s": 11.570, "nominal_first_control_s": .065, "control_hz": 30,
    "physics_dt_s": .005, "model_chunk_size": 40, "gate_sha256": GATE_SHA, "instruction": GATE["instruction"],
    "action_source": "authenticated live LearnedPolicyClient only", "teacher_actions": 0,
    "policy_reset": "acknowledged reset before every trial; remote sampling RNG is not seedable",
    "terminal_condition": "fresh closure and hold history; stop at first gate event or absolute deadline",
    "scoring_unit": "three stochastic recovery trials at one identical snapshot per checkpoint"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integration_sha(sim):
    return hashlib.sha256(sim.integration_state().astype("<f8").tobytes()).hexdigest()


@contextmanager
def scene(*, restore=True):
    sim = PickScene(2, hz=30, width=640, height=480)
    try:
        if restore:
            sim.restore_state(SNAP)
            require(integration_sha(sim) == INTEGRATION and sim.ticks == 108 and abs(sim.env.data.time - 3.57) < 1e-10,
                    "Unexpected recovery starting state")
        yield sim
    finally:
        sim.env.close()


class DeadlineScore(PickScore):
    def __init__(self):
        super().__init__(PROTOCOL["original_red_z_m"])

    def observe(self, t, z, fixed, moving, aperture):
        super().observe(t, z, fixed, moving, aperture)
        if self.reason is None and t >= PROTOCOL["absolute_deadline_s"] - 1e-10:
            self.reason = "timeout"


def verify_source():
    run = json.loads((ORIGIN / "run.json").read_bytes())
    require(digest(run) == RUN and run["policy"]["artifact_identity"] == V3 and run["gate"] == GATE, "Wrong source run")
    parent = read_result(ORIGIN, 2, RUN)
    require(parent["mcap_sha256"] == MCAP and parent["final_state_sha256"] == SNAPSHOT and not parent["success"]
            and parent["reason"] == "reopened_before_hold" and parent["initial_red_xyz_m"][2] == .0101, "Wrong source miss")
    with scene(restore=False) as sim:
        scorer = PickScore(parent["initial_red_xyz_m"][2])
        for _, _, row in read_mcap(ORIGIN / "layout-2/episode.mcap", ["/so101/control"]):
            np.testing.assert_array_equal(sim.env.data.qpos[:6], row["state_before_rad"])
            np.testing.assert_array_equal(sim.step(row["requested_action_rad"], scorer), row["physics_samples"])
            np.testing.assert_array_equal(sim.env.data.ctrl, row["applied_action_rad"])
            np.testing.assert_array_equal(sim.env.data.qpos[:6], row["state_after_rad"])
        require(scorer.reason == parent["reason"] and integration_sha(sim) == INTEGRATION, "Parent prefix replay differs")
    with scene() as sim:
        for eye, rgb in sim.frames().items():
            png = LESSON / f"failure_{eye}.png"
            require(sha(png) == IMAGES[eye], "Changed original authoring image")
            np.testing.assert_array_equal(cv2.imread(str(png))[:, :, ::-1], rgb)
        # Exercise the entire branch clock without a policy query or a scored trial.
        scorer = DeadlineScore()
        target = sim.env.data.ctrl.copy()
        target[-1] = sim.env.action_space.high[-1]
        durations = []
        while not scorer.reason:
            start = sim.env.data.time
            sim.step(target, scorer)
            durations.append(round((sim.env.data.time - start) * 1000))
        require(scorer.reason == "timeout" and sum(durations) == 8000 and durations[0] == 65
                and set(durations[1:-1]) == {30, 35} and durations[-1] == 5, "Unexpected simulator takeover cadence")
    return {"parent_controls": parent["control_ticks"], "parent_queries": parent["model_queries"],
            "parent_reason": parent["reason"], "matched_initial_views": sorted(IMAGES),
            "clock_probe_ms": {"first": durations[0], "middle": sorted(set(durations[1:-1])), "last": durations[-1],
                               "total": sum(durations)}, "protocol_sha256": digest(PROTOCOL)}


def transition(sim, scorer, action, query_tick, index):
    start = float(sim.env.data.time)
    tick = sim.ticks
    before = sim.env.data.qpos[:6].tolist()
    samples = sim.step(action, scorer)
    return {"tick": tick, "observation_tick": query_tick, "chunk_index": index, "start_s": start,
            "end_s": float(sim.env.data.time), "state_before_rad": before, "requested_action_rad": list(map(float, action)),
            "applied_action_rad": sim.env.data.ctrl.tolist(), "state_after_rad": sim.env.data.qpos[:6].tolist(),
            "red_xyz_m": sim.object_pos(GATE["target"]).tolist(), "physics_samples": samples}


def outcome(sim, scorer, chunks, samples, first_end, bilateral):
    return {"teacher_actions": 0, "layout_id": 2, "split": "development", "initial_state_sha256": INTEGRATION,
            "gate_sha256": GATE_SHA, "control_ticks": sim.ticks - 108, "model_queries": chunks, "physics_samples": samples,
            "first_command_duration_s": round(first_end - 3.57, 9), "elapsed_recovery_s": round(sim.env.data.time - 3.57, 9),
            "end_absolute_s": float(sim.env.data.time), "bilateral_contact_samples": bilateral,
            "max_lift_m": scorer.max_lift_m, "longest_hold_s": scorer.longest_hold_s,
            "reason": scorer.reason, "success": scorer.reason == "lifted_and_held", "final_integration_sha256": integration_sha(sim)}


def rollout(client, folder):
    with scene() as sim, (folder / "episode.mcap").open("xb") as stream:
        score = DeadlineScore()
        log = Evidence(stream)
        queries = samples = bilateral = 0
        first_end = None
        while not score.reason:
            obs = sim.observation()
            tick = sim.ticks
            t = float(sim.env.data.time)
            log.images(t, tick, obs)
            actions = np.asarray(client.act(obs, GATE["instruction"]))
            require(actions.shape == (40, 6) and np.isfinite(actions).all(), "Invalid full 40-action learned response")
            log.message("/so101/learned_chunk", t, tick, {"tick": tick, "state_rad": obs["observation.state"].tolist(),
                        "instruction": GATE["instruction"], "actions_rad": actions.tolist()})
            queries += 1
            for i, action in enumerate(actions[:PROTOCOL.get("execute_steps", 40)]):
                row = transition(sim, score, action, tick, i)
                log.message("/so101/control", row["end_s"], row["tick"], row)
                samples += len(row["physics_samples"])
                bilateral += sum(s[2] and s[3] for s in row["physics_samples"])
                if first_end is None:
                    first_end = row["end_s"]
                if score.reason:
                    break
        report = outcome(sim, score, queries, samples, first_end, bilateral)
        log.message("/so101/pick_outcome", sim.env.data.time, sim.ticks, report)
        log.writer.finish()
        sim.save_state(folder / "final_state.npz")
    return report


def audit(folder):
    """Replay saved learned chunks, both policy inputs and every 5 ms physics sample in a fresh scene."""
    path = folder / "episode.mcap"
    def topics(name):
        return [(t, row) for _, t, row in read_mcap(path, [name])]

    chunks = topics("/so101/learned_chunk")
    controls = topics("/so101/control")
    views = {eye: topics("/camera/" + eye) for eye in IMAGES}
    require(chunks and controls and all(len(v) == len(chunks) for v in views.values()), "Missing evidence")
    origin_ns = chunks[0][0] - round(3.57e9)
    used = samples = bilateral = 0
    with scene() as sim:
        score = DeadlineScore()
        for query, (stamp, chunk) in enumerate(chunks):
            t = float(sim.env.data.time)
            tick = sim.ticks
            require(not score.reason and chunk["tick"] == tick and stamp == origin_ns + round(t * 1e9)
                    and chunk["instruction"] == GATE["instruction"], "Unmatched query time, tick or prompt")
            obs = sim.observation()
            np.testing.assert_array_equal(obs["observation.state"], chunk["state_rad"])
            for eye, rows in views.items():
                image_stamp, img = rows[query]
                require(image_stamp == stamp and img["frame_id"] == eye and img["format"] == "png"
                        and img["timestamp"]["sec"] * 10**9 + img["timestamp"]["nsec"] == stamp, "Camera synchronization differs")
                data = np.frombuffer(base64.b64decode(img["data"], validate=True), dtype="u1")
                np.testing.assert_array_equal(cv2.imdecode(data, cv2.IMREAD_COLOR)[:, :, ::-1], obs["observation.images." + eye])
            actions = np.asarray(chunk["actions_rad"])
            require(actions.shape == (40, 6) and np.isfinite(actions).all(), "Malformed policy chunk")
            for i, target in enumerate(actions[:PROTOCOL.get("execute_steps", 40)]):
                stamp, row = controls[used]
                reproduced = transition(sim, score, target, tick, i)
                require(row == reproduced and stamp == origin_ns + round(sim.env.data.time * 1e9), "Control or physics differs")
                elapsed = np.diff([row["start_s"]] + [s[0] for s in row["physics_samples"]])
                np.testing.assert_allclose(elapsed, .005, rtol=0., atol=1e-12)
                used += 1
                samples += len(elapsed)
                bilateral += sum(s[2] and s[3] for s in row["physics_samples"])
                if score.reason:
                    break
        require(used == len(controls) and score.reason, "Unexpected controls or unterminated trial")
        report = outcome(sim, score, len(chunks), samples, controls[0][1]["end_s"], bilateral)
        require(topics("/so101/pick_outcome") == [(origin_ns + round(sim.env.data.time * 1e9), report)], "Outcome mismatch")
        before_restore = sim.integration_state().copy()
        sim.restore_state(folder / "final_state.npz")
        np.testing.assert_array_equal(sim.integration_state(), before_restore)
    return report


def check_pin(arm, pin):
    require(re.fullmatch(r"sha256:[0-9a-f]{64}", pin) and ((arm == "v3") == (pin == V3)), "Wrong arm/checkpoint pin")
    if "checkpoint_pins" in PROTOCOL:
        require(pin == PROTOCOL["checkpoint_pins"][arm], "Wrong frozen checkpoint for the prefix comparison")


def run(arm, pin):
    check_pin(arm, pin)
    preflight = verify_source()
    root = OUTPUT / arm
    root.mkdir(parents=True, exist_ok=True)
    trial_contract = {"protocol": PROTOCOL, "preflight": preflight, "arm": arm, "artifact_identity": pin}
    manifest = root / "run.json"
    if manifest.exists():
        require(json.loads(manifest.read_bytes()) == trial_contract, "Existing arm contract changed")
    else:
        write_json(manifest, trial_contract)
    client = LearnedPolicyClient(expected_artifact=pin)
    try:
        validate_admission(client.metadata)
        require(client.metadata["artifact_identity"] == pin, "Admitted checkpoint differs")
        for slot in PROTOCOL["slots"]:
            folder = root / f"trial-{slot}"
            if folder.exists():
                validate_trial(folder, arm, pin, slot)
                continue
            folder.mkdir()
            write_json(folder / "started.json", {"slot": slot, "arm": arm, "protocol_sha256": digest(PROTOCOL),
                                                "policy": client.metadata})
            client.reset()
            write_json(folder / "reset.json", {"slot": slot, "acknowledged": True, "instance": client.metadata["instance"]})
            result = rollout(client, folder)
            require(audit(folder) == result, "Independent physical replay differs")
            write_json(folder / "metadata.json", {"result": result, "sha256": {
                name: sha(folder / name) for name in ("episode.mcap", "final_state.npz", "started.json", "reset.json")}})
            print(f"{arm} {slot}/3 {result['reason']}, {result['max_lift_m'] * 1000:.2f} mm", flush=True)
    finally:
        client.close()
    return summarize(arm)


def validate_trial(folder, arm, pin, slot):
    metadata = json.loads((folder / "metadata.json").read_bytes())
    for name in ("episode.mcap", "final_state.npz", "started.json", "reset.json"):
        require(metadata["sha256"].get(name) == sha(folder / name), f"Changed trial evidence {name}")
    start = json.loads((folder / "started.json").read_bytes())
    reset = json.loads((folder / "reset.json").read_bytes())
    validate_admission(start["policy"])
    require(start["slot"] == slot and start["arm"] == arm and start["protocol_sha256"] == digest(PROTOCOL)
            and start["policy"]["artifact_identity"] == pin and reset == {"slot": slot, "acknowledged": True,
            "instance": start["policy"]["instance"]}, "Unmatched trial admission, slot or reset")
    require(audit(folder) == metadata["result"], "Changed trial outcome")
    return metadata["result"]


def summarize(arm):
    root = OUTPUT / arm
    manifest = json.loads((root / "run.json").read_bytes())
    pin = manifest["artifact_identity"]
    check_pin(arm, pin)
    require(manifest["protocol"] == PROTOCOL and manifest["arm"] == arm, "Unmatched protocol")
    results = [validate_trial(root / f"trial-{slot}", arm, pin, slot) for slot in PROTOCOL["slots"]]
    summary = {"arm": arm, "artifact_identity": pin, "protocol_sha256": digest(PROTOCOL),
               "successes": sum(r["success"] for r in results), "trials": results}
    write_json(root / "summary.json", summary)
    return summary


def compare():
    source = verify_source()
    arms = {arm: summarize(arm) for arm in PROTOCOL["arms"]}
    require(all(len(a["trials"]) == 3 and a["protocol_sha256"] == source["protocol_sha256"] for a in arms.values()),
            "A paired comparison needs every registered trial")
    result = {"schema": "so101.live_lesson_matched_recovery_comparison.v1", "protocol": PROTOCOL, "source_audit": source,
              "arms": arms, "success_count_difference_v5_minus_v3": arms["v5"]["successes"] - arms["v3"]["successes"],
              "checkpoint_summaries_sha256": {arm: sha(OUTPUT / arm / "summary.json") for arm in arms},
              "scope": "Three remote sampling draws per checkpoint at one development takeover state"}
    write_json(OUTPUT / "comparison.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-steps", type=int, default=40, choices=(8, 40),
                        help="Reobserve after this many learned targets. Prefix-8 uses its own prespecified output.")
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("preflight")
    commands.add_parser("compare")
    run_parser = commands.add_parser("run")
    run_parser.add_argument("arm", choices=("v3", "v5"))
    run_parser.add_argument("--artifact", required=True)
    report_parser = commands.add_parser("summarize")
    report_parser.add_argument("arm", choices=("v3", "v5"))
    args = parser.parse_args()
    if args.execute_steps == 8:
        PROTOCOL = dict(PROTOCOL, schema="so101.live_lesson_teacher_off_prefix8.v1", execute_steps=8,
                        discarded_per_complete_query=32, comparison="V3 and V5, same checkpoint pair, reobserve every eight commands",
                        checkpoint_pins={"v3": V3, "v5": "sha256:b9e3285787df2da04e976b7b5d59b1f205f647ce6725e47dc8875592f7c1970f"})
        OUTPUT = ROOT / "outputs/live-teacher-off-layout2-prefix8"
    if args.mode == "preflight":
        print(json.dumps(verify_source(), indent=2))
    elif args.mode == "compare":
        print(json.dumps(compare(), indent=2))
    elif args.mode == "summarize":
        print(json.dumps(summarize(args.arm), indent=2))
    else:
        print(json.dumps(run(args.arm, args.artifact), indent=2))
