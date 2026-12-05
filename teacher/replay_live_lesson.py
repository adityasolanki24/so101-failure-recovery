"""Re-run the published student failure and both model-authored ASPIRE programs in MuJoCo."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from cap_harness import runtime

from aspire_pick import ASPIRE, TeachingSession, module_hash
from live_candidate import Recovery, execute_program
from so101_recovery.volo.episode_log import read_mcap
from so101_recovery.volo.pick_gate import GATE_SHA, PickScene, PickScore
from so101_recovery.volo.teacher_off_eval import sha

ARCHIVE = ("gs://alloy-hack-so101-data/runs/so101-teach-20261205/calibrated/"
           "live-aspire-v3-layout2/source.zip#1796446932318168")
ARCHIVE_SHA = "088c6ca6a7d86cdf27de83dcbaa720d461d239e39c4faa00da9b38c52dc07001"


def replay(archive, attempt, scratch, progress=None):
    def read(name):
        return archive.read(f"{attempt}/{name}")

    manifest = json.loads(read("manifest.json"))
    if (manifest["framework_revision"] != ASPIRE or manifest["runtime_sha256"] != module_hash(runtime)
            or manifest["gate_sha256"] != GATE_SHA):
        raise ValueError("ASPIRE runtime or pick gate differs from the recording")
    code = json.loads(read("response.json"))["program"]
    events = [json.loads(line) for line in read("codex_events.jsonl").splitlines()]
    messages = [e["item"]["text"] for e in events if e["type"] == "item.completed" and e["item"]["type"] == "agent_message"]
    if len(messages) != 1 or json.loads(messages[0])["program"] != code or events[-1]["type"] != "turn.completed":
        raise ValueError("Program differs from the original model response")
    source = manifest["source"]
    parent = json.loads(read("v3_metadata.json"))
    mcap = scratch / "student.mcap"
    mcap.write_bytes(read("v3_episode.mcap"))
    if source["source_mcap_sha256"] != sha(mcap) or parent["teacher_actions"] != 0:
        raise ValueError("Unexpected source student recording")
    sim = PickScene(2, hz=30, width=640, height=480)
    try:
        z0 = parent["initial_red_xyz_m"][2]
        judge = PickScore(z0)
        for _, _, row in read_mcap(mcap, ["/so101/control"]):
            np.testing.assert_array_equal(sim.step(row["requested_action_rad"], judge), row["physics_samples"])
        state_sha = hashlib.sha256(sim.integration_state().astype("<f8").tobytes()).hexdigest()
        if judge.reason != source["reason"] or state_sha != source["terminal_integration_state_sha256"]:
            raise ValueError("The student controls produced a different takeover state")
        session = TeachingSession(Recovery(sim), scratch)
        if progress:
            progress(attempt, 0, 0., sim.frames())
            record = session.record_step

            def record_and_report(action):
                record(action)
                if session.sim.ticks % 12 == 0 or session.score.reason:
                    progress(attempt, session.sim.ticks, session.score.max_lift_m, sim.frames())

            session.record_step = record_and_report
        session.score = PickScore(z0)
        result = execute_program(session, code)
        session.finish()
        for name in ("transitions.npz", "physics.npy"):
            with archive.open(f"{attempt}/{name}") as original:
                if name.endswith(".npy"):
                    np.testing.assert_array_equal(np.load(original), session.physics)
                else:
                    with np.load(original) as labels:
                        for key, values in session.rows.items():
                            np.testing.assert_array_equal(labels[key], values)
        if json.loads(read("rgb_sha256.json")) != session.frame_hashes:
            raise ValueError("A regenerated training camera frame differs")
        actual = {"success": result.ok and session.score.reason == "lifted_and_held",
                  "reason": session.score.reason or "program_finished_without_hold",
                  "lift_m": session.score.max_lift_m, "hold_s": session.score.longest_hold_s}
        if actual != manifest["verdict"]:
            raise ValueError("The physical verdict changed")
        return {"attempt": attempt, "author": manifest["model"], "student": judge.reason,
                "teacher_commands": session.sim.ticks, "physics_samples": len(session.physics), **actual}
    finally:
        sim.env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use an existing copy of the published source ZIP")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = args.archive
        if path is None:
            path = root / "source.zip"
            executable = shutil.which("gcloud")
            if not executable:
                parser.error("Install and authenticate gcloud or supply the private source ZIP with --archive")
            subprocess.run([executable, "storage", "cp", ARCHIVE, str(path)], check=True)
        if sha(path) != ARCHIVE_SHA:
            raise ValueError("Source ZIP differs from the published generation")
        with ZipFile(path) as archive:
            for attempt in ("attempt-1", "attempt-2"):
                work = root / attempt
                work.mkdir()
                print(json.dumps(replay(archive, attempt, work)), flush=True)


if __name__ == "__main__":
    main()
