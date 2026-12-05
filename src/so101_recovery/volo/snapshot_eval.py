"""Secondary learned-only recovery evaluation from four frozen GR00T v1 intervention snapshots."""
import argparse
import base64
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from .episode_log import read_mcap
from .learned_client import LearnedPolicyClient
from .pick_gate import GATE, GATE_SHA, PickScene, PickScore, digest
from .teacher_off_eval import HEIGHT, HZ, WIDTH, PickTrial, audit_recording, contract, read_result, sha, validate_admission, write_json

V1 = "sha256:10b979a199c2304ea68567c5f558e2ace0da8aa3dc2acc0c2648cbf3fb35d65c"
# layout, exact number of original actions, and SHA-256 of the archived MuJoCo state file
CASES = {
    "pregrasp-0": (0, 90, "7e3619750ec90c0b144da5cab8171f6be9d51b23c24edb6e446e075704fc1407"),
    "pregrasp-1": (1, 49, "87b096235a1f2fa6b1ea388bb6bb7899bd094a0f9fdf2c64a956adb83c803387"),
    "pregrasp-2": (2, 100, "957b7a52fac5c326bda10aea6f5ecb8568a9f745ae613f65df9c1fb9b33e49fa"),
    "lift-1": (1, 96, "84b8a186eb560f9551471e27675093d4cf4e4810da56adbaccd3cc4575edd433"),
}


class SnapshotTrial(PickTrial):
    def __init__(self, case, source, snapshots, directory):
        layout, self.offset, self.snapshot_sha = CASES[case]
        super().__init__(layout, directory)
        self.case = case
        self.folder = snapshots / case
        self.snapshot = self.folder / "candidate_state.npz"
        self.manifest = json.loads((self.folder / "manifest.json").read_text())
        source_run = json.loads((source / "run.json").read_text())
        if source_run["policy"]["artifact_identity"] != V1 or source_run["contract"] != contract():
            raise ValueError("Snapshot evaluation must branch from the original calibrated full-chunk v1 miss")
        self.source_row = read_result(source, layout, digest(source_run))
        self.recording = source / f"layout-{layout}" / "episode.mcap"
        m = self.manifest
        if (m["source_snapshot_sha256"] != self.snapshot_sha or sha(self.snapshot) != self.snapshot_sha
                or m["case"] != case or m["approved"] is not True or m["gate_sha256"] != GATE_SHA
                or m["source_tick_offset"] != self.offset or m["layout_id"] != layout
                or self.source_row["success"] or self.source_row["split"] != "development"
                or m["parent"] != {"policy": source_run["policy"], **self.source_row}):
            raise ValueError("Snapshot or parent evidence failed provenance verification")

    def prepare(self, sim, score):
        # The prefix establishes the original gate state, including the close event on lift-1.
        # Discard its remaining policy chunk. The first new query sees the restored RGB and joints.
        home_sha = hashlib.sha256(sim.integration_state().astype("<f8").tobytes()).hexdigest()
        if home_sha != self.source_row["initial_state_sha256"] or home_sha != self.manifest["initial_state_sha256"]:
            raise ValueError("Original home state differs from both source records")
        for _, _, row in read_mcap(self.recording, ["/so101/control"]):
            if row["tick"] != sim.ticks:
                raise ValueError("Invalid control index in the candidate prefix")
            samples = sim.step(row["applied_action_rad"], score)
            np.testing.assert_array_equal(samples, row["physics_samples"])
            np.testing.assert_array_equal(sim.env.data.qpos[:6], row["state_after_rad"])
            if sim.ticks == self.offset:
                break
        state = sim.integration_state()
        with np.load(self.snapshot, allow_pickle=False) as saved:
            np.testing.assert_array_equal(state, saved["state"])
        sim.restore_state(self.snapshot)
        np.testing.assert_array_equal(sim.integration_state(), state)
        state_sha = hashlib.sha256(state.astype("<f8").tobytes()).hexdigest()
        if (sim.ticks != self.offset or score.reason or sim.env.data.time != self.manifest["observation_start_s"]
                or state_sha != self.manifest["offset_integration_state_sha256"]):
            raise ValueError("Restored checkpoint and prefix scorer differ from their verified original")
        provenance = {"recovery_snapshot": {"case": self.case, "offset_tick": sim.ticks, "offset_s": float(sim.env.data.time),
                 "snapshot_sha256": self.snapshot_sha, "state_sha256": state_sha, "parent_artifact": V1,
                 "parent_mcap_sha256": self.source_row["mcap_sha256"], "parent_run_sha256": self.source_row["run_sha256"],
                 "correction_manifest_sha256": sha(self.folder / "manifest.json"),
                 "original_red_center_z_m": score.initial_z, "already_closed": bool(score.closed),
                 "prefix_max_lift_m": score.max_lift_m, "prefix_longest_hold_s": score.longest_hold_s}}
        # Only post-reset samples contribute to the recovery lift/hold metrics.
        # Preserve initial table height and whether the first grasp already closed.
        score.max_lift_m = score.longest_hold_s = 0.0
        score.contact_since = None
        return provenance

    def audit(self, directory, settings):
        m = json.loads((directory / "metadata.json").read_text())
        if (m["run_sha256"] != digest(settings) or m["mcap_sha256"] != sha(directory / "episode.mcap")
                or m["teacher_actions"] != 0 or m["final_state_sha256"] != sha(directory / "final_state.npz")):
            raise ValueError("Recovery episode integrity mismatch")
        sim = PickScene(self.layout["id"], hz=HZ, width=WIDTH, height=HEIGHT)
        try:
            score = PickScore(float(sim.object_pos(GATE["target"])[2]))
            provenance = self.prepare(sim, score)
            if m["recovery_snapshot"] != provenance["recovery_snapshot"]:
                raise ValueError("Recovery episode provenance differs from the source prefix")
            path = directory / "episode.mcap"
            audit_recording(path, m, prefix_score=deepcopy(score))
            _, stamp, chunk = next(read_mcap(path, ["/so101/learned_chunk"]))
            if chunk["tick"] != self.offset:
                raise ValueError("First recovery query did not occur at the snapshot boundary")
            np.testing.assert_array_equal(sim.observation(images=False)["observation.state"], chunk["state_rad"])
            image_hashes = self.folder / "rgb_sha256.json"
            if sha(image_hashes) != self.manifest["sha256"]["rgb_sha256.json"]:
                raise ValueError("Archived camera reference differs from intervention manifest")
            first_images = json.loads(image_hashes.read_text())[0]
            for eye in ("overhead", "wrist"):
                _, image_stamp, payload = next(read_mcap(path, [f"/camera/{eye}"]))
                if image_stamp != stamp:
                    raise ValueError("Recovery camera is not synchronized with the first policy query")
                encoded = np.frombuffer(base64.b64decode(payload["data"]), np.uint8)
                actual = cv2.imdecode(encoded, cv2.IMREAD_COLOR)[..., ::-1]
                key = f"{eye}/frame_{self.offset:06d}.png"
                if hashlib.sha256(actual.tobytes()).hexdigest() != first_images[key]:
                    raise ValueError("First recovery image differs from the archived RGB at the exact same snapshot")
            for _, _, row in read_mcap(path, ["/so101/control"]):
                samples = sim.step(row["requested_action_rad"], score)
                np.testing.assert_array_equal(samples, row["physics_samples"])
                np.testing.assert_array_equal(sim.env.data.ctrl, row["applied_action_rad"])
                np.testing.assert_array_equal(sim.env.data.qpos[:6], row["state_after_rad"])
            with np.load(directory / "final_state.npz", allow_pickle=False) as saved:
                np.testing.assert_array_equal(sim.integration_state(), saved["state"])
        finally:
            sim.env.close()
        return m


def run(source, snapshots, output, cases, policy):
    meta = policy.metadata
    validate_admission(meta)
    settings = {"schema": "so101.recovery_only_eval.v1", "contract": contract(), "gate": GATE,
                "cases": {k: list(v) for k, v in CASES.items()}, "policy": meta,
                "start": "reset the policy, discard queued actions and observe the exact v1 snapshot",
                "clock": "original 8-second episode horizon and initial red center height"}
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "run.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError("Cannot mix recovery protocols or checkpoint identities")
    write_json(manifest, settings)
    for case in cases:
        target = output / case
        with tempfile.TemporaryDirectory(dir=output) as temp:
            trial = SnapshotTrial(case, source, snapshots, Path(temp) / case)
            if not target.exists():
                trial.directory.mkdir()
                row = trial.execute(policy)
                row.update(run_sha256=digest(settings), mcap_sha256=sha(trial.directory / "episode.mcap"),
                           final_state_sha256=sha(trial.directory / "final_state.npz"))
                write_json(trial.directory / "metadata.json", row)
                trial.audit(trial.directory, settings)
                trial.directory.rename(target)
        result = trial.audit(target, settings)
        print(f"{case}: {result['reason']}, total clock {result['duration_s']:.3f}s, peak rise "
              f"{result['max_lift_m']*1000:.1f} mm", flush=True)


def compare(before, after, source, snapshots, cases):
    runs = [json.loads((p / "run.json").read_text()) for p in (before, after)]
    if (any(r["schema"] != "so101.recovery_only_eval.v1" for r in runs)
            or {k:v for k,v in runs[0].items() if k != "policy"} != {k:v for k,v in runs[1].items() if k != "policy"}
            or runs[0]["policy"]["artifact_identity"] != V1 or runs[0]["policy"]["artifact_identity"] == runs[1]["policy"]["artifact_identity"]):
        raise ValueError("Use matched recovery-only protocols, with v1 as the original checkpoint")
    matched = []
    for case in cases:
        trial = SnapshotTrial(case, source, snapshots, None)
        rows = [trial.audit(p / case, r) for p, r in zip((before, after), runs, strict=True)]
        if rows[0]["recovery_snapshot"] != rows[1]["recovery_snapshot"]:
            raise ValueError("Recovery starts differ")
        matched.append({"case": case, "original": rows[0], "candidate": rows[1]})
    return {"schema":"so101.recovery_only_comparison.v1", "cases": matched,
            "policies":[r["policy"] for r in runs]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Original full-chunk v1 development run")
    parser.add_argument("--snapshots", required=True, type=Path, help="Directory of the four accepted interventions")
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("run").add_argument("--out", required=True, type=Path)
    paired = sub.add_parser("compare")
    for name in ("before","after"):
        paired.add_argument(name, type=Path)
    paired.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "compare":
        write_json(args.out, compare(args.before, args.after, args.source, args.snapshots, args.cases))
    else:
        policy = LearnedPolicyClient()
        try:
            run(args.source, args.snapshots, args.out, args.cases, policy)
        finally:
            policy.close()


if __name__ == "__main__":
    main()
