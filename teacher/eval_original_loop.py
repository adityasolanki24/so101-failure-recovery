"""Score the original teacher loop on matched home starts and its actual teaching state."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
from aux_scenes import _sample

from so101_recovery.volo.episode_log import read_mcap
from so101_recovery.volo.learned_client import CAMERAS, LearnedPolicyClient
from so101_recovery.volo.pick_gate import GATE, LAYOUTS, PickScene, PickScore
from so101_recovery.volo.teacher_off_eval import (
    run,
    sha,
    validate_admission,
    write_json,
)


def homes():
    rows = []
    for i in range(32):
        for attempt in range(100):
            domain = f"live-original-20261206/heldout/{i}/{attempt}"
            seed = int.from_bytes(hashlib.sha256(domain.encode()).digest()[:4], "big")
            try:
                rows.append(_sample(i, seed, 110000 + i, "live_original_heldout"))
                break
            except RuntimeError as error:
                if str(error) != "Could not place the object with frozen clearance":
                    raise
        else:
            raise RuntimeError(f"No admissible geometry for grid cell {i}")
    return rows


def first_cameras(recording):
    images = {}
    for topic, _, message in read_mcap(recording, ["/camera/overhead", "/camera/wrist"]):
        images.setdefault(topic, hashlib.sha256(base64.b64decode(message["data"])).hexdigest())
        if len(images) == 2:
            return images
    raise ValueError("Missing initial camera pair")


def score_homes(out, client):
    layouts = homes()
    LAYOUTS.update({row["id"]: row for row in layouts})
    results = run(out, [row["id"] for row in layouts], client)
    scores = []
    for row in results:
        recording = out / f"layout-{row['layout_id']}" / "episode.mcap"
        scores.append({**row, "initial_camera_sha256": first_cameras(recording)})
    write_json(out / "scores.json", {"checkpoint": client.metadata["artifact_identity"], "trials": scores})


def array_hash(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


class RecoveryScore(PickScore):
    def __init__(self, initial_z, deadline):
        super().__init__(initial_z)
        self.deadline = deadline

    def observe(self, t, *sample):
        super().observe(t, *sample)
        if self.reason is None and t >= self.deadline - 1e-10:
            self.reason = "timeout"


def restore(source):
    manifest = json.loads((source / "manifest.json").read_bytes())
    original = json.loads((source / "v3_metadata.json").read_bytes())
    sim = PickScene(original["layout_id"], hz=30, width=640, height=480)
    sim.restore_state(source / "v3_final_state.npz")
    identity = array_hash(sim.integration_state().astype("<f8"))
    if identity != manifest["source"]["terminal_integration_state_sha256"] or original["success"]:
        sim.env.close()
        raise ValueError("Recovery start differs from the observed miss")
    return sim, RecoveryScore(original["initial_red_xyz_m"][2], float(sim.env.data.time) + 8)


def recover(source, client, record=None):
    sim, score = restore(source)
    try:
        start = float(sim.env.data.time)
        chunks, queries, applied = [], [], []
        while not score.reason:
            obs = sim.observation()
            queries.append(
                {
                    "tick": sim.ticks,
                    "state": array_hash(sim.integration_state().astype("<f8")),
                    "images": [array_hash(obs[key]) for key in CAMERAS],
                }
            )
            chunk = client.act(obs, GATE["instruction"]) if record is None else record[len(chunks)]
            chunk = np.asarray(chunk, dtype=np.float64)
            if chunk.shape != (40, 6) or not np.isfinite(chunk).all():
                raise ValueError("Invalid native action chunk")
            chunks.append(chunk)
            for command in chunk:
                sim.step(command, score)
                applied.append(sim.env.data.ctrl.copy())
                if score.reason:
                    break
        result = {
            "queries": queries,
            "time_s": float(sim.env.data.time) - start,
            "reason": score.reason,
            "success": score.reason == "lifted_and_held",
            "lift_m": score.max_lift_m,
            "hold_s": score.longest_hold_s,
            "applied_sha256": array_hash(applied),
            "final_state_sha256": array_hash(sim.integration_state().astype("<f8")),
        }
        return result, np.stack(chunks), np.stack(applied)
    finally:
        sim.env.close()


def score_recovery(out, client, source):
    out.mkdir(parents=True, exist_ok=True)
    fingerprint = sha(source / "manifest.json")
    rows = []
    for repeat in range(3):
        raw = out / f"draw-{repeat}.npz"
        receipt = out / f"draw-{repeat}.json"
        if receipt.exists():
            row = json.loads(receipt.read_bytes())
            if (
                row["checkpoint"] != client.metadata["artifact_identity"]
                or row["source"] != fingerprint
                or row["raw_sha256"] != sha(raw)
            ):
                raise ValueError("Changed recovery trial")
        else:
            client.reset()
            result, chunks, applied = recover(source, client)
            np.savez_compressed(raw, chunks=chunks, applied=applied)
            row = dict(
                result,
                raw_sha256=sha(raw),
                source=fingerprint,
                checkpoint=client.metadata["artifact_identity"],
            )
        with np.load(raw) as trace:
            reproduced, _, controls = recover(source, None, trace["chunks"])
            if any(row[k] != v for k, v in reproduced.items()):
                raise ValueError("Independent recovery replay differs")
            np.testing.assert_array_equal(controls, trace["applied"])
        write_json(receipt, row)
        rows.append(row)
        print("Saved-state recovery", repeat + 1, row["reason"], round(row["lift_m"] * 1000, 1), flush=True)
    write_json(out / "scores.json", {"checkpoint": client.metadata["artifact_identity"], "trials": rows})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("home", "recovery"))
    p.add_argument("out", type=Path)
    p.add_argument("--artifact", required=True)
    p.add_argument("--lesson", type=Path)
    args = p.parse_args()
    if args.mode == "recovery" and not args.lesson:
        p.error("The saved-state test requires the source lesson")
    policy = LearnedPolicyClient(expected_artifact=args.artifact)
    try:
        validate_admission(policy.metadata)
        if args.mode == "home":
            score_homes(args.out, policy)
        else:
            score_recovery(args.out, policy, args.lesson)
    finally:
        policy.close()
