"""Fit a state-conditioned recovery prefix and evaluate learned retries from real GR00T misses."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import cv2
import live_teacher_off as live
import numpy as np
from aux_scenes import evaluation_scene
from eval_auxiliary import registered
from visual_imitation import CHUNK, VisualPolicy, target_pixel

from so101_recovery.volo.pick_gate import GATE, GATE_SHA, PickScene, PickScore
from so101_recovery.volo.teacher_off_eval import HEIGHT, HZ, WIDTH, sha, write_json

ROOT = Path(__file__).resolve().parents[1]
MOTOR = ROOT / "docs/evidence/visual-imitation-student.npz"
DATA = json.loads((ROOT / "docs/evidence/groot-v5-onpolicy-dataset.json").read_bytes())
BLIND = json.loads((ROOT / "docs/evidence/groot-blind32-comparison.json").read_bytes())
SOURCES = ROOT / "outputs/v5-onpolicy-teaching/source"


def fit(destination):
    starts, prefixes, pixels, suffixes = [], [], [], []
    for i, ref in enumerate(DATA["sources"], 1):
        p = SOURCES / f"trial-{i}"
        m = json.loads((p / "manifest.json").read_bytes())
        if (
            sha(p / "manifest.json") != ref["source_manifest_sha256"]
            or not m["verdict"]["success"]
            or m["gate_sha256"] != GATE_SHA
        ):
            raise ValueError("Unexpected teaching source")
        for key in ("transitions.npz", "aspire_trace.json", "rgb_sha256.json"):
            if sha(p / key) != m["sha256"][key]:
                raise ValueError(f"Changed source: {p / key}")
        when = json.loads((p / "aspire_trace.json").read_bytes())["localizations"][-1]["time_s"]
        with np.load(p / "transitions.npz") as z:
            (j,) = np.flatnonzero(z["observation_time_s"] == when)
            actions = z["action"]
            starts.append(z["observation.state"][0])
        name = f"overhead/frame_{j:06d}.png"
        rgb = cv2.imread(str(p / name))[..., ::-1]
        if (
            hashlib.sha256(rgb.tobytes()).hexdigest()
            != json.loads((p / "rgb_sha256.json").read_bytes())[j][name]
        ):
            raise ValueError("Training RGB disagrees with the recording")
        xy, area = target_pixel(rgb)
        if area == 0:
            raise ValueError("No visible target at the demonstrated localization")
        prefixes.append(actions[:j])
        suffixes.append(actions[j:])
        pixels.append(xy)
    # Preserve the terminal command when the verified teacher demonstrations have different lengths.
    length = max(map(len, suffixes))
    padded = [np.pad(s, ((0, length - len(s)), (0, 0)), mode="edge") for s in suffixes]
    with destination.open("xb") as f:
        np.savez_compressed(
            f,
            starts=starts,
            prefixes=prefixes,
            pixels=pixels,
            suffixes=padded,
            source_sha256=[r["source_manifest_sha256"] for r in DATA["sources"]],
            motor_sha256=sha(MOTOR),
        )


def weights(distance):
    exact = distance < 1e-6
    if exact.any():
        return exact / exact.sum()
    inv = 1 / np.maximum(distance, 1e-6) ** 2
    return inv / inv.sum()


class RecoveryPolicy(VisualPolicy):
    def __init__(self, model):
        super().__init__(MOTOR)
        with np.load(model) as data:
            if str(data["motor_sha256"]) != sha(MOTOR):
                raise ValueError("Motor checkpoint changed")
            self.starts, self.prefixes, self.pixels, self.suffixes = [
                data[x] for x in ("starts", "prefixes", "pixels", "suffixes")
            ]
        # Median nearest-neighbour distance in the three training views defines local support.
        d = np.linalg.norm(self.pixels[:, None] - self.pixels[None, :], axis=-1)
        np.fill_diagonal(d, np.inf)
        self.radius = float(np.median(d.min(axis=1)))
        self.phase = "retreat"
        self.pending = np.empty((0, 6))
        self.branch = None

    def act(self, obs, prompt):
        if self.phase == "retreat":
            current = obs["observation.state"]
            w = weights(np.linalg.norm(self.starts[:, :5] - current[:5], axis=1))
            trajectory = np.einsum("i,ijk->jk", w, self.prefixes)
            # The teacher opens and withdraws for .65 s, then moves to its common camera-clear pose.
            n = len(trajectory)
            fra = np.clip((np.arange(n) - round(0.65 * HZ)) / (n - 1 - round(0.65 * HZ)), 0, 1)
            taper = 1 - fra**2 * (3 - 2 * fra)
            trajectory[:, :5] += taper[:, None] * (current[:5] - w @ self.starts[:, :5])
            self.pending = trajectory
            self.phase = "localize"
        if len(self.pending):
            chunk, self.pending = self.pending[:CHUNK], self.pending[CHUNK:]
            return chunk
        if self.phase == "localize":
            xy, area = target_pixel(obs["observation.images.overhead"])
            distance = np.linalg.norm(self.pixels - xy, axis=1)
            if area and distance.min() <= self.radius:
                suffix = np.einsum("i,ijk->jk", weights(distance), self.suffixes)
                self.pending = np.concatenate((suffix, np.repeat(suffix[-1:], 250, axis=0)))
                self.phase = self.branch = "local-demonstrations"
                return self.act(obs, prompt)
            self.phase = self.branch = "spatial-motor"
        return super().act(obs, prompt)


@contextmanager
def start(cohort, index):
    if cohort == "transfer":
        row = evaluation_scene(index)
        ref = BLIND["layouts"][index]
        p = ROOT / "outputs/teacher-off/blind32-v3" / f"layout-{row['id']}"
        m = json.loads((p / "metadata.json").read_bytes())
        path = p / "final_state.npz"
        if (
            m["success"]
            or m["teacher_actions"]
            or sha(p / "episode.mcap") != ref["v3"]["mcap_sha256"]
            or m["mcap_sha256"] != ref["v3"]["mcap_sha256"]
            or m["final_state_sha256"] != sha(path)
            or ref["layout_id"] != row["id"]
            or ref["seed"] != row["seed"]
        ):
            raise ValueError("Unexpected V3 failure artifact")
        with registered([row]):
            sim = PickScene(row["id"], hz=HZ, width=WIDTH, height=HEIGHT)
        z0 = m["initial_red_xyz_m"][2]
    else:
        path = live.SNAP if cohort == "earlier" else SOURCES / f"trial-{index + 1}/takeover.npz"
        expected = (
            live.SNAPSHOT
            if cohort == "earlier"
            else json.loads((path.parent / "manifest.json").read_bytes())["sha256"]["takeover.npz"]
        )
        if sha(path) != expected:
            raise ValueError("Changed development snapshot")
        sim = PickScene(2, hz=HZ, width=WIDTH, height=HEIGHT)
        z0 = live.PROTOCOL["original_red_z_m"]
    try:
        sim.restore_state(path)
        if (
            cohort == "fit-check"
            and live.integration_sha(sim) != DATA["sources"][index]["takeover_state_sha256"]
        ):
            raise ValueError("Development state differs from the teaching source")
        yield sim, z0, sha(path)
    finally:
        sim.env.close()


def rollout(job):
    arm, cohort, i, output = job
    policy = VisualPolicy(MOTOR) if arm == "parent" else RecoveryPolicy(output / "adapter.npz")
    policy.reset()
    folder = output / cohort / str(i) / arm
    folder.mkdir(parents=True, exist_ok=False)
    with start(cohort, i) as (sim, z0, source):
        initial = live.integration_sha(sim)
        score = PickScore(z0)
        deadline = float(sim.env.data.time + GATE["horizon_s"])
        query_times, view_hashes, commands, applied, physics = [], [], [], [], []
        before = sim.ticks

        # End on the same absolute physics-time deadline even for a partial takeover tick.
        class Judge:
            @property
            def reason(self):
                return score.reason

            def observe(self, t, *sample):
                score.observe(t, *sample)
                if not score.reason and t >= deadline - 1e-10:
                    score.reason = "timeout"

        judge = Judge()
        while not score.reason:
            obs = sim.observation()
            query_times.append(sim.ticks)
            view_hashes.append(
                [
                    hashlib.sha256(obs["observation.images." + eye].tobytes()).hexdigest()
                    for eye in ("overhead", "wrist")
                ]
            )
            chunk = policy.act(obs, GATE["instruction"])
            if not 1 <= len(chunk) <= CHUNK or not np.isfinite(chunk).all():
                raise ValueError("Invalid recovery commands")
            for action in chunk:
                commands.append(action)
                physics.extend(sim.step(action, judge))
                applied.append(sim.env.data.ctrl.copy())
                if score.reason:
                    break
        np.savez_compressed(
            folder / "trace.npz",
            query_ticks=query_times,
            camera_sha256=view_hashes,
            requested=commands,
            applied=applied,
            physics=physics,
        )
        result = {
            "cohort": cohort,
            "index": i,
            "layout": sim.layout["id"],
            "arm": arm,
            "source_snapshot": source,
            "initial_state_sha256": initial,
            "first_camera_sha256": view_hashes[0],
            "original_z": z0,
            "success": score.reason == "lifted_and_held",
            "reason": score.reason,
            "peak_lift_mm": 1000 * score.max_lift_m,
            "hold_s": score.longest_hold_s,
            "recovery_ticks": sim.ticks - before,
            "teacher_actions": 0,
            "decoder": getattr(policy, "branch", None),
            "trace_sha256": sha(folder / "trace.npz"),
        }
        write_json(folder / "result.json", result)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    fit(args.output / "adapter.npz")
    jobs = [
        (arm, cohort, i, args.output)
        for cohort, n in [("fit-check", 3), ("earlier", 1), ("transfer", 32)]
        for i in range(n)
        for arm in ("parent", "taught")
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for j, r in enumerate(pool.map(rollout, jobs)):
            if (j + 1) % 12 == 0:
                print(f"{j + 1}/{len(jobs)} recovery trials", flush=True)
