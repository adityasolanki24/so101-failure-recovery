"""Continual instruction grounding on the SO-101 using physics-verified teaching episodes."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from aspire_pick import TeachingSession
from aux_collect import initial_hash
from aux_scenes import _sample
from cap_harness import registry, runtime
from eval_auxiliary import registered
from physical_ai.perception import back_project
from visual_imitation import APPROACH_TICKS, CHUNK, VisualPolicy, basis, target_pixel

from so101_recovery.volo.pick_gate import GATE, PickScene, PickScore, digest
from so101_recovery.volo.teacher_off_eval import HEIGHT, HZ, WIDTH, sha, write_json

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "training/grounded_pick_protocol.json").read_bytes())
MOTOR = ROOT / "docs/evidence/visual-imitation-student.npz"
MOTOR_SHA = "8c60cf7fd8ecb158061337ff20581de56eb44031fab3a43726d3315fe818c227"
COLORS = ("red", "green", "blue")
PROGRAM = Path(__file__).with_name("aux_pick.cap.py")
COMMON = {"pick", "up", "the", "block"}


def instruction(color):
    return f"pick up the {color} block"


def channel_view(rgb, channel):
    if channel == 0:
        return rgb
    return rgb[..., [channel, (channel + 1) % 3, (channel + 2) % 3]]


def layout(split, i):
    if not 0 <= i < SPEC["splits"][split]:
        raise ValueError("Unregistered scene")
    domain = f"{SPEC['seed_domain']}/{split}/{i}".encode()
    seed = int.from_bytes(hashlib.sha256(domain).digest()[:4], "big")
    return _sample(i, seed, (80000 if split == "blind" else 79000) + i, split)


def word(prompt):
    words = [token for token in prompt.lower().split() if token not in COMMON]
    if len(words) != 1:
        raise ValueError(f"Expected a single target attribute in {prompt!r}")
    return words[0]


class GroundedPolicy(VisualPolicy):
    def __init__(self, state):
        if sha(MOTOR) != state["motor_sha256"] or state["motor_sha256"] != MOTOR_SHA:
            raise ValueError("Unexpected motor checkpoint")
        super().__init__(MOTOR)
        self.votes = state["votes"]

    def act(self, observation, prompt):
        token = word(prompt)
        counts = self.votes.get(token, self.votes["red"])
        selected = int(np.argmax(counts))
        obs = {
            **observation,
            "observation.images.overhead": channel_view(observation["observation.images.overhead"], selected),
        }
        return super().act(obs, GATE["instruction"])


class ColorScores:
    """Apply the existing gate to each named cube at every physics sample."""

    def __init__(self, sim, target):
        self.sim = sim
        self.target = target
        self.scores = {c: PickScore(float(sim.object_pos(c + "_block")[2])) for c in COLORS}
        model = sim.env.model
        self.by_geom = {model.geom(c + "_block").id: c for c in COLORS}
        self.jaws = {}
        for i in range(model.ngeom):
            name = model.geom(i).name or ""
            if name.startswith(("fixed_jaw_", "moving_jaw_")):
                self.jaws[i] = int(name.startswith("moving_jaw_"))
        self.history = []

    @property
    def reason(self):
        return self.scores[self.target].reason

    def observe(self, t, red_z, red_fixed, red_moving, cmd):
        contacts = {c: [False, False] for c in COLORS}
        data = self.sim.env.data
        for contact in data.contact:
            a, b = map(int, contact.geom)
            if b in self.by_geom:
                a, b = b, a
            if (
                a in self.by_geom
                and b in self.jaws
                and contact.efc_address >= 0
                and data.efc_force[contact.efc_address] > 0
            ):
                contacts[self.by_geom[a]][self.jaws[b]] = True
        if contacts["red"] != [red_fixed, red_moving]:
            raise ValueError("Named-cube contact differs from the original red gate")
        row = [t, cmd]
        for c in COLORS:
            z = float(self.sim.object_pos(c + "_block")[2])
            self.scores[c].observe(t, z, *contacts[c], cmd)
            row.extend((z, *contacts[c]))
        self.history.append(row)

    def result(self):
        score = self.scores[self.target]
        return {
            "success": self.reason == "lifted_and_held",
            "reason": self.reason or "timeout",
            "peak_lift_mm": 1000 * score.max_lift_m,
            "hold_s": score.longest_hold_s,
            "cubes_picked": [c for c in COLORS if self.scores[c].reason == "lifted_and_held"],
        }


def new_sim(row):
    cv2.setNumThreads(1)
    with registered([row]):
        return PickScene(row["id"], hz=HZ, width=WIDTH, height=HEIGHT)


def trial(job, *, get_layout=layout, policy_type=GroundedPolicy):
    state, split, i, target, prompt, folder = job
    folder.mkdir(parents=True, exist_ok=False)
    row = get_layout(split, i)
    sim = new_sim(row)
    try:
        policy = policy_type(state)
        policy.reset()
        scores = ColorScores(sim, target)
        initial = initial_hash(sim)
        commands, applied, camera_hashes, query_q = [], [], [], []
        while sim.ticks < HZ * GATE["horizon_s"] and not scores.reason:
            obs = sim.observation()
            camera_hashes.append(
                [
                    hashlib.sha256(obs["observation.images." + c].tobytes()).hexdigest()
                    for c in ("overhead", "wrist")
                ]
            )
            query_q.append(obs["observation.state"])
            chunk = policy.act(obs, prompt)
            if chunk.shape != (CHUNK, 6) or not np.isfinite(chunk).all():
                raise ValueError("Invalid learned action chunk")
            for action in chunk:
                if sim.ticks >= HZ * GATE["horizon_s"] or scores.reason:
                    break
                commands.append(action)
                sim.step(action, scores)
                applied.append(sim.env.data.ctrl.copy())
        trace = folder / "trace.npz"
        np.savez_compressed(
            trace,
            requested=commands,
            applied=applied,
            query_q=query_q,
            camera_sha256=camera_hashes,
            physics=scores.history,
        )
        result = {
            **scores.result(),
            "scene": row["id"],
            "seed": row["seed"],
            "target": target,
            "instruction": prompt,
            "initial_height_m": {c: s.initial_z for c, s in scores.scores.items()},
            "initial_state_sha256": initial,
            "first_camera_sha256": camera_hashes[0],
            "model_sha256": digest(state),
            "teacher_actions": 0,
            "ticks": sim.ticks,
            "trace_sha256": sha(trace),
        }
        write_json(folder / "result.json", result)
        return result
    finally:
        sim.env.close()


class ColorTeacher(TeachingSession):
    """Teacher uses RGB-D to locate the requested cube. The student sees overhead RGB and joints."""

    def __init__(self, sim, target):
        self.sim = sim
        self.target = target
        self.score = ColorScores(sim, target)
        self.localizations, self.views, self.commands, self.applied = [], [], [], []

    def record_step(self, action):
        self.commands.append(np.array(action))
        self.sim.step(action, self.score)
        self.applied.append(self.sim.env.data.ctrl.copy())

    def localize_object(self, name):
        if name != self.target + " block":
            raise ValueError("Unexpected teaching instruction")
        view = self.sim.env.camera_observation(WIDTH, HEIGHT, camera="overhead")
        rgb = channel_view(view["rgb"], COLORS.index(self.target))
        r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
        mask = ((r > 75) & (r > 1.8 * g) & (r > 1.8 * b)).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n < 2:
            raise ValueError("No visible target")
        v, u = np.nonzero(labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if len(v) < 50:
            raise ValueError("Target is occluded")
        xyz = back_project(
            np.stack([u, v], axis=1), view["depth"][v, u], view["intrinsics"], view["world_from_camera"]
        )
        top = xyz[xyz[:, 2] >= np.quantile(xyz[:, 2], 0.9) - 0.001]
        center, extent = np.median(top, axis=0), np.ptp(top[:, :2], axis=0)
        if min(extent) < 0.012:
            raise ValueError("Target top is occluded")
        self.views.append((self.sim.ticks, view["rgb"].copy()))
        self.localizations.append(self.sim.ticks)
        return {"top_center_m": center.tolist(), "visible_extent_xy_m": extent.tolist(), "pixels": len(v)}


def teach(row, target, miss, folder):
    if miss["success"] or miss["instruction"] != instruction(target) or miss["seed"] != row["seed"]:
        raise ValueError("A matching failed student attempt is required")
    folder.mkdir(parents=True, exist_ok=False)
    sim = new_sim(row)
    try:
        if initial_hash(sim) != miss["initial_state_sha256"]:
            raise ValueError("Teacher started from a different reset")
        t = ColorTeacher(sim, target)
        code = PROGRAM.read_text().replace('"red block"', json.dumps(target + " block"))
        tools = registry.ToolRegistry(public_extension_allowlist=[])
        for fn in (t.localize_object, t.move_to_pose):
            tools.register(fn, layer="embodiment", capability="so101_sim", public=True)
        execution = runtime.ProgramExecutor(tools).execute_program(code)
        result = {
            **t.score.result(),
            "program_ok": execution.ok,
            "seed": row["seed"],
            "scene": row["id"],
            "source_miss_trace": miss["trace_sha256"],
            "program_sha256": hashlib.sha256(code.encode()).hexdigest(),
        }
        if not execution.ok and not t.score.reason:
            result["reason"] = "teacher_program_ended_without_verdict"
        np.savez_compressed(
            folder / "trace.npz", requested=t.commands, applied=t.applied, physics=t.score.history
        )
        result["trace_sha256"] = sha(folder / "trace.npz")
        if result["success"] and execution.ok:
            tick, rgb = t.views[-1]
            end = min(len(t.applied), tick + 120)
            expert = np.asarray(t.applied)[tick + APPROACH_TICKS - 1 : end]
            if len(expert) < 30:
                raise ValueError("Too few aligned expert targets")
            motor = VisualPolicy(MOTOR)
            errors = []
            for c in range(3):
                xy, area = target_pixel(channel_view(rgb, c))
                predicted = (basis((xy - motor.center) / motor.scale) @ motor.coef).reshape(-1, 6)
                errors.append(
                    float(np.mean((expert[:, :5] - predicted[: len(expert), :5]) ** 2)) if area else None
                )
            result.update(
                proposal_action_mse=errors,
                inferred_channel=int(np.argmin([np.inf if e is None else e for e in errors])),
                alignment_tick=tick,
                aligned_actions=len(expert),
            )
            cv2.imwrite(str(folder / "instruction-view.png"), rgb[..., ::-1])
        write_json(folder / "lesson.json", result)
    finally:
        sim.env.close()
    if result["success"] and result["program_ok"]:
        replay = new_sim(row)
        try:
            scorer = ColorScores(replay, target)
            for action in t.commands:
                replay.step(action, scorer)
            np.testing.assert_array_equal(t.score.history, scorer.history)
            if scorer.result() != t.score.result():
                raise ValueError("Teacher replay verdict changed")
        finally:
            replay.env.close()
    return result


def acquire(out):
    if sha(MOTOR) != MOTOR_SHA:
        raise ValueError("Parent weights changed")
    out.mkdir(parents=True, exist_ok=False)
    state = {"motor_sha256": MOTOR_SHA, "votes": {"red": [96, 0, 0]}, "lessons": []}
    write_json(out / "red-parent.json", state)
    for target in ("green", "blue"):
        votes = [0, 0, 0]
        accepted = []
        for i in range(SPEC["splits"]["acquisition"]):
            folder = out / target / str(i)
            miss = trial((state, "acquisition", i, target, instruction(target), folder / "student"))
            if miss["success"]:
                continue
            lesson = teach(layout("acquisition", i), target, miss, folder / "teacher")
            if lesson["success"] and lesson["program_ok"]:
                votes[lesson["inferred_channel"]] += 1
                accepted.append(lesson["trace_sha256"])
            print(target, i, lesson["reason"], votes, flush=True)
        if sum(votes) == 0:
            raise ValueError("No verified instruction lessons")
        state["votes"][target] = votes
        state["lessons"].extend(accepted)
        write_json(out / f"after-{target}.json", state)


def evaluate(out, workers):
    states = {name: json.loads((out / f"{name}.json").read_bytes()) for name in SPEC["model_order"]}
    runs = out / "blind"
    runs.mkdir(exist_ok=False)
    jobs = [
        (state, "blind", i, c, instruction(c), runs / name / str(i) / c)
        for i in range(SPEC["splits"]["blind"])
        for name, state in states.items()
        for c in COLORS
    ]
    for i in range(SPEC["splits"]["blind"]):
        for j, c in enumerate(COLORS):
            jobs.append(
                (
                    states["after-blue"],
                    "blind",
                    i,
                    c,
                    instruction(COLORS[(j + 1) % 3]),
                    runs / "permuted" / str(i) / c,
                )
            )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j, result in enumerate(pool.map(trial, jobs, chunksize=1)):
            if (j + 1) % 36 == 0:
                print(f"{j + 1}/{len(jobs)} blind rollouts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["acquire", "evaluate"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.mode == "acquire":
        acquire(args.output)
    else:
        evaluate(args.output, args.workers)
