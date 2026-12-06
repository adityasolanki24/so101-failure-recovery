"""Teacher-free single and two-instruction SO-101 trials, with unchanged public policies and native updates."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from continual_tasks import (
    BOWL,
    COLORS,
    TASKS,
    TaskScore,
    geometry,
    instruction,
    new_scene,
)
from landmark_policy import execute
from native_decoder_fit import apply, fixed_noise
from native_pair_data import window
from native_pair_model import PARENT_SHA, load_verified
from run_tracker import publish
from torch.utils.data import default_collate

from so101_recovery.volo.learned_client import CAMERAS, to_model_units, to_sim_units

PUBLIC_SHA = "9ef04e1949fa2a2283a10d1dfaf2981c6c981bb634ccc96f61bdbfa7b446c3b4"


class Monitor:
    def __init__(self, judge, allow_stop):
        self.judge = judge
        self.allow_stop = allow_stop

    @property
    def reason(self):
        return self.judge.reason if self.allow_stop else None

    def observe(self, *args):
        if self.judge.reason is None:
            self.judge.observe(*args)


class Native:
    def __init__(self, checkpoint, identity):
        self.model, self.pre, self.post = load_verified(checkpoint, identity)
        self.head = self.model._groot_model.action_head
        self.steps = self.head.num_inference_timesteps

    @torch.inference_mode()
    def act(self, obs, prompt):
        inputs = window(
            to_model_units(obs["observation.state"]), [obs[k] for k in CAMERAS], prompt
        )
        batch = self.pre(default_collate([inputs]))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model.predict_action_chunk(batch, noise=fixed_noise(1))
        actions = to_sim_units(self.post(out.float()).cpu().numpy()[0])
        if actions.shape != (40, 6) or not np.isfinite(actions).all():
            raise ValueError("Bad native actions")
        return actions


def retained(sim, task, color, origins):
    name = color + "_block"
    pos = sim.object_pos(name)
    delta = pos - origins[name]
    if task == "pick":
        sim._red = sim.env.model.geom(name).id
        fixed, moving = sim.red_jaw_contacts()
        return bool(fixed and moving and delta[2] >= 0.03)
    if task == "push":
        return bool(
            -delta[1] >= 0.03 and abs(delta[0]) < 0.022 and abs(delta[2]) < 0.012
        )
    if task == "place":
        sim._red = sim.env.model.geom(name).id
        fixed, moving = sim.red_jaw_contacts()
        return bool(
            np.linalg.norm(pos[:2] - BOWL) <= 0.032
            and pos[2] < 0.018
            and not fixed
            and not moving
        )
    raise ValueError(task)


def cases(i):
    first, second = COLORS if i % 2 == 0 else COLORS[::-1]
    return [[(t, c)] for t in TASKS for c in COLORS] + [
        [("push", first), ("place", second)],
        [("place", first), ("push", second)],
    ]


def final_goals(sim, stages, origins):
    # A later instruction about an object supersedes its previous terminal pose.
    latest = {color: (t, o) for (t, color), o in zip(stages, origins, strict=True)}
    return [retained(sim, t, color, o) for color, (t, o) in latest.items()]


def trial(
    native, models, layout, stages, arm, folder, key, phase_ticks, shared_start=False
):
    sim = new_scene(layout)
    actions = []
    splits = []
    origins = []
    results = []
    queries = 0
    try:
        initial = hashlib.sha256(sim.integration_state().tobytes()).hexdigest()
        cameras = sim.frames()
        if shared_start:
            first = folder / f"first-{layout['id']}.npz"
            if not first.exists():
                np.savez_compressed(first, initial=initial, **cameras)
            with np.load(first) as saved:
                if str(saved["initial"]) != initial:
                    raise ValueError(
                        "Initial physics state differs from the shared camera record"
                    )
                cameras = {k: saved[k] for k in cameras}
        frames = {
            k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in cameras.items()
        }
        native.model.reset()
        for i, (task, color) in enumerate(stages):
            origins.append({n: sim.object_pos(n).copy() for n in sim.objects})
            judge = TaskScore(sim, task, color)
            observer = Monitor(judge, len(stages) == 1)
            prompt = instruction(task, color)
            end = (i + 1) * phase_ticks
            started = sim.ticks
            while sim.ticks < end and not observer.reason:
                if arm == "hybrid" and sim.ticks > started:
                    execute(models[task], prompt, sim, observer, end, actions)
                    break
                obs = sim.observation()
                if shared_start and sim.ticks == 0:
                    obs.update(
                        zip(
                            CAMERAS,
                            [cameras["overhead"], cameras["wrist"]],
                            strict=True,
                        )
                    )
                for a in native.act(obs, prompt):
                    sim.step(a, observer)
                    actions.append(sim.env.data.ctrl.copy())
                    if sim.ticks >= end or observer.reason:
                        break
                queries += 1
            splits.append(len(actions))
            results.append(judge.metrics())
        keep = final_goals(sim, stages, origins) if len(stages) > 1 else []
        success = all(r["success"] for r in results) and all(keep)
    finally:
        sim.env.close()
    # Audit the actual six-joint commands from an independent reset, including the unchanged stage clock.
    sim = new_scene(layout)
    try:
        last = 0
        for (t, c), end, answer in zip(stages, splits, results, strict=True):
            judge = TaskScore(sim, t, c)
            observer = Monitor(judge, False)
            for a in actions[last:end]:
                sim.step(a, observer)
            if judge.metrics() != answer:
                raise ValueError("Stage replay differs")
            last = end
        if keep and keep != final_goals(sim, stages, origins):
            raise ValueError("Final goal replay differs")
    finally:
        sim.env.close()
    np.savez_compressed(folder / (key + ".npz"), actions=actions)
    return {
        "arm": arm,
        "layout": layout["id"],
        "stages": stages,
        "start": initial,
        "cameras": frames,
        "stage_ticks": splits,
        "native_queries": queries,
        "stage_scores": results,
        "retained": keep,
        "success": success,
    }


def run(args):
    plan = json.loads(args.protocol.read_bytes())
    cfg = plan["so101"]
    folder = args.out / ("three-stage" if args.three_stage else "so101")
    folder.mkdir(exist_ok=True, parents=True)
    models = {
        t: json.loads((args.prior / "sequential" / f"misses-{t}.json").read_bytes())
        for t in TASKS
    }
    public = args.arms == ["public"]
    if not public and "public" in args.arms:
        raise ValueError("Use a separate process for the public weights")
    native = Native(args.checkpoint, PUBLIC_SHA if public else PARENT_SHA)
    initial = None
    for arm in args.arms:
        if arm in ("misses", "uniform"):
            pack = torch.load(args.out / (arm + ".pt"), weights_only=True)
            initial = apply(native.model, pack, initial)
        elif initial:
            raise ValueError("Run unmodified parents before native retraining arms")
        native.head.num_inference_timesteps = (
            native.steps if arm in ("public", "hybrid") else 1
        )
        path = folder / (arm + ".json")
        rows = json.loads(path.read_bytes()) if path.exists() else []
        for i in range(cfg["layouts"]):
            row = geometry(
                plan["study"] + ("/three-stage" if args.three_stage else "/test"), i
            )
            suite = (
                [
                    [("push", a), ("place", b), ("pick", a)]
                    for a, b in (COLORS, COLORS[::-1])
                ]
                if args.three_stage
                else cases(i)
            )
            for j, stages in enumerate(suite):
                if i * len(suite) + j < len(rows):
                    continue
                key = f"{arm}-{i}-{j}"
                outcome = trial(
                    native,
                    models,
                    row,
                    stages,
                    arm,
                    folder,
                    key,
                    cfg["phase_ticks"],
                    args.three_stage,
                )
                rows.append(
                    dict(
                        index=i,
                        case=j,
                        solver_steps=native.head.num_inference_timesteps,
                        **outcome,
                    )
                )
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(rows))
                tmp.replace(path)
            publish(
                args.out,
                "evaluate",
                "running",
                "SO-101 full policy: " + arm,
                round_id=4,
                done=i + 1,
                total=cfg["layouts"],
                unit="layouts",
            )
            print(arm, i, len(rows), sum(r["success"] for r in rows), flush=True)
    if args.takeover_control:
        if public:
            raise ValueError("The handoff experiment requires the V3 parent")
        from transfer_native_takeovers import evaluate

        evaluate(args.prior, args.out, args.protocol, native, original=initial)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("prior", "checkpoint", "out", "protocol"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "arms", nargs="+", choices=("public", "parent", "hybrid", "misses", "uniform")
    )
    p.add_argument("--three-stage", action="store_true")
    p.add_argument("--takeover-control", action="store_true")
    run(p.parse_args())
