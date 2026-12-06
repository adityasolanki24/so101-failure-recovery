"""Compare the fitted waypoint method, published Meta-World experts and released SmolVLA."""

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import cv2
import numpy as np
from landmark_policy import align, target_point
from metaworld.env_dict import ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE
from metaworld.policies import ENV_POLICY_MAP

PHASES = 32


def scene(task, seed):
    env = ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE[task + "-goal-observable"](
        seed=seed, render_mode="rgb_array"
    )
    env.model.cam_pos[2] = [0.75, 0.075, 0.7]
    env.mujoco_renderer.camera_id = env.model.camera("corner2").id
    o, _ = env.reset()
    return env, o


def image(env):
    return np.flip(env.render(), (0, 1)).copy()


def feature(rgb):
    return (
        cv2.resize(rgb, (40, 40), interpolation=cv2.INTER_AREA)
        .astype(float)
        .reshape(-1)
        / 255.0
    )


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def atomic(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, allow_nan=False))
    tmp.replace(path)


def experts(task, seed, horizon, *, save_image=False):
    env, obs = scene(task, seed)
    expert = ENV_POLICY_MAP[task]()
    ref = obs[4:7].copy()
    initial = digest(obs)
    rgb = image(env) if save_image else None
    moves = []
    acts = []
    try:
        for _ in range(horizon):
            a = np.asarray(expert.get_action(obs)).clip(-1, 1)
            obs, _, _, trunc, info = env.step(a)
            acts.append(a.copy())
            moves.append([*env.data.mocap_pos[0], float(a[3]), 1.0])
            if info["success"] or trunc:
                break
        return {
            "target": ref,
            "initial": initial,
            "rgb": rgb,
            "moves": np.asarray(moves),
            "actions": np.stack(acts),
            "success": bool(info["success"]),
        }
    finally:
        env.close()


def fit(task, cfg, out):
    lessons = []
    part = out / task
    part.mkdir(exist_ok=True, parents=True)
    for seed in range(cfg["train_seeds"][0], cfg["train_seeds"][1] + 1):
        ep = experts(task, seed, cfg["horizon"], save_image=True)
        if ep["success"]:
            moves = ep["moves"]
            phases = np.rint(np.linspace(0, len(moves) - 1, PHASES)).astype(int)
            lessons.append(
                {
                    "target": ep["target"],
                    "post": moves[phases],
                    "n": len(moves),
                    "f": feature(ep["rgb"]),
                    "seed": seed,
                }
            )
            np.savez_compressed(
                part / f"demo-{seed}.npz",
                actions=ep["actions"],
                target=ep["target"],
                rgb=ep["rgb"],
                motor_targets=moves,
            )
        if len(lessons) == cfg["lessons"]:
            break
    if len(lessons) < 2:
        raise ValueError(f"Insufficient expert successes for {task}")
    return fit_examples(lessons, part)


def fit_examples(lessons, part):
    trajectory = align(lessons, "post", blend=True)
    x = np.stack([s["f"] for s in lessons])
    y = np.stack([s["target"] for s in lessons])
    xm, ym = x.mean(0), y.mean(0)
    x -= xm
    gram = x @ x.T
    ridge = max(np.trace(gram) / len(x) * 0.01, 1e-7)
    w = x.T @ np.linalg.solve(gram + ridge * np.eye(len(x)), y - ym)
    np.savez_compressed(part / "sensor.npz", center=xm, mean=ym, coef=w)
    model = {
        "phase": trajectory,
        "steps": int(np.median([s["n"] for s in lessons])),
        "seeds": [s["seed"] for s in lessons],
    }
    atomic(part / "model.json", model)
    return model


def rollout(task, seed, horizon, arm, folder, smol=None, initial_rgb=None):
    env, obs = scene(task, seed)
    initial = digest(obs)
    if initial_rgb is None:
        rgb = image(env)
    else:
        with np.load(initial_rgb) as shared:
            if initial != str(shared["initial"]):
                raise ValueError("The shared first exposure belongs to another reset")
            rgb = shared["rgb"]
    img_sha = digest(rgb)
    if arm == "expert":
        policy = ENV_POLICY_MAP[task]()
    elif arm == "smolvla":
        smol.reset(task, seed)
    else:
        model = json.loads((folder / "model.json").read_bytes())
        with np.load(folder / "sensor.npz") as s:
            ref = (
                (feature(rgb) - s["center"]) @ s["coef"] + s["mean"]
                if arm == "rgb-landmark"
                else obs[4:7].copy()
            )
        positions = np.stack(
            [target_point(m, ref, arm == "absolute") for m in model["phase"]]
        )
        grips = np.array([m["gripper"] for m in model["phase"]])
        # Meta-World resets its Cartesian command to the task's nominal robot home.
        cursor = np.asarray(env.hand_init_pos, dtype=float).copy()
    actions = []
    try:
        for t in range(horizon):
            if arm == "expert":
                a = policy.get_action(obs)
            elif arm == "smolvla":
                a = smol.act(obs[:4], rgb if t == 0 else None, env)
            else:
                tau = min(1.0, t / max(1, model["steps"] - 1)) * (PHASES - 1)
                k = int(tau)
                frac = tau - k
                goal = (
                    positions[k] * (1 - frac) + positions[min(k + 1, PHASES - 1)] * frac
                )
                delta = np.clip((goal - cursor) / env.action_scale, -1, 1)
                a = np.r_[delta, grips[round(tau)]]
                cursor = np.clip(
                    cursor + env.action_scale * delta, env.mocap_low, env.mocap_high
                )
            a = np.clip(a, -1, 1)
            if a.shape != (4,) or not np.isfinite(a).all():
                raise ValueError("Invalid action")
            actions.append(a.copy())
            obs, _, _, trunc, info = env.step(a)
            if info["success"] or trunc:
                break
        np.savez_compressed(folder / f"{arm}-{seed}.npz", actions=np.stack(actions))
        return {
            "task": task,
            "seed": seed,
            "arm": arm,
            "initial": initial,
            "image": img_sha,
            "success": bool(info["success"]),
            "ticks": len(actions),
        }
    finally:
        env.close()


class Smol:
    def __init__(self, assets):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        p = assets / "smol"
        cfg = PreTrainedConfig.from_pretrained(p)
        cfg.device = "cuda"
        cfg.vlm_model_name = str(assets / "smol-vlm")
        cfg.load_vlm_weights = False
        self.policy = (
            get_policy_class(cfg.type).from_pretrained(p, config=cfg).eval().cuda()
        )
        self.pre, self.post = make_pre_post_processors(
            cfg,
            pretrained_path=str(p),
            preprocessor_overrides={
                "device_processor": {"device": "cuda"},
                "tokenizer_processor": {"tokenizer_name": str(assets / "smol-vlm")},
            },
        )
        self.prompts = json.loads((assets / "metaworld_config.json").read_bytes())[
            "TASK_DESCRIPTIONS"
        ]
        self.torch = torch

    def reset(self, task, seed):
        self.task = task
        self.torch.manual_seed(seed)
        self.policy.reset()
        self.queue = []

    def act(self, state, rgb, env):
        if not self.queue:
            torch = self.torch
            rgb = image(env) if rgb is None else rgb
            inp = {
                "observation.state": torch.tensor(state.copy(), dtype=torch.float32),
                "observation.images.camera1": torch.from_numpy(rgb)
                .permute(2, 0, 1)
                .float()
                / 255.0,
                "task": self.prompts[self.task],
            }
            with torch.inference_mode():
                batch = self.pre(inp)
                actions = self.policy.predict_action_chunk(batch)[0]
                self.queue = list(
                    self.post(actions)
                    .cpu()
                    .numpy()[: self.policy.config.n_action_steps]
                )
        return self.queue.pop(0)


def run(args):
    cfg = json.loads(args.protocol.read_bytes())["metaworld"]
    smol = Smol(args.assets) if args.arm == "smolvla" else None
    for task in cfg["tasks"]:
        part = args.out / task
        part.mkdir(exist_ok=True, parents=True)
        if args.arm == "fit":
            fit(task, cfg, args.out)
            print("fit", task, flush=True)
            continue
        path = part / (args.arm + ".json")
        rows = json.loads(path.read_bytes()) if path.is_file() else []
        for seed in range(cfg["test_seeds"][0] + len(rows), cfg["test_seeds"][1] + 1):
            rows.append(rollout(task, seed, cfg["horizon"], args.arm, part, smol))
            atomic(path, rows)
        print(task, args.arm, sum(r["success"] for r in rows), len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("protocol", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "arm",
        choices=(
            "fit",
            "expert",
            "rgb-landmark",
            "state-landmark",
            "absolute",
            "smolvla",
        ),
    )
    p.add_argument("--assets", type=Path)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Constant.*")
        run(p.parse_args())
