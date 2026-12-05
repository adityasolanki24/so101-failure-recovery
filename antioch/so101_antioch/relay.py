"""Relay between an Antioch SO-101 run and a policy that the session cannot reach (the team VLA server).

Antioch sessions have no Tailscale and no public address, so the sim serves observations on the declared
client-to-service route `sim.arm`, and this relay runs where both sides are reachable:

    antioch service ports --bind sim.arm=127.0.0.1:56322 --serve      # terminal 1, from this folder
    py -m so101_antioch.relay --loop                                  # terminal 2

The policy is any class `module:Class` with `act(observation, instruction) -> (n, 6) float array` of absolute joint
targets in rad, constructed with `image_shape=` and `hz=` keywords. The default is the VoLo client for a LeRobot 0.7
`lerobot-policy-server` (branch volo-so101, src/so101_recovery/volo/backend.py), which reads VOLO_VLA_ENDPOINT
(tcp/100.114.92.99:7447 on the tailnet) and VOLO_VLA_DEPLOYMENT.
"""
from __future__ import annotations

import argparse
import importlib
import math
import time

import numpy as np

from .protocol import PORT, AntiochArm

DEFAULT_POLICY = "so101_recovery.volo.backend:LeRobotRemoteVLA"


def load_policy(spec: str, image_shape, hz: float):
    module, _, cls = spec.partition(":")
    return getattr(importlib.import_module(module), cls)(image_shape=tuple(image_shape), hz=hz)


def to_policy_units(obs: dict, units: str) -> dict:
    """The sim speaks rad. `lerobot_deg` converts state to LeRobot degrees (gripper 0-100) for real-arm checkpoints."""
    if units == "rad":
        return obs
    s = np.asarray(obs["observation.state"], float)
    deg = np.degrees(s)
    deg[5] = np.clip((s[5] + 0.13) / 0.88 * 100.0, 0, 100)   # sim CLOSED -0.13 .. OPEN 0.75 rad -> 0..100
    return {**obs, "observation.state": deg.astype(np.float32)}


def from_policy_units(actions: np.ndarray, units: str) -> np.ndarray:
    a = np.asarray(actions, float).reshape(-1, 6)
    if units == "rad":
        return a
    out = np.radians(a)
    out[:, 5] = a[:, 5] / 100.0 * 0.88 - 0.13
    return out


def run_episode(arm: AntiochArm, policy, *, units: str = "rad", max_chunk: int = 0, verbose: bool = True) -> dict:
    """Observe -> infer -> step a chunk, until the sim says the episode is over."""
    meta = arm.call("hello")[0]["meta"]
    calls, steps, t0 = 0, 0, time.monotonic()
    while True:
        header, obs = arm.call("observe", images=True)
        if header.get("episode_over"):
            break
        actions = from_policy_units(policy.act(to_policy_units(obs, units), header["task"]), units)
        if max_chunk:
            actions = actions[:max_chunk]
        if not np.all(np.isfinite(actions)):
            raise ValueError("policy returned non-finite actions")
        reply = arm.step_chunk(actions)
        calls, steps = calls + 1, steps + int(reply.get("steps", 0))
        if verbose and calls % 10 == 0:
            print(f"  layout {meta['layout_id']}: {steps} steps, sim t={reply.get('t', math.nan):.1f}s, "
                  f"{calls / (time.monotonic() - t0):.1f} inferences/s", flush=True)
        if reply.get("episode_over"):
            break
    arm.call("bye")
    return {"layout_id": meta["layout_id"], "split": meta["split"], "steps": steps, "inferences": calls}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--policy", default=DEFAULT_POLICY, help="module:Class with act(observation, instruction)")
    p.add_argument("--units", choices=["rad", "lerobot_deg"], default="rad",
                   help="units the policy was trained in (sim checkpoints: rad)")
    p.add_argument("--max-chunk", type=int, default=0, help="execute at most this many actions per inference")
    p.add_argument("--loop", action="store_true", help="keep serving episodes (one per gate case)")
    args = p.parse_args(argv)
    policy = None
    while True:
        try:
            arm = AntiochArm(args.host, args.port)
        except OSError:
            if not args.loop:
                raise
            time.sleep(2)
            continue
        try:
            meta = arm.meta
            if policy is None:
                policy = load_policy(args.policy, meta["image_shape"], meta["hz"])
            print(f"episode: layout {meta['layout_id']} ({meta['split']}), task {meta['task']!r}", flush=True)
            print("  done:", run_episode(arm, policy, units=args.units, max_chunk=args.max_chunk), flush=True)
        except (ConnectionError, OSError) as exc:
            print(f"  connection ended: {exc}", flush=True)
        finally:
            arm.close()
        if not args.loop:
            break
        time.sleep(1)


if __name__ == "__main__":
    main()
