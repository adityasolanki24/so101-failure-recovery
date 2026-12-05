"""In-session reference policies for the gate, plus the episode scorer. Pure numpy.

scripted  oracle pick-and-place from ground-truth block poses (top-down IK, joint-space interpolation).
          It is the gate's upper reference and the check that the checks can pass; it is not a learned policy.
random    a bounded random walk around the home pose: the lower reference (should score 0/10).
"""
from __future__ import annotations

import numpy as np

from . import kinematics as K
from .layouts import BOWL_RADIUS

JAW_OPEN, JAW_CLOSED = 0.55, -0.15


def _reachable(xy, zs, q0):
    """Highest z in `zs` whose top-down IK lands within 1.5 mm; returns (q, z)."""
    best = None
    for z in zs:
        q, err = K.solve_top_down([xy[0], xy[1], z], q0)
        if err < 1.5e-3:
            return q, z
        if best is None or err < best[2]:
            best = (q, z, err)
    return best[0], best[1]


def _jaw(q, jaw):
    q = np.asarray(q, float).copy()
    q[5] = jaw
    return q


def interpolate(start, waypoints, hz, lower, upper) -> list:
    """Smoothstep joint-space interpolation through (target, seconds) waypoints, clipped to limits."""
    plan, prev = [], np.asarray(start, float)
    for target, sec in waypoints:
        n = max(1, int(sec * hz))
        for i in range(1, n + 1):
            f = i / n
            f = f * f * (3 - 2 * f)
            plan.append(np.clip(prev + f * (target - prev), lower, upper))
        prev = np.asarray(target, float)
    return plan


def pick_waypoints(block_pos, yaw, q0):
    """Above (open) -> grasp -> close -> lift, for a block centre `block_pos` with yaw `yaw` (rad)."""
    block = np.asarray(block_pos, float)
    q_above, _ = _reachable(block[:2], np.arange(0.075, 0.025, -0.005), q0)
    q_above[4] = K.roll_for_yaw(q_above, yaw)
    q_grasp, _ = K.solve_top_down([block[0], block[1], block[2] - 0.002], q_above)
    q_grasp[4] = q_above[4]
    q_lift, _ = _reachable(block[:2], np.arange(0.08, 0.04, -0.005), q_grasp)
    q_lift[4] = q_above[4]
    return [(_jaw(q_above, JAW_OPEN), 1.6), (_jaw(q_grasp, JAW_OPEN), 1.2), (_jaw(q_grasp, JAW_CLOSED), 0.8),
            (_jaw(q_grasp, JAW_CLOSED), 0.4), (_jaw(q_lift, JAW_CLOSED), 1.2)]


def place_waypoints(target_xy, q0, roll=None):
    """Carry over the target -> lower -> open -> back up; keeps the current wrist roll."""
    q0 = np.asarray(q0, float)
    roll = q0[4] if roll is None else roll
    q_over, _ = _reachable(np.asarray(target_xy, float), np.arange(0.08, 0.04, -0.005), q0)
    q_over[4] = roll
    q_place, _ = K.solve_top_down([target_xy[0], target_xy[1], 0.032], q_over)
    q_place[4] = roll
    return [(_jaw(q_over, JAW_CLOSED), 1.8), (_jaw(q_place, JAW_CLOSED), 1.0), (_jaw(q_place, JAW_OPEN), 0.6),
            (_jaw(q_over, JAW_OPEN), 0.8)]


def skill_plan(name: str, truth: dict, q_now, hz, lower, upper, obj: str | None = None,
               target: str | None = None) -> list:
    """Server-side rescue skills for VoLo / the robot agent: home, release, pick(obj), place(obj, target)."""
    q_now = np.asarray(q_now, float)
    if name == "home":
        wps = [(_jaw(K.HOME, q_now[5]), 1.4)]
    elif name == "release":
        wps = [(_jaw(q_now, JAW_OPEN), 0.6)]
    elif name == "pick":
        if obj not in truth:
            raise ValueError(f"unknown object {obj!r}; known: {sorted(k for k in truth if k.endswith('_block'))}")
        wps = pick_waypoints(truth[obj]["pos"], float(truth[obj]["yaw"]), q_now)
    elif name == "place":
        dest = truth["bowl"]["pos"] if target in (None, "bowl") else truth[target]["pos"]
        wps = place_waypoints(dest[:2], q_now)
    else:
        raise ValueError(f"unknown skill {name!r}; use home, release, pick, place")
    return interpolate(q_now, wps, hz, lower, upper)


class ScriptedPolicy:
    """Oracle: home -> pick(target) -> place(bowl) -> home, from ground truth at episode start."""

    name = "scripted"

    def __init__(self, truth: dict, target: str, hz: float, lower, upper):
        self.hz, self.lower, self.upper = hz, np.asarray(lower), np.asarray(upper)
        q_home = _jaw(K.HOME, JAW_OPEN)
        pick = pick_waypoints(truth[target]["pos"], float(truth[target]["yaw"]), q_home)
        place = place_waypoints(np.asarray(truth["bowl"]["pos"])[:2], pick[-1][0])
        self.waypoints = [(q_home, 0.8), *pick, *place, (q_home, 1.4)]
        self.plan = interpolate(q_home, self.waypoints, hz, self.lower, self.upper)
        self.k = 0

    @property
    def done(self) -> bool:
        return self.k >= len(self.plan)

    def act(self, observation=None) -> np.ndarray:
        a = self.plan[min(self.k, len(self.plan) - 1)]
        self.k += 1
        return a


class RandomPolicy:
    name = "random"

    def __init__(self, seed: int, lower, upper, scale=0.04):
        self.rng = np.random.default_rng(seed)
        self.lower, self.upper, self.scale = np.asarray(lower), np.asarray(upper), scale
        self.q = K.HOME.copy()
        self.done = False

    def act(self, observation=None) -> np.ndarray:
        self.q = np.clip(self.q + self.rng.normal(0, self.scale, 6) + 0.05 * (K.HOME - self.q),
                         self.lower, self.upper)
        return self.q.copy()


class EpisodeScorer:
    """Gate checks, evaluated every control step from ground truth.

    in target region  target block centre within the bowl disc, resting (z < 2.5 cm, slow) at the end
    no drop           after the block was lifted (> 3.5 cm), it never comes down outside the bowl,
                      and no block ever leaves the table
    within time limit the block first rests in the bowl (for 0.5 s) before `time_limit_s` of sim time
    """

    def __init__(self, target: str, bowl_xy, time_limit_s: float, hz: float):
        self.target, self.bowl, self.limit, self.hz = target, np.asarray(bowl_xy, float), time_limit_s, hz
        self.lifted = self.dropped = self.off_table = False
        self.in_since = None
        self.success_t = None
        self.max_height = 0.0
        self.drop_detail = ""
        self.prev = None

    def in_region(self, pos) -> bool:
        return float(np.linalg.norm(pos[:2] - self.bowl)) <= BOWL_RADIUS and pos[2] < 0.025

    def update(self, t: float, positions: dict) -> None:
        p = np.asarray(positions[self.target], float)
        speed = 0.0 if self.prev is None else float(np.linalg.norm(p - self.prev) * self.hz)
        self.prev = p
        self.max_height = max(self.max_height, float(p[2]))
        if p[2] > 0.035:
            self.lifted = True
        if self.lifted and not self.dropped and p[2] < 0.02 and \
                float(np.linalg.norm(p[:2] - self.bowl)) > BOWL_RADIUS + 0.01:
            self.dropped, self.drop_detail = True, f"down at {np.round(p, 3).tolist()} t={t:.2f}s"
        for name, q in positions.items():
            if q[2] < -0.02:
                self.off_table = True
                if name == self.target and not self.dropped:
                    self.dropped, self.drop_detail = True, f"{name} fell off the table t={t:.2f}s"
        if self.in_region(p) and speed < 0.02:
            self.in_since = t if self.in_since is None else self.in_since
            if self.success_t is None and t - self.in_since >= 0.5:
                self.success_t = self.in_since
        else:
            self.in_since = None

    @property
    def settled_success(self) -> bool:
        return self.success_t is not None and self.in_since is not None
