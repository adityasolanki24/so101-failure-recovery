"""Per-step failure monitor: robot-signal rules at control rate, then a camera check (judge) after the step.

Telemetry sample (one per control tick), units chosen so the same rules run on the sim and the real arm:
  t         seconds since episode start
  q, cmd    6 joint positions / commanded targets, radians (so_follower order, gripper last)
  qd        6 joint velocities, rad/s
  load      6 servo loads as a fraction of stall torque, -1..1 (Feetech Present_Load / 1000, sim: force / forcerange)
  aperture  gripper opening 0 (fully closed) .. 1 (fully open), from the gripper calibration
  cmd_aperture  commanded opening, same scale
Rules (thresholds in MonitorConfig):
  missed grasp  gripper commanded closed and settled at <= empty_aperture (it closed on nothing)
  dropped       after a good grasp, the opening falls to <= empty_aperture before the release command
  collision     an arm servo near stall load, far from its target and not moving, for >= collision_ticks
  stuck         no joint moves more than stuck_range over stuck_window_s, or it oscillates in place, or timeout
Camera check (judge, after the step): wrong object in the gripper, object not in the target, a neighbour moved.
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .failures import PRECEDENCE, FailureClass as F, Verdict


@dataclass
class MonitorConfig:
    hz: float = 25.0
    empty_aperture: float = .06          # opening at or below this after closing = nothing in the gripper
    closed_cmd: float = .3               # commanded opening below this = "close" command
    open_cmd: float = .6                 # commanded opening above this = "open/release" command
    settle_ticks: int = 6                # gripper settled = aperture changes < .01 for this many ticks
    pick_tail_s: float = 1.2             # a pick step ends this long after the grasp settles (lift)
    place_tail_s: float = .8             # a place step ends this long after release
    collision_load: float = .85
    collision_err: float = .045
    collision_vel: float = .05
    collision_ticks: int = 8
    stuck_window_s: float = 5.0
    stuck_range: float = .02             # rad: max joint excursion over the window counted as "not moving"
    oscillation_path: float = 1.0        # rad of total joint travel in the window with ...
    oscillation_net: float = .06         # ... less than this net displacement = oscillating in place
    step_timeout_s: float = 25.0
    arm_joints: tuple = (0, 1, 2, 3)


@dataclass
class StepWatch:
    """Robot-signal state machine for one step. Feed it every telemetry sample; it says when the step is over."""
    skill: str
    cfg: MonitorConfig = field(default_factory=MonitorConfig)

    def __post_init__(self):
        self.t0 = None
        self.history = deque(maxlen=int(self.cfg.stuck_window_s * self.cfg.hz))
        self.closed_at = None        # time the close command settled
        self.grasp_aperture = None
        self.released_at = None
        self.collision_run = 0
        self.flags = {}              # FailureClass -> (t, reason, evidence)
        self.done = False
        self.end_reason = ""

    def _flag(self, cls, t, reason, **evidence):
        if cls not in self.flags:
            self.flags[cls] = (t, reason, evidence)

    def update(self, s):
        cfg = self.cfg
        t = s["t"]
        if self.t0 is None:
            self.t0 = t
        self.history.append(s)
        # collision / strain
        hot = [j for j in cfg.arm_joints if abs(s["load"][j]) > cfg.collision_load
               and abs(s["cmd"][j] - s["q"][j]) > cfg.collision_err and abs(s["qd"][j]) < cfg.collision_vel]
        self.collision_run = self.collision_run + 1 if hot else 0
        if self.collision_run >= cfg.collision_ticks:
            self._flag(F.COLLISION, t, f"servo strain on joint {hot[0]}: load {s['load'][hot[0]]:+.2f} of stall, "
                       f"{abs(s['cmd'][hot[0]] - s['q'][hot[0]]):.2f} rad from target, not moving",
                       joint=hot[0], load=float(s["load"][hot[0]]))
        # gripper events
        # settled = the close command has been held for settle_ticks and the opening stopped changing over those
        # ticks (samples from before the command never count; raise settle_ticks if the arm lags more than that)
        recent = list(self.history)[-cfg.settle_ticks:]
        settled = len(recent) == cfg.settle_ticks and all(r["cmd_aperture"] < cfg.closed_cmd for r in recent)             and np.ptp([r["aperture"] for r in recent]) < .01
        if self.closed_at is None and s["cmd_aperture"] < cfg.closed_cmd and settled and self.released_at is None:
            if self.skill == "pick":
                self.closed_at = t
                self.grasp_aperture = s["aperture"]
                if s["aperture"] <= cfg.empty_aperture:
                    self._flag(F.MISSED_GRASP, t, f"gripper closed fully (opening {s['aperture']:.2f}): nothing grasped",
                               aperture=float(s["aperture"]))
        if self.skill == "place" and self.released_at is None and s["cmd_aperture"] > cfg.open_cmd:
            self.released_at = t
        holding_phase = (self.skill == "pick" and self.closed_at is not None and F.MISSED_GRASP not in self.flags) or \
                        (self.skill == "place" and self.released_at is None)
        if holding_phase and s["aperture"] <= cfg.empty_aperture and s["cmd_aperture"] < cfg.closed_cmd:
            self._flag(F.DROPPED, t, f"gripper snapped fully closed mid-carry (opening {s['aperture']:.2f})",
                       aperture=float(s["aperture"]))
        # stuck: no progress over the window, or oscillating in place
        if len(self.history) == self.history.maxlen:
            q = np.array([h["q"] for h in self.history])
            excursion = np.ptp(q, axis=0).max()
            path = np.abs(np.diff(q, axis=0)).sum(axis=0).max()
            net = np.abs(q[-1] - q[0]).max()
            if excursion < cfg.stuck_range:
                self._flag(F.STUCK, t, f"no joint moved more than {excursion:.3f} rad in {cfg.stuck_window_s:.0f} s",
                           excursion=float(excursion))
            elif path > cfg.oscillation_path and net < cfg.oscillation_net:
                self._flag(F.STUCK, t, f"oscillating: {path:.2f} rad of travel, {net:.3f} rad net in "
                           f"{cfg.stuck_window_s:.0f} s", path=float(path), net=float(net))
        if t - self.t0 > cfg.step_timeout_s:
            self._flag(F.STUCK, t, f"step timeout after {cfg.step_timeout_s:.0f} s")
        # step end
        if any(c in self.flags for c in (F.COLLISION, F.STUCK, F.DROPPED, F.MISSED_GRASP)):
            self.done, self.end_reason = True, "robot-signal failure"
        elif self.skill == "pick" and self.closed_at is not None and t - self.closed_at >= cfg.pick_tail_s:
            self.done, self.end_reason = True, "grasped and lifted"
        elif self.skill == "place" and self.released_at is not None and t - self.released_at >= cfg.place_tail_s:
            self.done, self.end_reason = True, "released"
        return self.done


def classify(step, watch, check, t_end):
    """Combine robot-signal flags with the camera check. `check` is the judge's answer for this step:
    {"holding": name|None, "in_target": bool|None, "moved": [names], "reason": str}."""
    fired = dict(watch.flags)
    if step.skill == "pick" and F.MISSED_GRASP not in fired and F.DROPPED not in fired:
        holding = check.get("holding")
        if holding is not None and holding != step.object:
            fired[F.WRONG_OBJECT] = (t_end, f"holding {holding}, step wanted {step.object}", {"holding": holding})
        elif holding is None and not watch.flags:
            fired[F.MISSED_GRASP] = (t_end, "camera: gripper is empty after the grasp", {})
    if step.skill == "place" and F.DROPPED not in fired and check.get("in_target") is False:
        fired[F.MISSED_TARGET] = (t_end, f"camera: {step.object} not in the {step.target} after release", {})
    moved = [m for m in check.get("moved", []) if m != step.object]
    if moved:
        fired[F.KNOCKED] = (t_end, f"camera: {', '.join(moved)} moved during the step", {"moved": moved})
    for cls in PRECEDENCE:
        if cls in fired:
            t, reason, evidence = fired[cls]
            return Verdict(False, cls, reason, t, evidence, [c.value for c in PRECEDENCE if c in fired])
    return Verdict(True, None, watch.end_reason, t_end)
