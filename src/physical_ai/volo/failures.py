"""Failure classes and the failure record VoLo writes for every failed step."""
from dataclasses import asdict, dataclass, field
from enum import Enum


class FailureClass(str, Enum):
    MISSED_GRASP = "missed_grasp"
    DROPPED = "dropped"
    WRONG_OBJECT = "wrong_object"
    MISSED_TARGET = "missed_target"
    STUCK = "stuck"
    COLLISION = "collision"
    KNOCKED = "knocked"
    WRONG_PLAN = "wrong_plan"
    PERCEPTION = "perception"   # calibration / perception: the scripted agent misses too

    @property
    def route(self):
        """Skill failures retrain the VLA (rescue + more demos); the rest are code or prompt fixes."""
        return "code_fix" if self in (FailureClass.WRONG_PLAN, FailureClass.PERCEPTION) else "retrain"


CLASSES = [c.value for c in FailureClass]
# When several detectors fire on one step, report the first in this order (cause before consequence).
PRECEDENCE = [FailureClass.COLLISION, FailureClass.STUCK, FailureClass.DROPPED, FailureClass.MISSED_GRASP,
              FailureClass.WRONG_OBJECT, FailureClass.MISSED_TARGET, FailureClass.KNOCKED]


@dataclass
class Step:
    index: int
    skill: str                 # "pick" | "place"
    object: str                # e.g. "red_block"
    target: str | None = None  # e.g. "bowl" for place
    instruction: str = ""      # what the VLA is told, e.g. "pick up the red block"

    def to_dict(self):
        return asdict(self)


@dataclass
class Verdict:
    ok: bool
    failure: FailureClass | None = None
    reason: str = ""
    t: float = 0.0                       # episode time (s) the failure was detected
    evidence: dict = field(default_factory=dict)
    fired: list = field(default_factory=list)   # every detector that fired, before precedence


@dataclass
class FailureRecord:
    run_id: str
    episode_id: str
    episode_ref: str            # where the episode lives (Alloy path or local folder)
    step: dict
    failure_class: str
    policy: str                 # "vla" or "agent"
    t: float                    # seconds since episode start
    wall_time: str
    reason: str                 # one line
    route: str                  # "retrain" | "code_fix"
    evidence: dict = field(default_factory=dict)
    snapshot: dict = field(default_factory=dict)   # MCAP topic + log time, local jpg paths
    rescue: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)
