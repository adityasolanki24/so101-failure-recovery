import os

os.environ.setdefault("MUJOCO_GL", "egl")
from .world import World

__all__ = ["World"]
