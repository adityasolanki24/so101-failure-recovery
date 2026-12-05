"""Run with python -m demo. Simulation only."""

import os

# MuJoCo selects its GLContext at import time, before World is constructed.
os.environ.setdefault("MUJOCO_GL", "egl")
