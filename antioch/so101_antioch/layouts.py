"""The 10 fixed gate layouts. Robot base at the origin, table top at z = 0, x forward, y left (MuJoCo frame).

Layouts 0-6 are "seen": inside the region the MuJoCo/real demos cover (blocks at x 0.18-0.29, y +0.03..+0.16,
bowl near (0.225, -0.105), yaw within 15 deg). Layouts 7-9 are "held out": never use them, or anything
generated around them, for training. They mirror the table (blocks right, bowl left), turn blocks 30-45 deg,
and push targets to the edge of the seen range.
"""
from __future__ import annotations

from dataclasses import dataclass

BLOCK = 0.02          # cube edge, m (as the MuJoCo so101-blocks scene)
BOWL_RADIUS = 0.05    # flat target disc, m
TASK = "Put the red block in the bowl."
COLOURS = {"red_block": (0.9, 0.12, 0.1), "blue_block": (0.12, 0.3, 0.92), "green_block": (0.15, 0.75, 0.25)}


@dataclass(frozen=True)
class Layout:
    layout_id: int
    split: str                      # "seen" or "held_out"
    blocks: dict                    # name -> (x, y, yaw_rad)
    bowl: tuple                     # (x, y)
    target: str = "red_block"
    task: str = TASK


def _deg(d):
    return d * 3.141592653589793 / 180


LAYOUTS = [
    Layout(0, "seen", {"red_block": (0.205, 0.095, 0), "blue_block": (0.27, 0.05, 0), "green_block": (0.272, 0.145, 0)},
           (0.225, -0.105)),
    Layout(1, "seen", {"red_block": (0.24, 0.06, _deg(10)), "blue_block": (0.19, 0.13, 0),
                       "green_block": (0.285, 0.12, _deg(-5))}, (0.22, -0.11)),
    Layout(2, "seen", {"red_block": (0.27, 0.14, _deg(-8)), "blue_block": (0.21, 0.07, _deg(5)),
                       "green_block": (0.19, 0.15, 0)}, (0.235, -0.095)),
    Layout(3, "seen", {"red_block": (0.185, 0.04, 0), "blue_block": (0.25, 0.10, _deg(12)),
                       "green_block": (0.29, 0.04, 0)}, (0.21, -0.12)),
    Layout(4, "seen", {"red_block": (0.255, 0.115, _deg(15)), "blue_block": (0.20, 0.05, 0),
                       "green_block": (0.215, 0.155, _deg(-10))}, (0.24, -0.10)),
    Layout(5, "seen", {"red_block": (0.22, 0.155, _deg(-12)), "blue_block": (0.28, 0.08, 0),
                       "green_block": (0.19, 0.09, _deg(8))}, (0.225, -0.115)),
    Layout(6, "seen", {"red_block": (0.29, 0.07, _deg(5)), "blue_block": (0.23, 0.14, _deg(-15)),
                       "green_block": (0.185, 0.06, 0)}, (0.215, -0.09)),
    # Held out: mirrored table, larger yaw, edge-of-range positions.
    Layout(7, "held_out", {"red_block": (0.23, -0.08, _deg(35)), "blue_block": (0.28, -0.13, 0),
                           "green_block": (0.19, -0.14, _deg(20))}, (0.225, 0.11)),
    Layout(8, "held_out", {"red_block": (0.30, -0.03, _deg(-40)), "blue_block": (0.21, -0.06, _deg(30)),
                           "green_block": (0.26, -0.15, 0)}, (0.20, 0.13)),
    Layout(9, "held_out", {"red_block": (0.17, -0.12, _deg(45)), "blue_block": (0.25, -0.10, 0),
                           "green_block": (0.30, -0.08, _deg(-30))}, (0.27, 0.08)),
]


def layout(layout_id: int) -> Layout:
    if not 0 <= layout_id < len(LAYOUTS):
        raise ValueError(f"layout_id must be 0..{len(LAYOUTS) - 1}")
    return LAYOUTS[layout_id]
