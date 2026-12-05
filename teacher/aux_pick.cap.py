"""Localize and lift the red cube from a previously unseen table arrangement."""
import math

try:
    red = localize_object("red block")
    if red["pixels"] < 300:
        raise ValueError("Only a portion of the cube is visible")
except ValueError:
    move_to_pose((0.198, -0.085, 0.125), gripper_rad=0.52, seconds=1.0)
    try:
        red = localize_object("red block")
        if red["pixels"] < 300:
            raise ValueError("The gripper still occludes the overhead view")
    except ValueError:
        move_to_pose((0.198, 0.085, 0.125), gripper_rad=0.52, seconds=1.2)
        red = localize_object("red block")
x, y, top = red["top_center_m"]
r = math.hypot(x, y)
x, y = x - 0.0025 * x / r, y - 0.0025 * y / r
move_to_pose((x, y, top + 0.05), gripper_rad=0.52, seconds=1.45)
move_to_pose((x, y, top - 0.005), gripper_rad=0.52, seconds=1.1)
move_to_pose((x, y, top - 0.005), gripper_rad=-0.13, seconds=0.75)
move_to_pose((x, y, top + 0.06), gripper_rad=-0.13, seconds=1.5)
