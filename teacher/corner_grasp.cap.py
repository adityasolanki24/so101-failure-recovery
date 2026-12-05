"""Codex's ASPIRE revision after the fixed jaw pushed down on a cube corner."""
import math

move_to_pose((0.20, -0.07, 0.11), gripper_rad=0.52, seconds=1.1)
block = localize_object("red block")
x, y, top = block["top_center_m"]
# At full opening the asymmetric moving jaw has extra clearance. Shift the
# fixed jaw away from the rotated corner before descent and close on its faces.
radius = math.hypot(x, y)
x, y = x - 0.005 * x / radius, y - 0.005 * y / radius
move_to_pose((x, y, top + 0.050), gripper_rad=0.52, seconds=1.5)
move_to_pose((x, y, top - 0.004), gripper_rad=0.52, seconds=1.25)
move_to_pose((x, y, top - 0.004), gripper_rad=-0.13, seconds=0.8)
move_to_pose((x, y, top + 0.060), gripper_rad=-0.13, seconds=1.8)
