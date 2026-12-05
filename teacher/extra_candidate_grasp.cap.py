"""Acquire the cube from the candidate's incomplete approach."""
try:
    red = localize_object("red block")
    if red["pixels"] < 300:
        raise ValueError("The overhead camera sees only a sliver of the block")
except ValueError:
    move_to_pose((0.205, -0.055, 0.105), gripper_rad=0.52, seconds=0.8)
    red = localize_object("red block")
x, y, top = red["top_center_m"]
move_to_pose((x, y, top + 0.04), gripper_rad=0.52, seconds=1.0)
move_to_pose((x, y, top - 0.006), gripper_rad=0.52, seconds=0.8)
move_to_pose((x, y, top - 0.006), gripper_rad=-0.13, seconds=0.6)
move_to_pose((x, y, top + 0.055), gripper_rad=-0.13, seconds=1.35)
