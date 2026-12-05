"""ASPIRE pick from the learned policy's pre-contact approach."""
try:
    block = localize_object("red block")
except ValueError:
    # A partly occluded top face cannot supply a reliable grasp center.
    move_to_pose((0.20, -0.07, 0.11), gripper_rad=0.52, seconds=1.1)
    block = localize_object("red block")
x, y, top = block["top_center_m"]
move_to_pose((x, y, top + 0.050), gripper_rad=0.52, seconds=1.5)
move_to_pose((x, y, top - 0.006), gripper_rad=0.52, seconds=1.25)
move_to_pose((x, y, top - 0.006), gripper_rad=-0.13, seconds=0.8)
move_to_pose((x, y, top + 0.060), gripper_rad=-0.13, seconds=1.8)
