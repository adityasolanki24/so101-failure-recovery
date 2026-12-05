"""Codex-generated ASPIRE program for the red block in the SO-101 MuJoCo scene."""

# The initial overhead view of development layout 0 shows only a strip of red
# behind the links. Station the empty arm on the bowl side to clear this camera.
move_to_pose((0.20, -0.07, 0.11), gripper_rad=0.52, seconds=1.1)
block = localize_object("red block")
x, y, top = block["top_center_m"]
move_to_pose((x, y, top + 0.050), gripper_rad=0.52, seconds=1.5)
move_to_pose((x, y, top - 0.006), gripper_rad=0.52, seconds=1.25)
move_to_pose((x, y, top - 0.006), gripper_rad=-0.13, seconds=0.8)
move_to_pose((x, y, top + 0.060), gripper_rad=-0.13, seconds=1.8)
