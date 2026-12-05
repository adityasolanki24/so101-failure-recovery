# MANUAL primitive validation. This is human-authored and is never an LLM skill.
observe(cameras=["top", "wrist"])
set_gripper(1.0)
cube = localize_object("red cube")
box = localize_object("green box")
x = cube["xyz"][0]
y = cube["xyz"][1]
z = cube["xyz"][2]
move_to_pose([x, y, 0.08])
move_to_pose([x, y, z + 0.006])
set_gripper(0.0)
move_to_pose([x, y, 0.08])
move_to_pose([box["xyz"][0], box["xyz"][1], 0.08])
set_gripper(1.0)
move_to_pose([box["xyz"][0], box["xyz"][1], 0.08])
observe(cameras=["top", "wrist"])
