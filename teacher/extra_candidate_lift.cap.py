"""Keep the existing grasp, settle the closed jaw and lift the tool vertically."""
x, y, z = get_robot_state()["tool_position_m"]
move_to_pose((x, y, z), gripper_rad=-0.13, seconds=0.4)
move_to_pose((x, y, z + 0.065), gripper_rad=-0.13, seconds=1.8)
