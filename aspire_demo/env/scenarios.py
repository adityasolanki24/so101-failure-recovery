"""Create a missed grasp by actually moving and closing the simulated gripper."""

import numpy as np
from tools import RobotTools


def missed_grasp(world, seed, log_dir=None):
    world.reset(seed)
    tools = RobotTools(world, log_dir)
    before = world.data.xpos[world.model.body("red_cube").id].copy()
    cube = tools.call("localize_object", ["red cube"], {})
    x, y, _ = cube["xyz"]
    tools.call("set_gripper", [1.0], {})
    tools.call("move_to_pose", [[x, y, 0.075]], {})
    tools.call("set_gripper", [0.0], {})
    after = world.data.xpos[world.model.body("red_cube").id].copy()
    gap = float(world.ee()[2] - (after[2] + 0.015))
    report = {
        "scenario": "missed_grasp",
        "cube_displacement_m": float(np.linalg.norm(after - before)),
        "cube_on_table": bool(abs(after[2] - 0.015) < 0.002),
        "gripper_above_cube_top_m": gap,
        "gripper_closed": world.robot_state()["gripper_opening"] < 0.05,
        "post_failure_robot": world.robot_state(),
        "attempted_action": "Move above red cube to z=0.075 m and close gripper without descending",
        "reason": "Gripper closed in empty space above cube; no cube was grasped",
    }
    if not (
        report["cube_on_table"]
        and report["cube_displacement_m"] < 0.002
        and gap > 0.035
        and report["gripper_closed"]
    ):
        raise RuntimeError(f"failed_to_construct_missed_grasp: {report}")
    return report
