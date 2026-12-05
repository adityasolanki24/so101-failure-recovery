"""SO-101 forward kinematics and a top-down IK, in numpy only (runs inside Isaac and on a laptop).

Constants are the body offsets of MuJoCo Menagerie's `robotstudio_so101/so101.xml` (Apache-2.0, converted from
TheRobotStudio's SO-ARM100 URDF, the same source as Antioch's `robots/so101-follower@v2`). Joint angles are in
radians with the URDF zero; `so101_scene_check` measures how well this matches the Isaac asset.
"""
from __future__ import annotations

import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
LOWER = np.array([-1.91986, -1.7453293, -1.69, -1.658063, -2.7438473, -0.174533])
UPPER = np.array([1.91986, 1.7453293, 1.69, 1.658063, 2.8412063, 1.7453292])
HOME = np.array([0.0, -0.9, 0.95, 0.8, 0.0, 0.75])  # same rest pose as the MuJoCo so101 scenes

# (parent->child translation, parent->child rotation quaternion wxyz); every joint turns about local +Z.
_CHAIN = (
    ((0.0388353, 0.0, 0.0624), (0.0, 0.0, -1.0, 0.0)),  # base -> shoulder (shoulder_pan)
    ((-0.0303992, -0.0182778, -0.0542), (0.5, -0.5, -0.5, -0.5)),  # -> upper_arm (shoulder_lift)
    ((-0.11257, -0.028, 0.0), (0.7071068, 0.0, 0.0, 0.7071068)),  # -> lower_arm (elbow_flex)
    ((-0.1349, 0.0052, 0.0), (0.7071068, 0.0, 0.0, -0.7071068)),  # -> wrist (wrist_flex)
    ((0.0, -0.0611, 0.0181), (0.0172091, -0.0172091, 0.7068973, 0.7068973)),  # -> gripper (wrist_roll)
)
LINKS = ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper")
TOOL = np.array([0.003, 0.0, -0.095])  # between the jaw pads, in the gripper frame (as the MuJoCo scenes)
# Wrist camera on the gripper's camera mount (Menagerie `wrist_cam`), in the gripper frame.
WRIST_CAM_POS = np.array([-0.00296, 0.05436, -0.0531])
WRIST_CAM_QUAT = np.array([0.9582797, -0.2857919, -0.001556, 0.004547])
WRIST_CAM_FOVY_DEG = 61.0


def quat_to_matrix(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


_FIXED = [(np.array(p), quat_to_matrix(q)) for p, q in _CHAIN]


def link_poses(q) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """World (= robot base) position and rotation matrix of each link for joint angles q[:5]."""
    R, p = np.eye(3), np.zeros(3)
    out = {}
    for name, (offset, rot), angle in zip(LINKS, _FIXED, q[:5]):
        p = p + R @ offset
        R = R @ rot @ _rot_z(angle)
        out[name] = (p.copy(), R.copy())
    return out


def tool_pose(q) -> tuple[np.ndarray, np.ndarray]:
    p, R = link_poses(q)["gripper"]
    return p + R @ TOOL, R


_SEEDS = (HOME, np.array([0, 0.3, -0.2, 1.4, 0, 0]), np.array([0, -0.4, 0.2, 1.4, 0, 0]),
          np.array([0, 0.6, -0.9, 1.6, 0, 0]))


def solve_top_down(target, q0=None, **kw):
    """Tool point at `target` with tool Z down; tries q0 and a few seeds, returns the best (q, error_m)."""
    base = (HOME if q0 is None else np.asarray(q0, dtype=float)).copy()
    best = None
    for seed in (base, *_SEEDS):
        start = base.copy()
        start[:4] = seed[:4]
        start[0] = np.arctan2(target[1], target[0]) if seed is not base else start[0]
        q, err = _solve(target, start, **kw)
        if best is None or err < best[1] - 1e-6:
            best = (q, err)
        if err < 5e-4:
            break
    return best


def _solve(target, q0, *, iters=150, tol=1e-4, pitch_weight=0.15):
    """Damped least squares on pan/lift/elbow/wrist_flex: tool point at `target`, tool Z pointing down.

    The tool's local -Z goes out through the jaws, so "pointing down" means local +Z = world +Z.
    Returns (q, position_error_m). wrist_roll and gripper are kept from q0.
    """
    q = np.asarray(q0, dtype=float).copy()
    target = np.asarray(target, dtype=float)

    def residual(qq):
        p, R = tool_pose(qq)
        return np.r_[target - p, pitch_weight * (np.array([0, 0, 1.0]) - R[:, 2])[:2]]

    for _ in range(iters):
        r = residual(q)
        if np.linalg.norm(r[:3]) < tol and np.linalg.norm(r[3:]) < 0.02:
            break
        J = np.zeros((5, 4))
        for j in range(4):
            dq = np.zeros(6)
            dq[j] = 1e-5
            J[:, j] = (residual(q + dq) - r) / -1e-5
        step = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(5), r)
        q[:4] = np.clip(q[:4] + np.clip(step, -0.2, 0.2), LOWER[:4], UPPER[:4])
    return q, float(np.linalg.norm(target - tool_pose(q)[0]))


def roll_for_yaw(q, yaw: float) -> float:
    """wrist_roll that lines the jaws up with a block of yaw `yaw` (mod 90 deg), nearest the current roll."""
    q = np.asarray(q, dtype=float).copy()
    q[4] = 0.0
    _, R = tool_pose(q)
    jaw_yaw = np.arctan2(R[1, 1], R[0, 1])  # jaws close along the tool's local Y
    best = None
    for k in range(-4, 5):
        # With tool Z vertical, wrist_roll turns the tool about world Z (sign from tool Z = +world Z).
        roll = (yaw + k * np.pi / 2) - jaw_yaw
        roll = (roll + np.pi) % (2 * np.pi) - np.pi
        if LOWER[4] <= roll <= UPPER[4] and (best is None or abs(roll) < abs(best)):
            best = roll
    return 0.0 if best is None else float(best)
