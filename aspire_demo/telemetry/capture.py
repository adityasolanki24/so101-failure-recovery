"""Copy named MuJoCo state on the control thread; encode cameras on a bounded worker."""

import copy
import io
import math
import queue
import threading
import time

import mujoco
import numpy as np
from PIL import Image

JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
DEFAULT_CAMERA_HZ = 5


class CameraCapture:
    def __init__(self, model, producer, cameras: dict[str, str], capacity=128):
        self.model = copy.copy(model)
        self.producer, self.cameras = producer, cameras
        self.queue = queue.Queue(maxsize=capacity)
        self.dropped = 0
        self.error = None
        self.ready = threading.Event()
        self.thread = threading.Thread(
            target=self._run, daemon=True, name="camera-encoder"
        )
        self.thread.start()
        if not self.ready.wait(30):
            self.error = "Camera warmup timed out"

    def submit(self, data):
        snapshot = (
            self.producer.clock.stamp(),
            float(data.time),
            data.qpos.copy(),
            data.mocap_pos.copy(),
            data.mocap_quat.copy(),
        )
        try:
            self.queue.put_nowait(snapshot)
        except queue.Full:
            self.dropped += 1

    def _run(self):
        try:
            data = mujoco.MjData(self.model)
            with mujoco.Renderer(self.model, height=240, width=320) as renderer:
                mujoco.mj_forward(self.model, data)
                for camera in self.cameras.values():
                    renderer.update_scene(data, camera=camera)
                    renderer.render()
                self.ready.set()
                while (snapshot := self.queue.get()) is not None:
                    stamp, sim_time, qpos, mocap_pos, mocap_quat = snapshot
                    data.qpos[:] = qpos
                    data.mocap_pos[:] = mocap_pos
                    data.mocap_quat[:] = mocap_quat
                    data.time = sim_time
                    # Rendering only needs body/geometry/camera transforms. Avoid
                    # running collision detection and motor dynamics a second time.
                    mujoco.mj_kinematics(self.model, data)
                    mujoco.mj_comPos(self.model, data)
                    mujoco.mj_camlight(self.model, data)
                    started = self.producer.clock.stamp()
                    for topic, camera in self.cameras.items():
                        renderer.update_scene(data, camera=camera)
                        encoded = io.BytesIO()
                        Image.fromarray(renderer.render()).save(
                            encoded, format="JPEG", quality=80
                        )
                        self.producer.image(topic, encoded.getvalue(), stamp, camera)
                    self.producer.json(
                        "/recording/status",
                        {
                            "event": "camera_capture",
                            "payload": {
                                "capture_timestamp_ns": stamp,
                                "render_started_ns": started,
                                "render_finished_ns": self.producer.clock.stamp(),
                                "cameras": self.cameras,
                                "source": "copied_mujoco_state",
                            },
                        },
                        sim_time=sim_time,
                    )
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"
            self.ready.set()

    def close(self):
        if self.thread.is_alive():
            try:
                self.queue.put(None, timeout=10)
            except queue.Full:
                self.error = "Camera worker failed to drain"
            self.thread.join(timeout=20)
        if self.thread.is_alive():
            self.error = "Camera worker did not finish"
        self.producer.json(
            "/recording/status",
            {
                "event": "camera_summary",
                "payload": {
                    "dropped_snapshots": self.dropped,
                    "error": self.error,
                },
            },
        )


class TelemetryCapture:
    def __init__(self, model, producer, *, telemetry_hz=30, camera_hz=5):
        self.model, self.producer = model, producer
        for value in (telemetry_hz, camera_hz):
            if not math.isfinite(value) or value < 0 or value > 60:
                raise ValueError("Capture rates must be between 0 and 60 Hz")
        if telemetry_hz == 0:
            raise ValueError("Numeric telemetry rate must be positive")
        self.hz, self.camera_hz = telemetry_hz, camera_hz
        self.names = list(JOINTS)
        self.qids = np.array([int(model.joint(name).qposadr[0]) for name in self.names])
        self.vids = np.array([int(model.joint(name).dofadr[0]) for name in self.names])
        self.aids = np.array([model.actuator(name).id for name in self.names])
        for aid in self.aids:
            if not np.allclose(model.actuator_gear[aid], [1, 0, 0, 0, 0, 0]):
                raise ValueError("Effort mapping requires unit-gear hinge actuators")
        self.site = model.site("gripperframe").id
        self.kinematics = mujoco.MjData(model)
        self.last_numeric = self.last_camera = -1
        self.update_id = 0
        self.clock_offset_ns = time.time_ns() - producer.clock.stamp()
        self.cameras = (
            CameraCapture(
                model,
                producer,
                {
                    "/camera/overhead": "top",
                    "/camera/wrist": "wrist_cam",
                },
            )
            if camera_hz
            else None
        )
        self.producer.json(
            "/recording/status",
            {
                "event": "capture_start",
                "payload": {
                    "numeric_hz_requested": telemetry_hz,
                    "camera_hz_requested": camera_hz,
                    "joint_mapping": [
                        {
                            "name": name,
                            "qpos_address": int(q),
                            "qvel_address": int(v),
                            "actuator_id": int(a),
                        }
                        for name, q, v, a in zip(
                            self.names, self.qids, self.vids, self.aids, strict=True
                        )
                    ],
                    "camera_timestamp_semantics": (
                        "shared snapshot time; render latency recorded separately"
                    ),
                    "camera_resolution": {"width": 320, "height": 240},
                    "source_wall_clock_offset_ns": self.clock_offset_ns,
                    "sequence_id_limit": (
                        "sequence_id identifies the executing recovery tool call; null outside tools"
                    ),
                },
            },
        )

    def command(self, data, sequence_id=None):
        self.update_id += 1
        self.producer.json(
            "/robot/joint_commands",
            {
                "names": self.names,
                "targets": data.ctrl[self.aids].tolist(),
                "mode": "position_servo",
                "units": "rad",
                "gripper_target_rad": float(data.ctrl[self.aids[-1]]),
                "powered": [
                    bool(self.model.actuator_gainprm[aid, 0]) for aid in self.aids
                ],
                "sequence_id": sequence_id,
                "control_update_id": self.update_id,
                "semantics": "applied MuJoCo ctrl at this time, before the next integration step",
            },
            sim_time=float(data.time),
        )

    def sample(self, data):
        numeric_tick = int((float(data.time) + 1e-9) * self.hz)
        if numeric_tick > self.last_numeric:
            if self.last_numeric >= 0 and numeric_tick > self.last_numeric + 1:
                self.producer.json(
                    "/recording/status",
                    {
                        "event": "numeric_sample_gap",
                        "payload": {
                            "missed_intervals": numeric_tick - self.last_numeric - 1,
                        },
                    },
                    sim_time=float(data.time),
                )
            self.last_numeric = numeric_tick
            stamp = self.producer.clock.stamp()
            offset = time.time_ns() - stamp
            if abs(offset - self.clock_offset_ns) > 50_000_000:
                self.producer.json(
                    "/recording/status",
                    {
                        "event": "wall_clock_offset_change",
                        "payload": {
                            "previous_offset_ns": self.clock_offset_ns,
                            "new_offset_ns": offset,
                        },
                    },
                    sim_time=float(data.time),
                )
                self.clock_offset_ns = offset
            self.producer.json(
                "/robot/joint_states",
                {
                    "names": self.names,
                    "position": data.qpos[self.qids].tolist(),
                    "velocity": data.qvel[self.vids].tolist(),
                    "effort": data.actuator_force[self.aids].tolist(),
                    "position_unit": "rad",
                    "velocity_unit": "rad/s",
                    "effort_unit": "N.m",
                    "effort_semantics": "simulated_actuator_force_with_unit_hinge_gear",
                },
                sim_time=float(data.time),
                timestamp_ns=stamp,
            )
            quat = np.empty(4)
            # Compute the pose at the current qpos without touching integration state.
            self.kinematics.qpos[:] = data.qpos
            mujoco.mj_kinematics(self.model, self.kinematics)
            mujoco.mju_mat2Quat(quat, self.kinematics.site_xmat[self.site])
            self.producer.json(
                "/robot/end_effector",
                {
                    "position_m": self.kinematics.site_xpos[self.site].tolist(),
                    "quaternion_wxyz": quat.tolist(),
                    "frame": "world",
                },
                sim_time=float(data.time),
                timestamp_ns=stamp,
            )
            self.producer.json(
                "/robot/gripper",
                {
                    "joint_name": self.names[-1],
                    "measured_rad": float(data.qpos[self.qids[-1]]),
                    "commanded_rad": float(data.ctrl[self.aids[-1]]),
                    "measured_velocity_rad_s": float(data.qvel[self.vids[-1]]),
                    "simulated_actuator_torque_nm": float(
                        data.actuator_force[self.aids[-1]]
                    ),
                },
                sim_time=float(data.time),
                timestamp_ns=stamp,
            )
            contacts = []
            for index, contact in enumerate(data.contact):
                force = np.empty(6)
                mujoco.mj_contactForce(self.model, data, index, force)
                contacts.append(
                    {
                        "geom1": self.model.geom(contact.geom1).name
                        or f"geom_{contact.geom1}",
                        "geom2": self.model.geom(contact.geom2).name
                        or f"geom_{contact.geom2}",
                        "distance_m": float(contact.dist),
                        "force_contact_frame": force.tolist(),
                    }
                )
            self.producer.json(
                "/sim/ground_truth",
                {
                    "objects": [
                        {
                            "name": name,
                            "position_m": self.kinematics.body(name).xpos.tolist(),
                            "quaternion_wxyz": self.kinematics.body(
                                name
                            ).xquat.tolist(),
                        }
                        for name in (
                            "red_cube",
                            "green_cube",
                            "blue_cube",
                            "yellow_cube",
                            "box",
                        )
                    ],
                    "contacts": contacts,
                    "actuator_names": self.names,
                    "ctrl": data.ctrl[self.aids].tolist(),
                    "actuator_force": data.actuator_force[self.aids].tolist(),
                    "qfrc_actuator": data.qfrc_actuator[self.vids].tolist(),
                    "privileged": True,
                },
                sim_time=float(data.time),
                timestamp_ns=stamp,
            )
        if self.cameras is not None:
            camera_tick = int((float(data.time) + 1e-9) * self.camera_hz)
            if camera_tick > self.last_camera:
                self.last_camera = camera_tick
                self.cameras.submit(data)

    def close(self):
        if self.cameras is not None:
            self.cameras.close()
