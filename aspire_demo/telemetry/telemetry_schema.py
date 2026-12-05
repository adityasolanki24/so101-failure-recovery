"""Versioned, explicit schemas for deployable observations and privileged simulation data."""

NUMBER = {"type": "number"}
STRING = {"type": "string"}
NULL_STRING = {"type": ["string", "null"]}
VECTOR = {"type": "array", "items": NUMBER}
VECTOR3 = {**VECTOR, "minItems": 3, "maxItems": 3}
QUATERNION = {**VECTOR, "minItems": 4, "maxItems": 4}
NAMES = {"type": "array", "items": STRING}
COMMON = {
    "timestamp_ns": {"type": "integer", "minimum": 0},
    "elapsed_ns": {"type": "integer", "minimum": 0},
    "source": STRING,
    "source_sequence": {"type": "integer", "minimum": 0},
    "sim_time": {"type": ["number", "null"]},
}


def schema(name: str, fields: dict) -> dict:
    properties = {**COMMON, **fields}
    return {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": f"so101.telemetry.v1.{name}",
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


SCHEMAS = {
    "/robot/joint_states": schema(
        "JointStates",
        {
            "names": NAMES,
            "position": VECTOR,
            "velocity": VECTOR,
            "effort": VECTOR,
            "position_unit": {"const": "rad"},
            "velocity_unit": {"const": "rad/s"},
            "effort_unit": {"const": "N.m"},
            "effort_semantics": {
                "const": "simulated_actuator_force_with_unit_hinge_gear"
            },
        },
    ),
    "/robot/joint_commands": schema(
        "JointCommands",
        {
            "names": NAMES,
            "targets": VECTOR,
            "mode": {"const": "position_servo"},
            "units": {"const": "rad"},
            "gripper_target_rad": {"type": ["number", "null"]},
            "powered": {"type": "array", "items": {"type": "boolean"}},
            "sequence_id": NULL_STRING,
            "control_update_id": {"type": "integer"},
            "semantics": STRING,
        },
    ),
    "/robot/end_effector": schema(
        "EndEffector",
        {
            "position_m": VECTOR3,
            "quaternion_wxyz": QUATERNION,
            "frame": {"const": "world"},
        },
    ),
    "/robot/gripper": schema(
        "Gripper",
        {
            "joint_name": STRING,
            "measured_rad": NUMBER,
            "commanded_rad": NUMBER,
            "measured_velocity_rad_s": NUMBER,
            "simulated_actuator_torque_nm": NUMBER,
        },
    ),
    "/sim/ground_truth": schema(
        "GroundTruth",
        {
            "objects": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": STRING,
                        "position_m": VECTOR3,
                        "quaternion_wxyz": QUATERNION,
                    },
                    "required": ["name", "position_m", "quaternion_wxyz"],
                    "additionalProperties": False,
                },
            },
            "contacts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "geom1": STRING,
                        "geom2": STRING,
                        "distance_m": NUMBER,
                        "force_contact_frame": VECTOR,
                    },
                    "required": ["geom1", "geom2", "distance_m", "force_contact_frame"],
                    "additionalProperties": False,
                },
            },
            "actuator_names": NAMES,
            "ctrl": VECTOR,
            "actuator_force": VECTOR,
            "qfrc_actuator": VECTOR,
            "privileged": {"const": True},
        },
    ),
    "/agent/tool_calls": schema(
        "AgentEvent",
        {
            "event": STRING,
            "model_id": NULL_STRING,
            "call_id": NULL_STRING,
            "tool_name": NULL_STRING,
            "sequence_id": NULL_STRING,
            "payload": {"type": "object"},
        },
    ),
    "/task/events": schema(
        "TaskEvent", {"event": STRING, "payload": {"type": "object"}}
    ),
    "/agent/observations": schema(
        "AgentObservation",
        {
            "event": STRING,
            "model_id": NULL_STRING,
            "payload": {"type": "object"},
        },
    ),
    "/recording/status": schema(
        "RecordingStatus",
        {
            "event": STRING,
            "payload": {"type": "object"},
        },
    ),
}
