# VLA control through the generic SO-101 interface

`run-arm` now sends physical commands exclusively through the separately installed
`so101-hardware/so101_interface` package. The interface owns connection, calibration
checks, arming, velocity/tracking limits, watchdog, action records and torque cleanup.
This repository owns camera/joint mapping, the VLA client and the bounded policy loop.
It never calls `SOFollower.connect()`, configures motors or writes to the serial bus.
The MuJoCo clients retain their existing default behavior.

```text
SO101Robot.get_observation() -> physical calibration/camera mapping
  -> checkpoint processor + remote VLA -> physical absolute joint targets
  -> SO101Robot.send_action(..., timestamp=observation_time)
  -> rate-limited, quantized setpoints + subsequent measured feedback
```

## Install on the arm laptop

Use native Windows Python 3.12 for the COM port and cameras. From this repository,
with `so101-hardware` beside it, install both editable packages in the same environment:

```powershell
# Activate the existing so101-hardware environment, or a new Python 3.12 venv.
..\so101-hardware\.venv\Scripts\Activate.ps1
python -m pip install -e ../so101-hardware -e ".[hardware,dev]"
```

The local hardware package is required explicitly; it is not vendored here or
downloaded from an assumed public repository. The `hardware` extra adds the
LeRobot 0.7.0 remote transport. No simulation dependencies are needed for `run-arm`.

## Readiness and mapping

Run the read-only check first. It does not connect a VLA, enable torque or send targets:

```powershell
python -m so101_recovery.volo run-arm --hardware-config ../so101-hardware/config/robot.json --check-only
```

This reports measured positions, configured limits/camera names, robot ID and the
SHA-256 of the actual calibration file checked by the interface. The report's
`inside_limits` flag must be true before a movement session can proceed.

Copy [the mapping template](../config/hardware-policy.example.json) to an ignored
local file, for example `outputs/hardware-policy.json`. It intentionally starts
with `validated: false`. Review the physical joint coordinates against the exact
checkpoint's training coordinates; identity coefficients are placeholders, not a
claim that a physical encoder midpoint matches the simulator's joint zero.

`physical_to_policy_signs` and `physical_to_policy_offsets` have six entries in
the listed joint order. They map physical LeRobot values into the modern policy
frame: `policy_modern = physical * signs + offsets`. The first five offsets are
degrees; the last is gripper percentage points. Signs must be +1 or -1. The
inverse is applied to returned actions. This is separate from the existing
checkpoint unit profile, which then applies its dataset-specific sign/offset
transform. Neither path feeds simulator radians to the physical interface or
silently clips a physical gripper target.

Bind the mapping to `robot_id`, `calibration_sha256`, the exact served
`artifact_identity`, and its `unit_profile`. Supply `validated: true` only after
reviewing those coordinates and the physical camera roles. Models needing a
different scale or a nonlinear transform require an explicit adapter; changing
sign/offset placeholders cannot express arbitrary normalization.

Configure the actual cameras in `so101-hardware/config/robot.json`, using its
camera discovery/preview tools to identify each feed. The default hardware config
has no cameras. Mapping keys `overhead` and `wrist` select distinct configured
camera names, whose RGB uint8 images must each be 640x480. They become the existing
server's `camera_0` (overhead) and `camera_1` (wrist). Frames are not resized or
reassigned by guessing device indices. Camera viewpoint/domain compatibility
with the trained model still needs physical validation.

## Bounded physical run

After configuration and review, run interactively with the correct server values:

```powershell
$env:VOLO_VLA_ENDPOINT = "tcp/<policy-host>:7447"
python -m so101_recovery.volo run-arm `
  --hardware-config ../so101-hardware/config/robot.json `
  --policy-map outputs/hardware-policy.json `
  --vla groot --deployment groot `
  --instruction "pick up the red block" --duration 10
```

GR00T uses the pinned artifact and unit profile from the mapping. `--vla smolvla`
and `--vla pi05` also require their existing frozen `--model-contract` receipt;
they preserve its artifact, horizon and profile checks. Spatial SmolVLA is rejected
on hardware because its simulator camera feature transform has not been validated
for this physical view. The admitted model rate must equal the hardware control
rate (currently these model deployments advertise 30 Hz).

The program validates calibration and the current pose, loads/resets the policy,
and performs a **read-only inference warmup**. It checks the entire returned chunk
against the hardware limits and measures end-to-end warmup latency. It then asks
for the interface's existing `MOVE <robot_id>` confirmation. The warmup actions
are discarded; fresh observations are acquired after arming.

Inference runs on a single worker that never touches the robot. While waiting,
the control thread explicitly holds the last **sent** setpoint. Inference must
finish within `--max-action-age` (default 0.5 seconds, bounded by the hardware
timeout). Every model action retains its observation acquisition timestamp;
queued targets never get a fresh timestamp. An expired chunk tail is discarded
and a new observation is requested. A stale response, invalid chunk, camera/read
failure, logging failure or lost motion permission stops the session. A stalled
control thread still triggers the interface's independent command watchdog.

The physical rate limiter can send a smaller setpoint than requested. The policy
gets subsequent measured positions, not an invented successful arrival. Chunk
samples are consumed at the admitted rate; this does not promise full arrival at
each predicted target. Slow models that fail warmup/freshness cannot run with this
interface's current timeout; the adapter does not widen limits or renew stale
model commands to hide latency.

Ctrl+C stops the session. On Windows, Space, Q and Escape also stop while its
terminal has focus. The duration limit is at most 300 seconds. Every exit stops
owned torque before policy cleanup; torque-off can let the arm drop. Keep the
physical cutoff accessible as described by the hardware package. Its software
watchdog cannot protect against host/process failure or a broken power/USB link.

## Records and scope

`outputs/volo/hardware/<unique-run>/policy.jsonl` records each request's physical
joint state, decoded physical policy chunks, discarded tails, holds, requested
targets and returned sent setpoints. `metadata.json` records policy identity,
mapping, warmup, termination and errors. The interface separately retains its
existing `pending`/`sent`/`failed_or_unknown` action log with exact raw targets
and measured-before feedback. No hidden model reasoning is requested or recorded.

These files do not yet include a physical camera MCAP, automatic Alloy upload,
VLM success verification, LeRobot export or an automatic recovery handoff.
`task_success` remains unknown. This command replaces the old unvalidated physical
VoLo/MCP path: a separate MCP server must not claim the same serial port. Future
recovery should share this owned interface session. The simulated VoLo monitor,
rescue, recording and Alloy commands continue to use their existing path.

## Executed verification

Offline tests cover mapping/inverse units, checkpoint/calibration binding,
camera roles, the actual native policy wire format, stale/invalid responses,
async holds, requested versus sent targets, logging faults and stop cleanup.
An additional test runs the installed `SO101Robot` implementation with fake
serial I/O, checking its locked state, rate limit and exact action records.
The listed integration/regression command passed 42 tests; the hardware package's
separate suite passed all 60 tests. Selected correctness lint, formatting and
Python compilation checks also passed.

```powershell
python -m pytest tests/test_hardware.py tests/test_learned_client.py tests/test_smolvla_wire_state.py tests/test_volo.py -q
python -m unittest discover -s ../so101-hardware/tests -q
```

No physical motion or live VLA inference was run during this integration. The
arm's current physical readiness, camera roles, coordinate mapping, endpoint
latency and resulting task performance remain to be established by the operator.
