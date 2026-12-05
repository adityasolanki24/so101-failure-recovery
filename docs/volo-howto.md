# VoLo on the SO-101: how to run it, read failures, push to Alloy

The team's runner lives in [src/so101_recovery/volo](../src/so101_recovery/volo/). Start in the repository root.

VoLo turns one instruction ("put the red block and the blue block in the bowl") into pick/place steps. It runs
each step with the VLA and watches it with a per-step failure monitor. When a step fails, it writes a failure
record and hands that step to the scripted agent (the robot MCP). Each episode is logged as an MCAP file plus a
metadata sidecar that Alloy can ingest. Episodes are approved for training by writing an approval file next to
them in Alloy.

```
instruction -> planner -> [step] -> VLA (SO101PolicyBackend.infer_batch) at 25 Hz
                                     |  StepWatch: robot-signal rules every tick
                                     v
                          camera check (VLM, before/after) -> classify -> ok? next step
                                                                   | no
                                     FailureRecord -> scripted agent redoes the step (monitored too)
after the last step: goal check on the instruction (a pass on every step plus a failed goal = wrong plan)
episode.mcap + metadata.json -> Alloy  ->  review  ->  so101/approved/<episode>/  ->  trainer
```

## 1. Try it in sim (no keys needed)

The MuJoCo simulator needs a working OpenGL backend. A Linux GPU worker can use EGL.
For the separate Isaac Sim project, see the [Antioch guide](antioch-howto.md).

```bash
git submodule update --init
python -m pip install -r requirements-sim.txt
export MUJOCO_GL=egl

# one episode, with the fake VLA failing on purpose (any class below, or none)
python -m so101_recovery.volo run-sim --fault dropped --seed 0 --push

# the whole confusion table: every class x 10 seeds, pushed to the local Alloy stand-in
python -m so101_recovery.volo eval --seeds 10 --seed0 100 --push
```

Episodes go to `outputs/volo/episodes/<run_id>/<episode_id>/`, which holds `episode.mcap`, `metadata.json` and
`local/`. `local/` has `failures.json` and the before/after JPEGs. With `ALLOY_API_KEY` unset, the "Alloy" store
is the local stand-in in `outputs/volo/alloy/`.

## 2. Run it on the arm

> Untested on hardware so far. Everything below runs in sim. The arm adapter (`backend.SO101Arm`), the cloud VLA
> client (`backend.LeRobotRemoteVLA`) and the robot MCP rescuer (`backend.MCPSkills`) are written against
> LeRobot 0.7.0 and the shapes in section 5, but nobody has run them on the real arm yet.

On the Windows laptop with the arm (PowerShell). You need Python 3.11–3.13 and git, and the laptop must be on
the tailnet so it can reach the VLA server.

```powershell
git clone --recurse-submodules https://github.com/adityasolanki24/so101-failure-recovery.git
cd so101-failure-recovery
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[arm]"
```

Find the arm's COM port in Device Manager under "Ports (COM & LPT)", or run `lerobot-find-port`. Then set the
env vars for this PowerShell window. Get the values from the VLA server setup and the team; never commit them.

```powershell
$env:SO101_PORT = "COM5"                                   # the follower arm's port
$env:VOLO_VLA_ENDPOINT = "tcp/<vla-server tailnet name>:7447"   # LeRobot remote inference (Zenoh)
$env:VOLO_VLA_DEPLOYMENT = "<deployment name>"
$env:OPENAI_API_KEY = "<key>"                              # the VLM camera check and goal check (and --llm-plan)
```

Run it:

```powershell
python -m so101_recovery.volo run-arm `
  --instruction "put the red block and the blue block in the bowl" `
  --objects red_block,blue_block,green_block `
  --mcp-cmd python --mcp-arg=-m --mcp-arg $env:ROBOT_MCP_MODULE
```

Episodes land in `outputs\volo\episodes\<run_id>\`. To push them to Alloy, see section 4.

On Linux, the same steps apply with `export` instead of `$env:` and `SO101_PORT=/dev/ttyACM0`.

On the arm, the camera check uses a VLM (`judge.VLMJudge`, model `VOLO_VLM_MODEL`, default gpt-4.1-mini). It
compares the before and after overhead frames and the after wrist frame. In sim, a ground-truth judge stands in
for it.

Thresholds to re-tune on the arm (`monitor.MonitorConfig`):
- `empty_aperture`: the gripper opening when it closes on nothing. Read it once with the gripper closed and
  empty, and add a margin.
- `collision_load` and `collision_err`: Present_Load on a gentle push into the table.
- `settle_ticks`: raise it if the gripper lags the command by more than 6 ticks (240 ms).

## 3. Read failures

```bash
python -m so101_recovery.volo failures                 # every record
python -m so101_recovery.volo failures --class dropped --run <run_id>
python -m so101_recovery.volo compare --run <run_id>   # agent vs VLA per step: success, time, joint path, load, jerk
```

Each record (`failures.py: FailureRecord`, and the `/volo/failure` topic in the MCAP) holds:

| field | meaning |
|---|---|
| `episode_ref` | `so101/episodes/<run_id>/<episode_id>` (the Alloy folder) |
| `step` | index, skill (pick/place/goal), object, target, instruction |
| `failure_class` | one of the classes below |
| `policy` | `vla`, `agent` or `planner` |
| `t` | seconds into the episode; the MCAP time of the failure |
| `reason` | one line, e.g. "gripper snapped fully closed mid-carry (opening 0.05)" |
| `route` | `retrain` (a policy problem; fix with data) or `code_fix` (plan or perception; fix the code or the calibration) |
| `evidence` | every rule that fired, the camera check's answer, joint/load values |
| `snapshot` | before/after frames: `/volo/snapshot` in the MCAP, JPEGs in `local/` |
| `rescue` | whether the scripted agent then finished the step |

Failure classes and how each is detected:

| class | how it is detected |
|---|---|
| `missed_grasp` | gripper commanded closed and settled at about the empty opening, or the camera sees it empty after the grasp |
| `dropped` | after a good grasp, the opening snaps to empty before the release command |
| `wrong_object` | camera: holding something other than the step's object |
| `missed_target` | camera: after release, the object is not in the target |
| `stuck` | no joint moves more than 0.02 rad in 5 s, or it oscillates in place, or the 25 s step timeout |
| `collision` | an arm servo stays near stall load, far from its target and not moving, for 8 ticks |
| `knocked` | camera: another object moved more than 1.5 cm during the step |
| `wrong_plan` | every step passed but the goal check on the instruction failed |
| `perception` | the VLA failed (missed grasp / missed target / wrong object), then the scripted agent failed the same way: suspect calibration or detection, not the policy |

If several classes fire, the first in this order wins: collision, stuck, dropped, missed_grasp, wrong_object,
missed_target, knocked. The others are kept in `evidence.fired`.

## 4. Push to Alloy and approve episodes for training

Keys, by env var name only (never commit values):
- `ALLOY_API_KEY`: create one in Alloy under Storage → Data → API keys.
- `ALLOY_DATA_URL`: e.g. `https://data.usealloy.ai`.
- The Alloy SDK needs Python 3.12: `pip install alloy-sdk`.

```bash
python -m so101_recovery.volo push outputs/volo/episodes/<run_id>        # every episode in a run
python -m so101_recovery.volo approve <episode_id> --reviewer aditya --reason "clean grasp, good demo"
python -m so101_recovery.volo reject  <episode_id> --reviewer aditya --reason "operator bumped the table"
python -m so101_recovery.volo approved                                    # what the trainer will read
```

Add `--local <folder>` to any command to use the stand-in even when the key is set.

**Layout in Alloy** (proposed to the training gate; confirm before relying on it; files land under `uploads/sdk-uploads/` in Alloy):

```
so101/episodes/<run_id>/<episode_id>/episode.mcap
so101/episodes/<run_id>/<episode_id>/metadata.json
so101/approved/<episode_id>/<decided_at>/approval_metadata.json
    {"schema": "volo.so101.approval.v1", "episode_id", "episode_ref", "decision": "approved" | "rejected",
     "reviewer", "reason", "decided_at": "20261205T031500123456Z"}
```

Alloy cannot overwrite or delete files, so each decision is a new file, and the latest `decided_at` per episode
wins. The trainer lists `so101/approved/`, keeps the episodes whose latest decision is `approved`, and reads them
from `episode_ref`.

**MCAP topics** (JSON encoding with JSON Schema; images use the Foxglove CompressedImage shape):
- `/so101/joint_states`: t, q, qd, cmd, load, aperture, cmd_aperture, policy, step.
- `/volo/step`, `/volo/step_summary`, `/volo/failure`.
- `/camera/overhead` and `/camera/wrist`: every 5th tick.
- `/volo/snapshot`.

`metadata.json` holds:
- `outcome` and `goal_ok`;
- `failure_classes` and `first_failure`;
- `plan`, `policy` and `backend`;
- `injected_fault` and `seed` (sim only).

**Alloy MCP for Claude.** The real server is `https://aus.usealloy.ai/mcp`, with OAuth sign-in in the browser:
`claude mcp add alloy --transport http https://aus.usealloy.ai/mcp`, then `/mcp` to sign in. Its tools are
`query_storage` (SQL) and `list_mesh_tables`. Example questions:
- "Which SO-101 episodes had a dropped failure today?" Claude runs SQL on `alloy.mesh.file_meta`
  (key `first_failure`).
- "Compare agent vs VLA step time." Claude runs SQL on `alloy.mesh.messages` where topic = `/volo/step_summary`.

Until someone signs in, a local stand-in has the same tool names plus VoLo helpers:

```bash
claude mcp add volo-alloy -- python -m so101_recovery.volo.alloy_mcp --root outputs/volo/alloy
```

## 5. Interface shapes (between the hackathon sessions)

Observation, one dict per control step: these keys are shared with the VLA server and the training set.

| key | shape | notes |
|---|---|---|
| `observation.state` | float32[6] | shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper |
| `observation.images.overhead` | uint8[H,W,3] RGB | |
| `observation.images.wrist` | uint8[H,W,3] RGB | |
| `task` | str | the current step's instruction, e.g. "pick up the red block" |

- Actions are float32[n, 6]: absolute joint targets in the same order and units as `observation.state`. On the
  real arm that means LeRobot so101_follower units, i.e. whatever the training dataset used. In MuJoCo it is
  radians.
- VoLo sends one instruction per step ("pick up the red block", then "place the red block in the bowl"), not the
  whole task. If the VLA was trained on whole-task prompts, change `make_steps` in `planner.py`.

`SO101PolicyBackend` implements VoLo's PolicyBackend protocol: `metadata`, `begin_episode(idx)`,
`infer_batch(obs, instruction, *, env_ids)`, which returns `{env_id: {"action": chunk}}`, `reset(*, env_id)`,
`goal_scope(...)` and `close()`. It wraps any object with `act(observation, instruction)`, which returns an
(n, 6) chunk.

The robot MCP (the robot agent) is used as the rescuer. Tool names are configurable in `MCPSkills(tools=...)`.
Each call blocks until its motion ends, and VoLo keeps reading telemetry meanwhile.

| tool | arguments |
|---|---|
| `home` | none |
| `release` | none |
| `pick` | `object`: str |
| `place` | `object`: str, `target`: str |

## 6. Sim results: the confusion table

See the [simulation evaluation](volo-sim-eval.md). It has 10 held-out seeds per class, with the injected class against the first
failure VoLo reported.

What the table measures: in sim, the camera check is a ground-truth judge, so the table tests the robot-signal
rules, the step and rescue logic, and the class decisions, not VLM accuracy. On the arm, the VLM's accuracy is
added on top of that.

## 7. Known gaps

- The physical arm, live VLA and coding-agent rescue still need a combined hardware test. Configure both real cameras for the arm adapter before attempting it; the current hardware CLI constructs the follower with an empty camera map.
- The separate [Antioch project](antioch-howto.md) provides an Isaac scene, arm server and relay. The VoLo CLI's `run-sim` command uses MuJoCo.
- The scripted rescue fails on dropped and missed_target blocks in sim: the re-pick loses the block (fix in
  progress).
- Recovery is a redo of the failed step by the scripted agent. There is no re-planning after `wrong_plan` or
  `knocked`: the episode just records the failure.
- The VLM judge has not been benchmarked; the sim uses ground truth for the camera check.
- Live Alloy storage and SQL reads have been checked against the team's workspace. The original simulated pick was uploaded with `examples/alloy_storage.py`. The VoLo multi-block approval and rescue workflow was exercised with the local store; live approval still needs a reviewed rescue.
