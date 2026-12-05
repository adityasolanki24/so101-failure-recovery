# Antioch how-to: SO-101 scene and gate suite

Antioch runs Isaac Sim 6.0.1 on a cloud RTX Pro 6000 for us. This branch (`antioch-so101`) adds an Antioch
project in [`antioch/`](../antioch/) with:

- **`so101_scene_check`**: builds the Isaac SO-101 blocks scene (table, red/blue/green 2 cm blocks, bowl, overhead
  and wrist cameras), saves both camera images, and checks our numpy FK against the Isaac asset.
- **`so101_pick_place`**: the gate. One episode per fixed layout (`layout-0` .. `layout-9`; 7–9 are held out).
  Checks: *object in target region*, *no drop*, *within time limit*. Each episode records telemetry (Rerun), an
  overhead video, start/final PNGs of both cameras, `episode.npz` (t, state, action, block and tool position) and
  `result.json`.
- **`so101_arm_server`**: a free sim arm for VoLo and the robot agent (observe, step, telemetry, truth, reset,
  rescue skills, fault hooks).

The keys match the MuJoCo/LeRobot setup on `volo-so101`: `observation.state` float32[6] in rad (shoulder_pan,
shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper; URDF zero), `observation.images.overhead` and
`observation.images.wrist` uint8 480x640x3, and actions are 6-D absolute joint targets in rad, at 25 Hz control
with 150 Hz physics. Robot base at the origin, table top at z = 0, same overhead camera pose as MuJoCo.

## 1. Sign in (once per machine)

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). On Windows use PowerShell.

```powershell
cd antioch
uv sync
py scripts/setup_project.py        # writes antioch.yaml with a unique project id (gitignored; keep it)
uv run antioch auth login          # opens a browser device-code page: sign in yourself
uv run antioch auth switch         # pick the Alloy organisation (org_HnzN6KJUhcYpReO2)
uv run antioch whoami
```

`uv run antioch setup` is optional: it writes the SDK's agent skills and `.mcp.json` into this folder (both
gitignored). It does not touch global settings.

The account allows **one session at a time**. Antioch keeps an idle managed session for about 5 minutes after a
run and then retires it. A run from another project waits ("at its owner's session limit") until then.

## 2. Smoke test

The starter project (https://github.com/antioch-robotics/alloy-hackathon) has the stock checks:

```powershell
uv run antioch scenario run falling_cube --no-stream        # physics only, ~20 s
uv run antioch scenario run so101_model_check --no-stream   # loads the SO-101 asset, ~5 min first time
```

## 3. Scene check

From `antioch/`:

```powershell
uv run antioch scenario run so101_scene_check --no-stream
uv run antioch scenario download RUN_ID      # overhead.png, wrist.png, *_moved.png, scene.json
```

The run ID is printed at the end; `uv run antioch scenario list` lists recent runs.

## 4. Gate suite

```powershell
uv run antioch suite collect                                         # shows suites and cases, runs nothing
uv run antioch suite run gate10 --parallel 1 --run-name "scripted"   # 10 layouts, oracle policy
uv run antioch suite show SUITE_RUN_ID --json > gate.json
py scripts/gate_summary.py - < gate.json                             # X/10, seen and held out
```

`--parallel 1` because of the one-session limit. The suites in `antioch.example.yaml`:

| suite | policy | purpose |
|---|---|---|
| `scene` | — | scene check |
| `gate10` | `scripted` | oracle from ground truth: the upper reference; shows the checks can pass |
| `gate10_random` | `random` | random walk: lower reference, expect 0/10 |
| `gate10_relay` | `relay` | the VLA under test, through the relay below |
| `held_out` | `scripted` | layouts 7–9 only |

One layout: `uv run antioch scenario run so101_pick_place --cases layout-3 --set policy_endpoint=random`.

### Gating the VLA (relay mode)

An Antioch session cannot reach our tailnet (100.114.92.99:7447) and has no public address. Instead the sim
serves observations on the declared route `sim.arm` (port 56322), and a relay runs on a machine that can reach
both Antioch and the VLA server (any team laptop on the tailnet):

```powershell
# terminal 1: start the gate (it waits up to 10 min per case for the relay)
uv run antioch suite run gate10_relay --parallel 1 --run-name "praxis-ft-v3"
# terminal 2: tunnel the sim's port to this machine (rebind when each case starts a new run)
uv run antioch service ports --bind sim.arm=127.0.0.1:56322 --serve
# terminal 3: the relay, which calls the VLA and steps the sim
$env:VOLO_VLA_ENDPOINT = "tcp/100.114.92.99:7447"
$env:VOLO_VLA_DEPLOYMENT = "<deployment name from hack-vla-server>"
uv sync --extra relay
uv pip install -e ..
uv run --no-sync python -m so101_antioch.relay --loop
```

The relay's default policy is `so101_recovery.volo.backend:LeRobotRemoteVLA`. From the `antioch/` directory,
install the parent package in the relay environment with `uv pip install -e ..`, or pass
`--policy module:Class` for anything with `act(observation, instruction) -> (n, 6)`. `--units lerobot_deg`
converts state and actions for a checkpoint trained on real-arm LeRobot degrees (gripper 0–100). The sim is
paused between steps, so VLA latency does not change the result. A gate run never shows the policy ground
truth: `truth`, `reset`, `skill` and `fault` are refused.

## 5. The free sim arm (VoLo, robot agent)

```powershell
uv run antioch scenario run so101_arm_server --set max_seconds=3600 --detach
uv run antioch service ports --bind sim.arm=127.0.0.1:56322 --serve
```

```python
from so101_antioch import AntiochArm          # or so101_antioch.protocol.AntiochArm
arm = AntiochArm()                            # 127.0.0.1:56322
obs = arm.observation()                       # state + both images + task
arm.step_chunk(actions)                       # (n, 6) rad
arm.telemetry()                               # t, q, qd, cmd, load (zeros), aperture, cmd_aperture
arm.truth()                                   # object_pos, target_region, objects, tool_pos, per-block poses
arm.skill("pick", object="red_block"); arm.skill("place", target="bowl"); arm.skill("home"); arm.skill("release")
arm.fault("friction", object="red_block", scale=0.01)   # slip; scale=1 restores
arm.fault("force", object="red_block", force=[0, 2, 0], duration=0.05)
arm.reset(3)                                  # another fixed layout
```

## Files

| path | what |
|---|---|
| `antioch/sim/so101_tasks.py` | the three scenarios |
| `antioch/so101_antioch/isaac_scene.py` | Isaac scene (imports Isaac lazily, so collection works on a laptop) |
| `antioch/so101_antioch/layouts.py` | the 10 fixed layouts (layout 0 = MuJoCo default) |
| `antioch/so101_antioch/policies.py` | scripted / random policies, rescue skills, the episode scorer |
| `antioch/so101_antioch/kinematics.py` | numpy FK / top-down IK from the Menagerie SO-101 MJCF |
| `antioch/so101_antioch/protocol.py`, `server.py`, `relay.py` | wire protocol (JSON header + raw arrays, no pickle), server, relay |
| `antioch/tests/` | laptop tests: `uv run pytest` |

The SO-101 Isaac asset (`robots/so101-follower` v2) comes from the Antioch organisation's asset library at run
time; nothing is downloaded into the repo.
