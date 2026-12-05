# SO-101: recovery from a failed state

A local Python/MuJoCo demo inspired by [ASPIRE](https://github.com/NVlabs/ASPIRE): observe a failure, generate a program with an LLM, execute it, verify the physical outcome, revise from **the same failed-state snapshot**, and save only verified solutions.

**Delivery status:** simulation and real LLM execution have been verified. `gpt-6.2-astra` generated a program that recovered the failed seed-7 snapshot on its first attempt. A skill was saved after physical success, and the unchanged program passed three new failed states (seeds 8, 9 and 10). No program revision was needed; revision after a physical failure of an LLM candidate remains unverified in a real run. See [EVIDENCE.md](EVIDENCE.md) for results and limitations. Generated skills and logs from those runs are local artifacts; this checkout starts with an empty skill library.

## Flowchart: inputs, agents, tools and outputs

This diagram describes **the ASPIRE-inspired flow implemented in this demo**. It uses **one LLM agent**, configured through `LLM_MODEL` and tested here with `gpt-6.2-astra`. The same agent generates the initial program and, after a failure, analyzes evidence and proposes a correction. The harness, executor, perception, verifier and library are Python components rather than additional LLM agents.

```mermaid
flowchart TD
    INPUT["User input<br/>Task + failure description + seed<br/>--scenario missed_grasp or --snapshot"]
    FAILED["Create or load the physical failed state<br/>Arm, gripper and objects in their post-failure poses<br/>Save snapshot + top and wrist images"]
    CONTEXT["Harness: prepare LLM context<br/>Task, failure, attempted action, images and joint state<br/>Tool contract + relevant skills"]
    LIBRARY[("skills_library/<br/>Verified strategies")]
    AGENT[["One LLM agent through the API<br/>Generate or revise the recovery program"]]
    POLICY["LLM output: diagnosis + code<br/>generated_policy.py + diagnosis.txt + changes.diff"]
    RESTORE["Restore THE SAME failed-state snapshot<br/>Check its fingerprint matches<br/>Also before the first candidate"]
    EXEC["Restricted program executor<br/>AST interpreter without exec or eval<br/>Time, step and tool-call limits"]
    TOOLS["Only tools available to the program<br/>observe · localize_object<br/>move_to_pose · set_gripper<br/>get_robot_state"]
    SIM["MuJoCo + SO-101<br/>RGB-D, IK and interpolated trajectories<br/>Contact-and-friction grasping"]
    VERIFY{"Completed without error and passed<br/>verify_task_success?<br/>Red cube inside, released and stable"}
    RETRY{"Attempts remaining?"}
    FEEDBACK["Feedback to the same LLM<br/>Previous code + images + trace<br/>Errors and physical outcome"]
    STOP["Stop without a successful skill<br/>Keep attempts and failure reason"]
    GROUND{"Does the program use cube<br/>and box localization<br/>to calculate movement targets?"}
    REJECT["Physical success, promotion rejected<br/>Keep evidence without creating a skill"]
    SAVE["Save verified skill<br/>skill.md + policy.py + validation.json"]
    REPLAY["Replay the unchanged program<br/>on at least 3 new failed states<br/>Localize again without modifying the code"]
    VALIDATION["Update validation.json<br/>Successes, failures and validity limits<br/>Original snapshot separate from new states"]
    LOGS[("logs/<br/>Snapshots, code, JSON traces<br/>Images, results and GIFs")]
    RECORD["Control-rate recorder<br/>20 Hz pre-action RGB + joint state<br/>Actual held commands, timestamps and hashes"]
    TRAIN["Official LeRobot v3 writer + reader check<br/>Verified LLM episode in train/<br/>Parquet, lossless images, tasks and statistics"]
    HELDOUT["Separate validation/ dataset<br/>Successful new-state replays<br/>Excluded from automatic training export"]
    LIVE["Optional --live view<br/>MuJoCo 3D + cameras + streamed code<br/>Active line and results"]

    INPUT --> FAILED --> CONTEXT --> AGENT --> POLICY --> RESTORE --> EXEC
    LIBRARY -. "retrieve strategies" .-> CONTEXT
    EXEC --> TOOLS --> SIM --> VERIFY
    VERIFY -->|No| RETRY
    RETRY -->|Yes| FEEDBACK --> AGENT
    RETRY -->|No| STOP
    VERIFY -->|Yes| GROUND
    GROUND -->|No| REJECT
    GROUND -->|Yes| SAVE --> REPLAY --> VALIDATION
    SAVE -. "available to future runs" .-> LIBRARY
    FAILED -. "original snapshot" .-> LOGS
    EXEC -. "arguments, states, responses and errors" .-> LOGS
    VERIFY -. "physical outcome and images" .-> LOGS
    AGENT -. "API output" .-> LIVE
    SIM -. "movement and cameras" .-> LIVE
    EXEC -. "before each control action" .-> RECORD
    SAVE --> TRAIN
    REPLAY --> HELDOUT
    RECORD -. "verified source transitions" .-> TRAIN
    RECORD -. "verified replay transitions" .-> HELDOUT
```

### Inputs

- **The harness receives** `--task`, `--failure`, a seed, and a scenario or snapshot. The scenario creates a verifiable physical failure; the failure description provides context. The simulator retains the full snapshot to restore the arm and objects exactly.
- **The LLM receives** the task, observed failure, attempted action, top/wrist images, joint positions/velocities/commands, seed, snapshot fingerprint, tool contract and up to three relevant skills. After a failed attempt it also receives its previous code, trace, images and physical outcome.
- **The API key** configures the parent-process client. It is excluded from the prompt and unavailable to generated programs. Ground-truth object positions are reserved for evaluation; the program must use RGB-D perception.

### Tools the program can call

- `observe(cameras=["top", "wrist"])`: requests current camera observations; the harness records images and the tool returns metadata.
- `localize_object(prompt)`: localizes the red cube or green box using a color mask and depth; returns estimated position in the robot base frame, yaw and calibration.
- `move_to_pose(xyz, yaw_deg=0)`: solves damped IK and executes a trajectory within joint limits; returns the target, reached pose and tracking errors.
- `set_gripper(opening)`: opens or closes the gripper, with `1.0` open and `0.0` closed; grasping depends on contact and friction physics.
- `get_robot_state()`: returns joint positions, velocities, commands, gripper opening, end-effector pose and simulated time.

`reset`, snapshot restoration and `verify_task_success()` belong to the harness and environment. **The agent cannot call them.** The verifier checks the physical outcome over 160 steps; success is determined by this check.

### Outputs

Every attempt retains the program, diagnosis, diff and trace with images before and after tool calls, including failed attempts. Only a successful physical recovery with perception-based movements can become a skill. Its `policy.py` localizes objects again on future runs; `validation.json` separates original success from new-state replays. Passing those trials does not establish generalization to arbitrary scenes. `--manual` uses a separate human-authored program and does not generate an LLM skill.

## Watch the agent and MuJoCo live

Normal demo runs record MCAP telemetry and upload it to Alloy after simulation ends, including failed/interrupted attempts. Configure `ALLOY_API_KEY` and `ALLOY_DATA_URL` in this directory's private `.env`. Add `--no-upload` for local recording only. See [Alloy data, Missions and retries](ALLOY.md).

```bash
./run_demo.sh --live --seed 7 --max-attempts 3
```

This opens the **native MuJoCo 3D viewer** and a local panel showing top/wrist cameras, Python code streamed from the API, the generated diagnosis, the currently executing line and tool calls. The failed state remains visible while the model generates its program. The panel displays actual model output tokens as they arrive.

Movement plays at 1× speed. Use `--speed 0.5` for slower playback or `--speed 2` for faster playback. The same physical state feeds cameras, traces and verification. The 3D viewer receives an independent copy: rotating, zooming or manipulating its controls does not change evaluation. Windows stay open after completion; use **Close windows** in the panel. **Stop execution** requests cancellation and preserves logs. During an API request, cancellation is processed when the next chunk arrives or the network wait ends.

A local graphical session and Tkinter are required; both were checked on the development machine. Cameras continue to use EGL, while the native viewer opens its own window. Without `--live`, the demo uses terminal output and logs. Add `--manual` to watch the primitives without LLM calls:

```bash
./run_demo.sh --live --manual --seed 7
```

Live mode saves `llm_stream_partial.json.txt` alongside the complete API response. An incomplete stream is never executed as a program. Time budgets include playback at the selected speed; for a longer policy at reduced speed, increase `--timeout` within CLI limits.

## One-command local functional test

From this directory, with Python 3.12+ and either `uv` or `python3-venv` available:

```bash
./run_demo.sh --manual --seed 7 --test-seeds 8 9 10
```

The script prepares `.venv`, installs pinned dependencies, verifies assets and runs the demo. EGL works on the development machine. Subsequent runs use local assets and require no perception-model downloads or CUDA Toolkit. The launcher also installs the pinned LeRobot dataset extra, using CPU PyTorch on Linux x86-64; no VLA weights are downloaded. Initial package installation requires internet access. With `uv`, installation uses `uv.lock`; the pip fallback pins direct dependencies through `requirements.txt`.

Output includes the evidence directory and `status: manual_verified` when manual recovery passes verification. `aspire_success` remains `false` in manual mode.

## Startup and rendering

The CLI configures `MUJOCO_GL=egl` **before** importing MuJoCo. Terminal output reports the actual selected backend (`mujoco.egl`), compilation/camera initialization phases and each seed's physical result. Import ordering was corrected because it could previously select GLFW even when the environment variable already showed `egl`.

To set the backend explicitly:

```bash
MUJOCO_GL=egl ./run_demo.sh --manual --seed 7 --test-seeds 8 9 10
```

The script uses its own interpreter; activation with `source` is unnecessary. Ctrl+C saves `status: interrupted` and exits with code 130. Cleanup also handles a partially initialized MuJoCo 3.3.7 renderer to avoid the secondary `_mjr_context` error.

## Run with a real LLM

Copy [.env.example](.env.example) to `.env` in this directory, then edit **`.env`**:

```bash
cp -n .env.example .env
```

```dotenv
OPENAI_API_KEY=paste_your_real_key_here
LLM_MODEL=gpt-5.2
OPENAI_BASE_URL=https://api.openai.com/v1
```

`OPENAI_API_KEY` follows the [official OpenAI setup](https://developers.openai.com/api/docs/quickstart). The example model, [GPT-5.2](https://developers.openai.com/api/docs/models/gpt-5.2), supports images and Chat Completions. Set `LLM_MODEL` to a compatible model your account can access. The real runs recorded here used `gpt-6.2-astra`; the example model was not tested with this account.

Both `./run_demo.sh` and `python -m demo` automatically load this directory's `.env`. There is no need to run `source .env` or export the key. Existing exported variables override `.env`; `--model` and `--base-url` override both. The file is parsed as data, without command execution or variable expansion. `.env` and its local variants are ignored by Git; `.env.example` contains example settings and a blank key. `scripts/doctor.py` also loads `.env` and reports only whether a key is present.

For another compatible provider, change `OPENAI_BASE_URL` to its HTTPS endpoint ending in `/v1`. `LLM_API_KEY` is also supported. Run **without `--manual`** to use the LLM:

```bash
./run_demo.sh \
  --task "Put the red cube in the box" \
  --failure "The gripper closed above the cube and missed it" \
  --scenario missed_grasp --seed 7 --max-attempts 3
```

You can also pass `--model` and `--base-url`. The API must accept Chat Completions with `image_url`, `response_format: json_object` and `max_completion_tokens`. The adapter follows the [official Chat Completions contract](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create). Other providers have not been tested in real runs. Provider calls may incur charges on your account.

For HTTP 404 with `model_not_found`, check the exact model identifier. The local run using `gpt-6.2` failed; authenticated model discovery confirmed access to `gpt-6.2-astra`, which then worked. The provider's structured error is saved without the key in `attempt_XX/llm_api_error.json`. The demo does not switch models automatically.

After activating the environment (`source .venv/bin/activate`), this command also works:

```bash
python -m demo \
  --task "Put the red cube in the box" \
  --failure "The gripper closed above the cube and missed it" \
  --scenario missed_grasp --seed 7 --max-attempts 3
```

Without credentials, the demo first creates and saves the physical failure, then exits with code **2**, `llm_configuration_blocked` and an explicit message. No fallback policy substitutes for LLM generation. If the first candidate works, no revision is invented. If it fails, the code, traces, physical outcome and images are sent back to the model for diagnosis and correction.

## Load the same saved failure

```bash
python -m demo \
  --task "Put the red cube in the box" \
  --failure "The previous grasp missed" \
  --snapshot logs/<run>/failed_state --max-attempts 3
```

Add `--manual` to test the primitives separately on that snapshot. Loading preserves its seed; `--seed` only constructs a new scenario. The original snapshot is copied into the new evidence directory without calling `reset`.

## What constitutes a failure and a recovery

`--scenario missed_grasp` calls reset **only to construct the scenario**, places objects using a seed, physically moves the arm over the cube and closes the gripper at a height of 7.5 cm. It confirms the cube remains on the table, moved less than 2 mm, the gripper is closed and its position is more than 3.5 cm above the cube's top face. `--failure` supplies context rather than changing physics.

The following are saved at that point:

- `model.mjb`: complete model, including objects, cameras, parameters and geometry.
- `state.npz`: `mjSTATE_INTEGRATION`, including time, qpos, qvel, actuators, warmstart, controls, applied forces, mocap and other integration state available in the model.
- `metadata.json`: version, revision, SHA-256 fingerprints, RNG state, seed, task, UTC timestamp, joint positions/velocities/commands, attempted action and observed failure.
- `top.png` and `wrist.png`: current images captured without moving the arm.

The first candidate and every correction load **that same model and state**. `attempt_XX/start.json` compares the restored fingerprint against the original. Restoration is never replaced with a reset. A test checks exact equality of the state vector, images and a 50-step continuation, including nonzero velocities. Derived transforms are updated after integration while preserving solver state.

## Tools and physics

The program receives only `observe`, `localize_object`, `move_to_pose`, `set_gripper` and `get_robot_state`. The complete contract is in `tools/primitives.py`.

- Localization uses connected components from a color mask and rendered metric depth. It computes K from FOV/resolution and transforms points using the **current** camera and base poses. It uses `top`, with `wrist_cam` for a cube occluded by the arm. Antialiased boundaries that may carry the occluding surface's depth are excluded. The known cube size is 3 cm. Ground-truth object positions are unavailable to the program and LLM; they are used to construct/check the scenario, verify outcomes and test the detector.
- IK uses Jacobian-based damped least squares, five joints and official joint limits. The approach axis points downward; yaw defines the closing axis. Unreachable targets are rejected. The demo uses an 8 cm transit height: higher vertical poses can exceed SO-101 reach.
- Joint commands follow a smooth interpolated profile through MuJoCo actuators. IK residuals, poor tracking and table penetration are recorded. Grasping uses contact and friction, without directly changing qpos, welds, adhesion, teleportation or attachments.
- The verifier checks only the **red cube**. All eight corners must be inside the box (0.5 mm lateral tolerance), the gripper open, grasp contact absent and velocities low for **160 steps / 0.8 s**. A different-colored cube, a red cube on the table or a closed gripper cannot satisfy the task.

The initial distribution is deliberately small: red cube around `(0.22, -0.055)` m with ±1.2 cm XY variation and ±0.15 rad yaw; box near `(0.20, 0.12)` m. The other three pieces remain present. Estimated grasp orientation is yaw=0; broad rotations, complete occlusion and arbitrary scenes are unsupported. Interpolation is not a general collision planner. Hardware validation has not been performed.

## Restricted execution

`generated_policy.py` uses a **Python subset**, interpreted through an AST without `eval`, `exec` or compilation of generated code. Assignments, literals, indexing, simple arithmetic, conditions and bounded loops are supported. Imports, attributes, function definitions, `while`, exceptions, files, sockets and access to internal objects are prohibited. External calls are limited to the five tools; `range`, `min`, `max`, `abs`, `len` and `round` are bounded local operations.

The interpreter runs in a separate process with a credential-free environment, temporary directory, memory/CPU/process limits and JSON communication over stdin/stdout. The key remains in the parent process that calls the API. The parent limits elapsed time, simulation steps and tool calls. Defaults are **90 s, 18,000 steps and 60 calls per candidate**, plus verification steps. Adjust these with `--timeout`, `--max-steps` and `--max-calls` within CLI ranges. This is a restricted-capability interpreter, not a guarantee of safe arbitrary Python execution.

## Logs and skill library

Every run creates `logs/<UTC timestamp>/` with the snapshot, failure-creation trace and `summary.json`.

For a real LLM candidate, `attempt_XX/` retains `llm_request.json`, `llm_response.json`, `generated_policy.py`, `diagnosis.txt`, `changes.diff`, `start.json`, `trace.json`, `result.json`, initial/final images and an execution GIF. Every call records arguments, response/error, joint state, target/reached pose and top/wrist views before and after execution. Manual mode uses `manual_attempt/manual_policy.py`. Failed attempts and development trials are retained. Protocol fixtures belong only to automated tests and are not evidence of real LLM execution.

Only error-free execution followed by physical success can create `skills_library/<skill>/`, containing `skill.md`, `policy.py` and `validation.json`. Promotion also requires cube and box observations to feed movement targets; calling perception and then replaying literal coordinates is rejected. Relevant saved skills are retrieved automatically on later runs.

After real success, the unchanged program is replayed on **at least three new failed states** with different seeds. Their successful demonstrations are exported to a separate validation dataset, excluded from the training dataset. Successes and failures are recorded in `skill_new_states/` and `validation.json`; the program is not tuned on those trials. A skill may work on its original snapshot and fail elsewhere, and this remains recorded. Manual new-state trials are identified separately and create no skills.

Generated logs and datasets are excluded from Git. This checkout ships no generated skills; real-run evidence references local historical artifacts, and future successful runs populate the library.

## LeRobot demonstrations for future VLA fine-tuning

Every normal CLI run records control-rate transitions, uploads the diagnostic MCAP to Alloy after simulation closes, verifies the indexed success events, and then exports successful trajectories through the official `LeRobotDataset` writer in **LeRobot v3.0** format. Files include Parquet data, lossless embedded RGB images, episode/task metadata and feature statistics. The exporter finalizes the writer, reopens the saved dataset and checks **every** decoded image, state, command, task and timestamp against the recording before publishing the local directory. This is a local dataset export; nothing is uploaded to the Hub.

```text
datasets/<run UTC timestamp>/
  train/       # Successful LLM recovery on its original failed snapshot
  validation/  # Successful unchanged-policy replays on new failed states
  manual/      # Manual runs only; never mixed into LLM training data
```

Use `--dataset-dir /path/to/datasets` to choose another output root. `summary.json` and the CLI output list the resulting datasets. If Alloy has not finished indexing, export remains `awaiting_alloy` and the CLI returns exit code 4. Retry without rerunning the model or simulation using `.venv/bin/python -m telemetry.upload admit logs/<run>`. A failed verification or export preserves physical results and raw transitions.

Each frame contains:

- `observation.images.top` and `observation.images.wrist`: synchronized RGB, 480×360, captured at the same pre-action simulator time.
- `observation.state`: six measured joint positions in simulator radians, ordered `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`.
- `action`: six absolute actuator joint targets in the same order and units, actually applied and held for 50 ms. They are not the sparse Cartesian goals passed to `move_to_pose`.
- Standard LeRobot `timestamp`, frame/episode indices and language task.

Primitive interpolation now runs at **20 Hz**, with ten 5 ms physics substeps per action. The recorder observes before integration, checks that the command stays constant through each period and saves original observation/action-end times. Camera rendering preserves simulator integration state. Failure creation, LLM waiting time and judge-only stability steps are excluded from demonstrations.

Only completed, physically successful, perception-based LLM recoveries enter `train/`. Failed attempts retain raw evidence but are excluded from the training export. Successful replay episodes remain in `validation/`; failed replays are not exported as successful demonstrations. Manual episodes have their own source label and `training_eligible: false`. The exporter rejects attempts to mix these splits.

Each dataset includes `meta/recovery_sources.json` with policy/source hashes, snapshot fingerprints, seed, joint units, action semantics, split, simulation provenance and the Alloy admission receipt. Individual raw attempts retain `trajectory/transitions.npz`, lossless camera PNGs and `trajectory/manifest.json`. Retry a pending export through the saved run request:

```bash
.venv/bin/python -m telemetry.upload admit logs/<run>
```

The output directory must be new; existing datasets are never overwritten. Load the result with the official reader:

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset(
    "local/so101-aspire-recovery",
    root="datasets/<run>/train",
    video_backend="pyav",
)
frame = dataset[0]
```

Historical endpoint-only traces cannot reconstruct intermediate controls or camera frames. To collect a **new simulation replay** of a previously successful LLM policy without another API call:

```bash
.venv/bin/python scripts/record_saved_policy.py \
  /path/to/old/logs/<run>/attempt_01 --test-seeds 8 9 10
```

This checks the policy against its saved API response, restores its failed snapshot, executes it again through the restricted interpreter, verifies physical success and exports newly recorded transitions. The metadata identifies this as a replay rather than the historical trajectory. Optional `--test-seeds` records new-state validation demonstrations separately, excluding the original seed.

The launcher installs the dataset extra automatically. For direct Python use, run `uv sync --frozen --extra test --extra dataset`, or install both `requirements.txt` and `requirements-dataset.txt` with pip. Only dataset code imports LeRobot; the simulator and generated program do not receive the SDK.

These are **simulation recovery demonstrations**, not evidence of successful VLA fine-tuning. Before training a particular checkpoint, match its camera keys, joint ordering, units, gripper calibration, action representation and control frequency. All six exported channels, including the gripper, are simulator radians; no checkpoint-specific conversion is implied. Keep the validation episodes out of training and evaluate on additional unseen states. See the official [LeRobot v3 format](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) and the [pinned writer implementation](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/datasets/lerobot_dataset.py).

## Verification and delivery evidence

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q
.venv/bin/python scripts/doctor.py
```

Pytest plugin autoload is disabled because the development machine's global environment exposes unrelated ROS plugins. This demo does not require ROS or its dependencies.

[EVIDENCE.md](EVIDENCE.md) records local results: OpenAI-generated programs, traces, physical verification, historical skill promotion and three new-state replays. The first candidate succeeded, so there is no real policy correction or revision diff to show. The first candidate's `diagnosis.txt` contains the LLM's initial analysis.

## Sources and licenses

The official [lerobot/so101-tabletop-mujoco scene](https://huggingface.co/lerobot/so101-tabletop-mujoco/tree/e68145d8bd793c27fa2c13e31369a616895c5acb) is preserved at revision `e68145d8bd793c27fa2c13e31369a616895c5acb`, including its SO-101 model, table, cubes, box and `top`/`wrist_cam` cameras. All 26 assets have individual hashes in `env/assets/manifest.json`. Scene, texture and model use Apache-2.0.

The model comes from MuJoCo Menagerie revision `0059d4335f8156206f63a35662313385f7ad6d74`, derived from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100), which also documents SO-101. Original licenses and notices are preserved alongside the assets and in [NOTICE](NOTICE).

The conceptual reference is [NVlabs/ASPIRE](https://github.com/NVlabs/ASPIRE/tree/fa00f0ef2bc1d91d594b9aa502c22133c9f538f7), revision `fa00f0ef2bc1d91d594b9aa502c22133c9f538f7`. This implementation adapts its observation, program generation, diagnosis and library pattern. It does not invoke the upstream harness or attribute this demo's manual results to ASPIRE. LeRobot is used only to write and validate datasets. VoLo, VLA execution and fine-tuning are outside this demo's scope. Alloy records diagnostic telemetry and uploads it after each run.
