# ASPIRE runs in Alloy

See [executed checks, uploaded runs and remaining limits](ALLOY_VALIDATION.md).

Normal `python -m demo` / `run_demo.sh` runs record diagnostic MCAPs and upload
after simulation and rendering stop. Each UUID folder groups setup, failed
candidates, recovery, verification and replay tests into one run. Interrupted and
blocked runs are retained. A successful trajectory enters a LeRobot dataset only
after the finalized MCAP passes remote byte comparison, Alloy ingestion and an
indexed `/task/events` success check for that same attempt. The physical success
rule and trajectory integrity checks remain in the local simulator and exporter.
Train, validation and manual trajectories stay in separate datasets.

`scripts/record_saved_policy.py` also records and uploads each replay invocation,
including its new-state trials. It identifies the saved policy's original model
and response hash without making a new model API call. Its `--no-upload`,
`--telemetry-hz` and `--camera-hz` flags work the same way as the normal CLI.

## Run and configure

From `aspire_demo/` on Linux/WSL:

```bash
./run_demo.sh --manual --seed 7
# With a model connection configured:
./run_demo.sh --live --seed 7 --max-attempts 3
```

The launcher installs its existing dataset dependencies plus telemetry/upload
dependencies. Set `ALLOY_API_KEY` and `ALLOY_DATA_URL` in this directory's ignored
`.env` or in the shell. The Alloy fields were copied from the sibling project's
private configuration on this Windows checkout. Separate checkouts need their own
configuration. Nothing imports the sibling project at runtime.

A repository-root `.env` can also supply Alloy fields. The demo file overrides it,
and exported values override both. Model configuration uses its existing loader.
No credential is committed or uploaded. Add `--no-upload` for local-only work;
`--telemetry-hz 30 --camera-hz 5` changes rates, and `--camera-hz 0` disables periodic
images. Model-input images are still recorded when periodic cameras are disabled.

Programmatic `runner.run()` callers default to local-only unless they explicitly
provide `no_upload=False`; the normal CLI supplies this flag and uploads by default.

## Recorded data

| Topic | Data |
| --- | --- |
| `/robot/joint_states` | Six named positions (rad), velocities (rad/s), simulated effort (N.m), nominally 30 Hz |
| `/robot/joint_commands` | Applied absolute ctrl targets before integration, on changes and at 20 Hz while held; active tool call ID |
| `/robot/end_effector` | World-frame position and quaternion at sampled qpos |
| `/robot/gripper` | Actual and commanded position, velocity and simulated torque |
| `/camera/overhead`, `/camera/wrist` | Standard Foxglove protobuf JPEGs, 320×240, nominally 5 frames per simulated second |
| `/agent/tool_calls` | Arguments, results, errors, durations, before/after robot state and refused calls |
| `/agent/observations` | Model context, tool contract, image associations, returned code/diagnosis and available token usage |
| `/agent/model_inputs/image_NN` | Exact model-input PNG bytes as standard CompressedImage messages |
| `/task/events` | Phases, program, snapshot restores, attempt results and termination |
| `/sim/ground_truth` | Separate privileged object poses, contacts and actuator forces |
| `/recording/status` | Capture settings, clock changes, camera latency, drops and errors |

API keys, auth fields and private reasoning fields are redacted. Raw provider
responses and arbitrary local log files are not uploaded. Visible generated code
and diagnosis are retained, rather than hidden model reasoning.

Numeric/event channels have JSON schemas; images use Foxglove protobuf. A shared
monotonic clock mapped to Unix orders messages. Simulation time is separate, with
reset/restore markers for rewinds and seed changes. Observed sim-time rates are
unset across rewinds; requested rates and observed wall-time rates stay distinct.

The bounded camera queue holds 128 copied state snapshots to absorb accelerated
simulation bursts. Rendering uses a separate model/data copy. Disk writing also
uses a bounded worker queue. Overflow or errors explicitly mark capture incomplete.

## Files and retries

```text
runs/<episode_uuid>/recording.mcap
runs/<episode_uuid>/metadata.json
logs/<timestamp>/summary.json
logs/<timestamp>/telemetry-parts/
.uploads/<episode_uuid>.json
```

MCAPs are closed, decoded and validated before atomic rename from `.partial`. Only
the two finalized run files upload. Metadata includes attempts/replays, physical
outcomes, seed, model, source revision/hash, rates and completeness. Whole diagnostic
MCAPs are `training_eligible: false` because they mix setup, attempts and judging;
the verified LeRobot exports retain their existing training rules.

From the prepared environment:

```bash
.venv/bin/python -m telemetry.upload status
.venv/bin/python -m telemetry.upload flush
.venv/bin/python -m telemetry.upload upload runs/EPISODE_UUID
.venv/bin/python -m telemetry.upload verify runs/EPISODE_UUID
.venv/bin/python -m telemetry.upload admit logs/RUN_TIMESTAMP
```

On Windows use `.venv\Scripts\python`. Network failure retains local data and uses
bounded retries. `flush` skips uploaded, local-only and conflict entries; explicit
`upload` can send a local-only run. Resuming verifies remote SHA-256 and sends
missing files. Conflicts never overwrite data. Transfer status is independent of
physical success; inspect the `alloy` field in `summary.json`.

## Storage and Missions

Browse Storage → Data under `uploads/sdk-uploads/so101/aspire/<episode_uuid>/`.
In Organisation settings → Missions → Create missions from Storage, choose
**Upload folder** and the available **1 minute** settle interval. Each invocation
has a unique folder. The workspace needs Agent Platform plus Storage, with no
exclusion of this prefix. Processing may take longer than the settle interval.
No second upload or separate Mission API call occurs. Existing uploads are not
assumed to be backfilled.

`verify` checks actual Storage ingestion and decoded topic counts through this
account's SQL catalog. For a pending dataset it also reads the indexed
`attempt_result` and `run_end` events; the selected attempt must have completed
its program and passed the local physical verifier. `admit` resumes a pending
upload or ingestion check and exports only successful control trajectories without
rerunning MuJoCo or the model. `--no-upload` leaves datasets pending until an
explicit `admit` uploads the saved episode. The LeRobot provenance file records
the Alloy episode ID, file ID, storage key and source hashes. Upload, ingestion,
Mission creation and browser Replay are
separate checks. This API connection has no Mission table, so
`mission_verified: false` means unverified, not proof of absence.

The older VoLo CLI and `examples/alloy_storage.py` retain their existing entry
points. Automatic uploads and dataset admission here cover the standalone ASPIRE
demo, not legacy simulation entry points. Alloy stores the diagnostic episode;
the LeRobot dataset contains only the accepted trajectory.

References: [Alloy uploads](https://docs.usealloy.ai/docs/storage/sdk/uploads),
[automatic Missions](https://docs.usealloy.ai/docs/storage/overview).
