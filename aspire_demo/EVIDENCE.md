# Local evidence — December 5, 2026, Sydney

Recovery was verified with a **real LLM**, `gpt-6.2-astra`, from the original failed-state snapshot without a reset. The first generated program worked, a skill was saved, and the unchanged program passed three new failed states. Manual and initial evidence is followed below by real LLM validation.

Historical linked logs were local, ignored by Git and are not bundled with this branch. Some source folders are no longer present after the workspace move. The dataset-extension evidence below is available in the current checkout. Historical generated skill folders are no longer in the current library; future successful runs create new ones.

## Reproduced manual run

Executed command:

```bash
./run_demo.sh --manual --task 'Put the red cube in the box' \
  --failure 'The gripper closed above the cube and missed it' \
  --scenario missed_grasp --seed 7 --test-seeds 8 9 10
```

Main evidence: [summary.json](logs/20261205T031604804751Z/summary.json).

- Seed 7: manual recovery physically verified.
- New seeds 8, 9 and 10: all three manual recoveries verified. The same program localized objects again in each scene; see [manual_new_states/results.json](logs/20261205T031604804751Z/manual_new_states/results.json).
- All four results belong to the small distribution described in the README and do not establish generalization to other scenes.
- These manual tests report `aspire_success: false` and `skill: null`.

## Original physical failure

[Observed scenario](logs/20261205T031604804751Z/scenario.json), [snapshot metadata](logs/20261205T031604804751Z/failed_state/metadata.json), [top camera](logs/20261205T031604804751Z/failed_state/top.png), [wrist camera](logs/20261205T031604804751Z/failed_state/wrist.png).

The cube remains on the table, the gripper is closed and the arm stays in its failed-attempt pose. The arm occludes the overhead camera; the wrist camera can see the cube:

![Cube on the table after failure, seen from the wrist](logs/20261205T031604804751Z/failed_state/wrist.png)

## Manual recovery from that snapshot

[Executed manual program](logs/20261205T031604804751Z/manual_attempt/manual_policy.py), [12-call trace](logs/20261205T031604804751Z/manual_attempt/trace.json), [physical result](logs/20261205T031604804751Z/manual_attempt/result.json), [GIF](logs/20261205T031604804751Z/manual_attempt/attempt.gif).

The [start record](logs/20261205T031604804751Z/manual_attempt/start.json) confirms `exact_match: true` and `reset_called: false`. Snapshot and starting-state fingerprints match:

```text
e44dc4c06fa291e6867b351e8df522caed22d0a85f7cc7ad8a857a169cee2d02
```

The verifier reports `success: true`: the red cube was inside and released for all 160 verification steps, or 0.8 simulated seconds. Ground-truth positions in the result serve only as evaluation evidence, not program observations.

![Manual result: red cube inside the box](logs/20261205T031604804751Z/manual_attempt/final_top.png)

`--manual --snapshot` was also run on that snapshot: [origin record without reset](logs/snapshot_replay/20261205T031844967355Z/snapshot_origin.json) and [replay summary](logs/snapshot_replay/20261205T031844967355Z/summary.json). Physical verification passed again.

## Initial LLM configuration block, resolved

Running without `--manual` initially created the failed state and exited with code 2: [llm_configuration_blocked](logs/20261205T031300141942Z/summary.json). A fixed policy was not substituted for the agent.

A local key and the correct model identifier resolved the block. The real LLM program, trace and three new-state replays are linked below. A real revision following a candidate's physical failure remains unverified because the first candidate succeeded. `tests/test_llm.py` uses protocol fixtures; real-run evidence is recorded separately.

Failed development attempts remain in `logs/dev_manual/`: the first ended in `object_not_visible` because of overhead occlusion. The implementation author corrected perception during development; this was not LLM self-correction.

## Automated checks and environment

Before the dataset extension, the suite contained 56 passing tests covering exact restoration and deterministic continuation; the same snapshot for the first and second candidates without reset; detector error below 3 mm on initial and failed states across four seeds; unsupported task/target rejection; red-cube verification, release and stability; tampered snapshots; forbidden code; rejection of manual/failed policies and literal-coordinate promotion; configuration and credential handling; startup/import ordering; streaming, truncated-stream rejection and viewer-state isolation.

[logs/doctor.json](logs/doctor.json) records Python 3.12.14, MuJoCo 3.3.7, NumPy 2.2.6, Pillow 11.3.0, EGL and an RTX 3050 Laptop with 6 GB VRAM. Both cameras produce RGB at 480×360. Credentials are recorded only as present or absent.

Logs remain local and ignored by Git. This delivery does not push the branch to a remote.

## CLI startup correction

The import discrepancy was reproduced: `import harness.runner` showed `MUJOCO_GL=egl` while the selected context was `mujoco.glfw`. EGL is now configured before MuJoCo imports in both CLI and direct entry paths.

The complete command was repeated on seeds 7, 8, 9 and 10 using `mujoco.egl`: all four manual recoveries succeeded. Full simulation startup took 3.01 seconds in that run. See the [corrected-run summary](logs/20261205T032237351276Z/summary.json).

Fresh-process tests cover import ordering, explicit backend selection, interruption and cleanup during initialization.

## Real LLM execution and the 404 fix

The local configuration originally contained `LLM_MODEL=gpt-6.2`. OpenAI returned `model_not_found`. Authenticated `/v1/models` requests confirmed access to `gpt-6.2-astra`; only the model value in `.env` was corrected, preserving the key. The key was neither logged nor printed.

Executed command:

```bash
./run_demo.sh --snapshot logs/20261205T032717093268Z/failed_state \
  --failure 'The gripper closed above the cube and missed it' \
  --model gpt-6.2-astra --max-attempts 3
```

[Real-run summary](logs/20261205T032849867122Z/summary.json): `status: llm_verified`, `aspire_success: true`.

- [Snapshot origin without reset](logs/20261205T032849867122Z/snapshot_origin.json).
- [First OpenAI-generated program](logs/20261205T032849867122Z/attempt_01/generated_policy.py), [API response](logs/20261205T032849867122Z/attempt_01/llm_response.json) and [initial LLM analysis](logs/20261205T032849867122Z/attempt_01/diagnosis.txt).
- [Starting state](logs/20261205T032849867122Z/attempt_01/start.json): `exact_match: true`, `reset_called: false`; fingerprint `799b917daba5d9ad3450b94719438c8f747c12b83974f6cd8ff80c8c8c5213b8`.
- [Actual 12-call trace](logs/20261205T032849867122Z/attempt_01/trace.json), [physical result](logs/20261205T032849867122Z/attempt_01/result.json) and [attempt GIF](logs/20261205T032849867122Z/attempt_01/attempt.gif).
- The summary retains the path of the skill saved during this run. Its historical folder is no longer in the current library.
- [Unchanged-program replays](logs/20261205T032849867122Z/skill_new_states/results.json): seeds 8, 9 and 10 all achieved physical success.

No revision was required: candidate one worked. `changes.diff` adds the initial program rather than correcting an earlier candidate. The verifier required the red cube inside, an open gripper and stability over 160 steps / 0.8 s. These four successes apply only to the documented small distribution.

## Native viewer and live code

`--live` opens the native MuJoCo viewer and a Tk panel with cameras, streamed code, diagnosis and the interpreter's active line. The viewer receives a copy of the model/state; tests verify that manipulating this copy does not change the evaluated simulation's fingerprint.

The following real command was tested:

```bash
./run_demo.sh --live --seed 7 --max-attempts 3
```

[Summary with live_view=true](logs/20261205T033848846112Z/summary.json): `llm_verified`, physical success on the first candidate, and successful replays on seeds 8, 9 and 10. See the [real API response](logs/20261205T033848846112Z/attempt_01/llm_response.json) with `streamed: true`, [received text](logs/20261205T033848846112Z/attempt_01/llm_stream_partial.json.txt) and [generated program](logs/20261205T033848846112Z/attempt_01/generated_policy.py). The trace contains 16 candidate tool calls. Highlighted lines come from the AST executing those calls, not a prerecorded animation.

[Panel capture during grasping](logs/20261205T033848846112Z/live_panel.png) and [MuJoCo 3D capture during movement](logs/20261205T033848846112Z/mujoco_viewer.png) show actual desktop windows. The normal command leaves windows open after completion for inspection.

The manual desktop smoke test also opened the viewer and received camera frames: [report](logs/live_smoke_manual/report.json), [panel](logs/live_smoke_manual/panel.png). `smoke_live.py` closes its own windows after capture, while the normal `--live` command keeps them open.

The live-run summary records historical skill `red_cube_missed_grasp_20261205T033929417354_e5e6b0ad`. That folder is absent from the current library. This branch does not bundle generated skills or claim that they remain available for retrieval.

## Remaining validation

- Run a real LLM candidate that fails physically, then verify diagnosis, revision and recovery from the same original snapshot.
- Evaluate more held-out states and broader placement, rotation and occlusion distributions. Current results cover only seeds 7–10 within a narrow setup.
- Extend perception and collision planning before claiming general scene support.
- Validate on hardware before making physical-robot claims.

## English-language branch validation

After translation, the suite passed again from the isolated `aspire_demo/` checkout: **56 tests passed**. Ruff's selected correctness checks and formatting checks passed, and all 26 pinned asset hashes matched.

A fresh manual desktop smoke test opened the native viewer, received both camera views and achieved `manual_verified` with 12 tool calls. The English panel was visually inspected. Its local [report](logs/live_smoke_manual/report.json) and [panel capture](logs/live_smoke_manual/panel.png) are ignored runtime artifacts in the branch checkout. This check made no LLM API calls and does not validate the remaining real revision path.

## LeRobot v3 recovery demonstrations

The dataset extension records RGB from both cameras, measured joint positions and actual absolute actuator commands **before integration at 20 Hz**, holding each command through ten 5 ms physics steps. Source observation/action-end times, hashes, snapshot fingerprints and simulation units are preserved. The recorder excludes scenario construction, generation waits and verifier-only steps.

The official `lerobot==0.4.4` writer saves datasets with image-backed Parquet, tasks, episode metadata and statistics. The exporter calls `finalize()`, reopens the dataset and compares every decoded image, joint observation, action, task and timestamp against the raw recording. Unit tests also reopen the published directory after its atomic rename.

Verified local exports:

- [Automatic manual-export summary](logs/20261205T040831123962Z/summary.json): `manual_verified`, `dataset_status: exported`, one manual episode and 228 frames. This proves automatic CLI integration; the dataset is marked ineligible for LLM training.
- [Four-seed manual dataset metadata](datasets/manual-round-trip/meta/info.json): four physically verified episodes (seeds 7–10), 915 frames. These remain manual demonstrations.
- [Saved-LLM-policy replay](logs/policy_replays/20261205T040449016906Z/summary.json): restored the original failed snapshot, ran the unchanged 16-call policy successfully and exported one training episode with 342 frames. It reused the saved genuine LLM response and made **zero new API calls**. These are newly collected simulation transitions, not reconstructed historical camera frames.
- The policy was also replayed on seeds 8, 9 and 10 with the new control cadence; all passed physical verification. The [combined replay summary](logs/policy_replays/20261205T040948414662Z/summary.json) records one training episode (342 frames) and three validation episodes (1,047 frames). Their LeRobot export is kept separate from training, under `datasets/20261205T040948414662Z/validation/`. Both final dataset paths were reopened successfully after the checkout move.

The complete suite has **66 passing tests**, including a real official-SDK round trip, camera/source tamper rejection, command-hold enforcement, timestamp alignment, manual/training split rejection and unchanged simulator integration state during recording. Ruff checks and formatting pass.

The local checkout was moved to `so101-recovery` during validation. Its broken worktree link was replaced with a normal checkout of the published branch, preserving the working files. Raw recordings survived; the interrupted validation export was restarted from their new location. No reset or regenerated camera data was used to repair that export.

These datasets use simulator radians for every joint, including the gripper, and absolute joint targets at 20 Hz. They require checkpoint-specific calibration and feature mapping before VLA fine-tuning. They are recovery-state demonstrations within the narrow documented distribution; no VLA training or hardware validation is claimed. Generated datasets, raw recordings, local credentials and environments remain excluded from Git.
