# Alloy integration validation — 5 December 2026

Host: Windows, Python 3.12.10, MuJoCo 3.3.7, Alloy SDK 0.1.5, native GLFW.
Branch: `feat/aspire-recovery-english`, based on `a8151f3`. Existing MuJoCo,
NumPy and Pillow pins were preserved. SHA-256-pinned asset contents are unchanged;
Git attributes now prevent Windows newline conversion from breaking those hashes.

## Checks

- The applicable ASPIRE suite passed: **69 passed, 1 skipped, 4 deselected**.
  A subsequently added saved-policy replay upload test passed separately, for
  **70 passing checks** overall. The skipped test needs the optional LeRobot SDK.
  Excluded checks require Linux EGL (three parameter cases) or the Linux subprocess
  recovery executor (one manual recovery test).
- Nine telemetry checks cover exact MuJoCo continuation with capture enabled,
  actual changing commands/joint states, camera decoding across snapshot restores,
  exact model-input PNGs and generated-output capture using an offline API fixture,
  redaction, interruption, bounded queue overflow, truncated recordings, upload
  interruption/resume/conflict, and no-upload behavior. They also verify that both
  normal runs and saved-policy replay uploads begin after simulator closure.
- Selected Ruff correctness/import checks (`E4,E7,E9,F,I`) and formatting passed.
- The normal CLI was exercised locally with upload disabled. It constructed and
  recorded the real missed-grasp scene, finalized successfully and reported the
  existing Windows executor limitation as a failed task. No model request occurred.
- Windows-specific path handling was corrected in two existing fixtures and in
  lossless trajectory image-hash keys. Generated policy files use UTF-8/LF so their
  saved bytes match the code hash. Integrity/eligibility checks remain enforced.

## Live Alloy checks

These two runs completed capture without gaps or writer errors and uploaded under
`uploads/sdk-uploads/so101/aspire/<episode_id>/`:

| Run | Episode | Joint states | Applied command records | Images per camera | Tool events |
| --- | --- | ---: | ---: | ---: | ---: |
| Successful manual recovery | `c47bb015-39d1-4296-8ad4-5517745350dd` | 546 | 363 | 92 | 32 |
| Intentional abort | `ea29b2e7-4d0d-4ae6-b019-b016705901b2` | 222 | 147 | 38 | 10 |

Both have `recording_complete: true` and retain their actual success/failure flags.
Uploads downloaded and SHA-256 verified both remote files. Alloy reported the
MCAPs ready; SQL counts for **every decoded topic** matched the local recordings.
File IDs are `63b9d5a082ff048b` and `4e1cef5eab1c0cab` respectively.

The validation invoked the checked-in human-authored manual recovery through the
in-process capability interpreter. It exercised real physics, perception, tool
logging, capture, finalization and upload. It was **not** a model-generated recovery
or a test of the Linux subprocess/resource-limit boundary. No paid API call was
made. Records are labeled `manual_primitive_validation`, with this limitation in
their metadata.

Two earlier runs exposed camera drops with a two-snapshot queue. Their uploaded
metadata correctly marks them incomplete. They remain diagnostic evidence; the
bounded queue was enlarged to 128 snapshots and both checks were repeated as the
complete runs above. Whole diagnostic sessions are never marked training eligible.

## Remaining limits

At the original Windows validation, WSL could not start because virtualization was
unavailable. The restart and first Linux LLM run below supersede that runtime
blocker. Saved-policy replay through the Linux executor remains unverified here.
Historical recovery evidence is described separately in `EVIDENCE.md`. The optional
LeRobot SDK round-trip was not repeated on Windows.

Mission creation and browser Replay playback remain unverified through this API
connection. The MCAPs contain standard image schemas and decoded image counts were
verified remotely; that does not establish browser playback. Organisation Mission
grouping controls automatic creation from Storage.

## First real LLM run after restarting Windows

The restart cleared the virtualization blocker. Ubuntu 24.04 was installed in WSL2,
with Python 3.12.3, OSMesa and the locked base/test dependencies. The simulation
runs as the unprivileged Linux user `so101`; its environment is
`/home/so101/.venvs/aspire`, separate from the Windows `.venv`. It uses this mounted
working tree and its private `.env`, without copying or printing credentials.
A Linux subprocess/RPC preflight completed successfully before the model request.

One genuine `gpt-5.2` request generated a recovery program from seed 7's actual
failed snapshot and both camera images. Provider usage: 1,843 prompt tokens,
602 completion tokens, 2,445 total. The unchanged generated program then executed
through the restricted Linux subprocess, with a 40-second wall-time limit,
20-tool-call limit and 6,000-step limit. It completed nine tool calls before the
wall-time limit stopped it. The cube had been lifted, but placement verification
failed. This is recorded as a failed candidate, not a successful recovery.

Episode: `de602f10-3c3b-4389-bad0-a13df3a0c726`. Recording completeness passed with
no issues: 402 joint-state messages, 267 applied command records, 68 frames per
camera, the two exact model-input PNGs, generated code/diagnosis and tool events.
Setup tool events are included separately by phase. The wall duration was 73.79
seconds, including generation and capture finalization. No additional model call,
skill promotion, held-out replay or LeRobot export occurred in this quick run.

Both finalized files uploaded and passed remote SHA-256 verification under
`uploads/sdk-uploads/so101/aspire/de602f10-3c3b-4389-bad0-a13df3a0c726/`.
Ingestion subsequently became ready (file ID `6fbb273ca363dbc6`); SQL counts for
every decoded topic matched the local recording, including agent events, both
camera streams and the exact model-input PNGs. Mission creation and browser Replay
remain unverified.
Local evidence is in `logs/quick-live/20261205T050247164435Z/` and `runs/<episode>/`.
The single-candidate launcher is retained at `logs/quick_llm_run.py` (ignored).
