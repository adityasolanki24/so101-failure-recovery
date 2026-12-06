# Recovery agent

For the three-task pilot, the [Astra author](continual_author.py) receives the actual images at takeover and writes the ASPIRE program. The [task scorer](continual_tasks.py) verifies pick, place and push, and the [independent audit](audit_continual_rounds.py) checks the stored controls. [Recorded flowchart and scorecard](../docs/continual-run-tracker.md)

For the teacher-off experiments, start with the [continual-learning study](../docs/continual-learning.md). It links the word learner, RGB detector, native V6 follow-up and continuous replay of the original GR00T misses. The [public trace scorer](../examples/audit_released_picks.py) verifies the visual-student results with NumPy.

Leo and Aniela own the coding agent. VoLo calls its MCP server over standard input/output. The current adapter expects `pick(object)`, `place(object, target)`, `release()` and `home()`. A skill call returns after its motion ends. VoLo continues reading robot telemetry while the call runs. [Adapter](../src/so101_recovery/volo/backend.py) · [Runner](../src/so101_recovery/volo/runner.py)

Start with the missed grasp at step 122 in the [reference episode](../examples/recordings/offset-pick/). The MCAP contains evidence; reproduce the seeded trial to get a simulator you can control. The first integration target is to lift the block from the failed state without resetting the scene. Record the teacher's actual commands, joint states, synchronized camera frames and a lift verdict, linked to the original run and episode.

The current multi-block simulator provides a working scripted teacher in [sim.py](../src/so101_recovery/volo/sim.py). The physical coding-agent service is pending.

## ASPIRE first-attempt demonstrations in MuJoCo

The [SO-101 adapter](aspire_pick.py) runs the [Codex-generated pick program](pick_red.cap.py) through NVIDIA ASPIRE's public tool registry and program executor. The program uses the upstream grasp skill, the overhead RGB-D camera and a Cartesian IK motion tool. Codex supplied the program for this run. Leo and Aniela's hosted agent remains a separate integration. [Pinned ASPIRE source](https://github.com/NVlabs/ASPIRE/tree/fa00f0ef2bc1d91d594b9aa502c22133c9f538f7) · [Upstream grasp skill](https://github.com/NVlabs/ASPIRE/blob/fa00f0ef2bc1d91d594b9aa502c22133c9f538f7/.claude/skills/iterative-debugging/skills/grasp.md)

Install the optional pinned dependency in the project simulation environment. Provide the output directory of a completed teacher-off base run and a development layout whose first pick failed.

```sh
python -m pip install -r teacher/requirements.txt
python teacher/aspire_pick.py outputs/teacher-off/groot-base-native outputs/aspire-teaching-native --layout 0
```

The runner verifies the base deployment identity and the joint-coordinate profile `hqfang-molmoact2-so101-legacy-v1`, including its checksum. It checks the baseline MCAP and saved simulator state against the run metadata, reconstructs the initial scene and matches its full MuJoCo integration-state hash before executing the program. The independent gate requires a 30 mm lift with continuous bilateral jaw contact for 0.4 seconds on the first attempt. Successful episodes appear in `accepted/layout-ID`, with machine approval in `manifest.json`. Completed attempts that miss the gate go to `rejected/`.

For the rotated development block whose corner caught under the fixed jaw, pass `--program teacher/corner_grasp.cap.py`. This revision sets clearance on the fixed-jaw side before closing. The program and its hash travel with each recording.

Each row of `transitions.npz` contains the preceding six-joint observation, original requested command, exact applied command and both simulation timestamps. All six channels use absolute radians. Paired lossless overhead and wrist RGB frames use the transition index in their filenames. The manifest includes the source hashes, generated program, ASPIRE call trace and physics verdict. Recording verification reopens every PNG and compares decoded pixels and numeric arrays to their live values.
