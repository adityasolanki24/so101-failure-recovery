# A live Codex-authored ASPIRE recovery

GR00T v3 failed its first pick on development layout 2. It reopened its gripper at 3.570 seconds with zero measured lift. We replayed its 108 applied commands from the source MCAP and matched the resulting full MuJoCo integration state to the archived terminal snapshot. Each recovery trial began from that same failed state.

The authenticated OpenAI Codex CLI requested `gpt-6.2-astra` in an ephemeral read-only session. It received the actual overhead and wrist images, the robot state, the original failure measurements, the pinned NVIDIA ASPIRE grasp skill and three bounded simulator tool signatures. Its response contained a newly authored Python program. ASPIRE executed that response through its tool registry. The Cartesian controller converted motion calls into joint commands and the independent physics judge measured the block.

| Live proposal | What the model changed | Commands | Maximum lift | Verdict |
| --- | --- | ---: | ---: | --- |
| 1 | Retracted the arm, cleared the overhead camera, measured the cube and attempted a vertical lift | 187 | 12.0 mm | Cube slipped |
| 2 | Used the first trial's contact history and four camera frames to shift the grasp toward the robot base, adjust closure depth and stage the lift | 178 | 47.0 mm | Both jaws supported the cube above 30 mm for 0.400 s |

Proposal 2 succeeded 5.960 seconds after takeover. A fresh simulator reproduced all 1,192 recovery physics samples. The archive preserves both original CLI prompts and responses, completion events and usage, model-selected programs, tool traces, lossless images, requested and applied joint targets, the source MCAP and the failed simulator snapshot. These trials have their own evidence namespace and carry `included_in_training: false`. [Live authoring adapter](live_candidate.py) · [Evidence verifier](live_receipt.py) · [Private evidence receipt](https://console.cloud.google.com/storage/browser/_details/alloy-hack-so101-data/runs/so101-teach-20261205/calibrated/live-aspire-v3-layout2/receipt.json?project=alloy-hack-so101)

The separately frozen auxiliary training cohorts use one Codex-authored program across many independent table placements. This two-trial demonstration records two new model invocations in response to a particular student failure. [Auxiliary training protocol](aux_data.md)

## Standalone training episode

At takeover, the student had stopped partway through a control period. The first expert command ran from 3.570 to 3.635 seconds. The raw recording preserves that 65 ms command. The 30 Hz learning sequence begins at the next real observation, at 3.635 seconds, and includes the remaining 177 expert commands. We then measured 40 control periods at the final closed-jaw target, through 10.865 seconds. The block stayed at least 46.37 mm above its initial height with positive contact on both jaws in all 267 additional physics samples.

The standalone LeRobot episode contains 217 synchronized observations and applied actions, with 178 complete 40-action windows. Each row has both standard LeRobot time and the exact absolute MuJoCo observation and action-end times. Its evidence directory preserves the original clock, omitted transition, source V3 state, live CLI provenance and measured hold. [Hold recorder](live_hold.py) · [Standalone exporter](../training/export_live_recovery.py) · [Private dataset receipt](https://console.cloud.google.com/storage/browser/_details/alloy-hack-so101-data/runs/so101-teach-20261205/calibrated/live-aspire-v3-layout2/training/dataset-v1-receipt.json?project=alloy-hack-so101)

## Run the experiment again

To collect a fresh lesson automatically, run the command below in the simulation environment, with the pinned ASPIRE checkout, authenticated Codex CLI and the two indicated Python environments. Supply the team’s authenticated V3 inference endpoint through the [learned client](../src/so101_recovery/volo/learned_client.py). The workstation asks V3 to pick from home through Aryan’s VoLo proxy. If the pick passes, collection ends. On a miss, it restores the observed terminal state, asks GPT-6.2 Astra for a recovery program, executes it in ASPIRE and checks the hosted Alloy verdict. Rejected attempts feed back into the next model call. An approved attempt produces a verified LeRobot dataset for cloud fine-tuning.

```sh
python teacher/collect_live_lesson.py outputs/my-collection --skill outputs/aspire-source --dataset-python PATH_TO_LEROBOT_044_PYTHON --alloy-python PATH_TO_ALLOY_SDK_PYTHON --alloy-prefix so101/reviews/YOUR-UNIQUE-COLLECTION
```

Add `--source outputs/teacher-off/groot-native-v3` to start from the actual previously recorded V3 failure. On a second collection from that recording, a fresh model call lifted the cube 5.32 mm and a revision lifted it 45.96 mm with 0.4 seconds of bilateral support. Hosted Alloy verified both programs and outcomes. The runner exported 211 aligned training frames, including 40 measured hold controls. The gate fired 20 ms into the final teacher action. While the same held joint target continued, MuJoCo reproduced the genuine observation on the 30 Hz grid; the exporter checked the original physics, camera bytes and joint readings. This second collection has its own dataset identity and was gathered after V5 training started. [Collection receipt](../docs/evidence/aspire-live-repeat.json) · [Inspect the second collection in Alloy](https://aus.usealloy.ai/storage/data?modal=inspect&files=sdk-uploads%252Fso101%252Freviews%252Fso101-teach-20261205%252Flive-pipeline-repeat%252Fattempt-2%252Freview.mcap&size=44383608)

From the simulation environment, `python teacher/replay_live_lesson.py` reproduces both published teacher attempts from the original V3 commands, source programs and camera views. Supply `--archive PATH` to run offline. The archived programs, simulator and judge are deterministic on the original software stack, including MuJoCo 4.1.0. [Pinned source archive](https://console.cloud.google.com/storage/browser/_details/alloy-hack-so101-data/runs/so101-teach-20261205/calibrated/live-aspire-v3-layout2/source.zip?project=alloy-hack-so101)

For fresh model proposals, use an authenticated Codex CLI and the pinned ASPIRE skill checkout. Substitute the V3 run directory containing the verified layout-2 miss for `SOURCE`. Each invocation receives new or revised image evidence. Keep every outcome. Export a lesson when its independent physics check passes.

```sh
git clone https://github.com/NVlabs/ASPIRE outputs/aspire-source
git -C outputs/aspire-source checkout fa00f0ef2bc1d91d594b9aa502c22133c9f538f7
python teacher/live_candidate.py SOURCE outputs/new-lesson/attempt-1 outputs/aspire-source
python teacher/live_candidate.py SOURCE outputs/new-lesson/attempt-2 outputs/aspire-source --previous outputs/new-lesson/attempt-1
python teacher/live_hold.py outputs/new-lesson/attempt-2 outputs/new-lesson/hold
# In the LeRobot 0.4.4 dataset environment with the team package installed
python training/export_live_recovery.py outputs/new-lesson/attempt-2 outputs/new-lesson/hold outputs/new-lesson/dataset
```

To repeat the frozen V5 training experiment, use the released dataset and V3 parent with LeRobot 0.7.0 on the A100. From the experiment workspace:

```sh
gcloud storage cp gs://alloy-hack-so101-data/runs/so101-teach-20261205/calibrated/live-aspire-v3-layout2/training/lerobot-live-recovery-v1.tgz .
echo 'bf5d17f9bf5d3d5298fff162f3c0183ae6f25caeaa19b9efb2510b9044851a82  lerobot-live-recovery-v1.tgz' | sha256sum -c -
tar -xzf lerobot-live-recovery-v1.tgz
python training/finetune_groot.py candidate-v3/checkpoints/last/pretrained_model lerobot-live-recovery-v1 candidate-v5-repeat --parent-run candidate-v3 --steps 1600 --batch-size 4 --learning-rate 0.00005 --tune-diffusion
```

The command writes a new checkpoint and a receipt identifying the training sources and parent weights. Serve that checkpoint with the [candidate worker](../cloud/groot-candidate.yaml) and use its reported artifact identity in the teacher-off comparison below. Model sampling can produce different actions on repeated live trials. [Frozen protocol](../docs/evidence/groot-live-lesson-protocol.json)

## Teacher-off recovery comparison

The primary experiment consumes all 40 predicted targets per query. After it completed, we specified a second comparison in which both V3 and V5 return all 40 targets but reobserve after the first eight. This directly tests the effect of more frequent visual feedback on the same two frozen checkpoints and the same known failure state. All six new trials are kept. The new output directory is `outputs/live-teacher-off-layout2-prefix8`. Run the same commands below with `--execute-steps 8` before the subcommand. The original full-chunk result is reported separately.

The evaluation gives V3 and the checkpoint trained from V3 on this lesson three stochastic attempts each at the same layout-2 takeover. Each attempt starts from the student's exact 3.570 s terminal state after an acknowledged remote policy reset. The independent judge clears its closure and hold history, measures block rise from the original 10.1 mm center height, and allows eight seconds for recovery. The model sees overhead and wrist RGB, six observed joints and the original task instruction. It supplies all commands in chunks of 40. The first command can span 65 ms because the source failure interrupted a control period. Subsequent full intervals span 30 or 35 ms and the judge samples every 5 ms, including the deadline at 11.570 s.

Run `python teacher/live_teacher_off.py preflight` to replay all 108 source commands and verify both cameras and the recovery clock. After connecting the intended authenticated service, run `python teacher/live_teacher_off.py run v3 --artifact <V3-pin>` or `run v5 --artifact <V5-pin>`. The evaluator preserves each admitted checkpoint, reset, synchronized query images, returned chunk, applied command, physics trace and final simulation state. `summarize v3` and `summarize v5` each replay the three trials from the original snapshot. These six measurements describe recovery on one known failure. [Evaluation source](live_teacher_off.py)

## Three further recovery lessons

We restored three early contact states visited by V5. The student scored 0/3, and a direct gripper lift also scored 0/3. The camera-guided ASPIRE regrasp succeeded on all three, producing 528 synchronized frames for the student. The registered V6 recipe calls for 800 updates from V5 and two three-trial teacher-off tests. At the 18:24 Sydney A100 cutoff on 5 December 2026, the team had verified the parent weights and lesson data. There was no verified V6 checkpoint or student outcome. [Recovery branches](../docs/evidence/groot-v5-grasp-diagnostic.json) · [Three-episode dataset](../docs/evidence/groot-v5-onpolicy-dataset.json) · [Registered training and tests](../training/groot_onpolicy_experiment.json)

After the cutoff, the V6 run completed 800 native updates. It scored 0/3 on the three training takeovers, 0/3 from the earlier miss with full 40-command chunks, and 0/3 there with eight-command replanning. The first native chunks followed the teacher more closely on average. [Checkpoint](../docs/evidence/groot-v6-training.json) · [Teacher-off trials](../docs/evidence/groot-v6-regrasp-evaluation.json) · [Action errors](../docs/evidence/groot-v6-first-chunk.json)
