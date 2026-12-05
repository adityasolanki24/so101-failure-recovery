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

The standalone LeRobot episode contains 217 synchronized observations and applied actions, with 178 complete 40-action windows. Each row has both standard LeRobot time and the exact absolute MuJoCo observation and action-end times. Its evidence directory preserves the original clock, omitted transition, source V3 state, live CLI provenance and measured hold. The episode is available for a future training run. [Hold recorder](live_hold.py) · [Standalone exporter](../training/export_live_recovery.py) · [Private dataset receipt](https://console.cloud.google.com/storage/browser/_details/alloy-hack-so101-data/runs/so101-teach-20261205/calibrated/live-aspire-v3-layout2/training/dataset-v1-receipt.json?project=alloy-hack-so101)

## Teacher-off recovery comparison

The evaluation gives V3 and the checkpoint trained from V3 on this lesson three stochastic attempts each at the same layout-2 takeover. Each attempt starts from the student's exact 3.570 s terminal state after an acknowledged remote policy reset. The independent judge clears its closure and hold history, measures block rise from the original 10.1 mm center height, and allows eight seconds for recovery. The model sees overhead and wrist RGB, six observed joints and the original task instruction. It supplies all commands in chunks of 40. The first command can span 65 ms because the source failure interrupted a control period. Subsequent full intervals span 30 or 35 ms and the judge samples every 5 ms, including the deadline at 11.570 s.

Run `python teacher/live_teacher_off.py preflight` to replay all 108 source commands and verify both cameras and the recovery clock. After connecting the intended authenticated service, run `python teacher/live_teacher_off.py run v3 --artifact <V3-pin>` or `run v5 --artifact <V5-pin>`. The evaluator preserves each admitted checkpoint, reset, synchronized query images, returned chunk, applied command, physics trace and final simulation state. `summarize v3` and `summarize v5` each replay the three trials from the original snapshot. These six measurements describe recovery on one known failure. [Evaluation source](live_teacher_off.py)
