# A live Codex-authored ASPIRE recovery

GR00T v3 failed its first pick on development layout 2. It reopened its gripper at 3.570 seconds with zero measured lift. We replayed its 108 applied commands from the source MCAP and matched the resulting full MuJoCo integration state to the archived terminal snapshot. Each recovery trial began from that same failed state.

The authenticated OpenAI Codex CLI requested `gpt-6.2-astra` in an ephemeral read-only session. It received the actual overhead and wrist images, the robot state, the original failure measurements, the pinned NVIDIA ASPIRE grasp skill and three bounded simulator tool signatures. Its response contained a newly authored Python program. ASPIRE executed that response through its tool registry. The Cartesian controller converted motion calls into joint commands and the independent physics judge measured the block.

| Live proposal | What the model changed | Commands | Maximum lift | Verdict |
| --- | --- | ---: | ---: | --- |
| 1 | Retracted the arm, cleared the overhead camera, measured the cube and attempted a vertical lift | 187 | 12.0 mm | Cube slipped |
| 2 | Used the first trial's contact history and four camera frames to shift the grasp toward the robot base, adjust closure depth and stage the lift | 178 | 47.0 mm | Both jaws supported the cube above 30 mm for 0.400 s |

Proposal 2 succeeded 5.960 seconds after takeover. A fresh simulator reproduced all 1,192 recovery physics samples. The archive preserves both original CLI prompts and responses, completion events and usage, model-selected programs, tool traces, lossless images, requested and applied joint targets, the source MCAP and the failed simulator snapshot. These trials have their own evidence namespace and carry `included_in_training: false`. [Live authoring adapter](live_candidate.py) · [Evidence verifier](live_receipt.py) · [Private evidence receipt](https://console.cloud.google.com/storage/browser/_details/alloy-hack-so101-data/runs/so101-teach-20261205/calibrated/live-aspire-v3-layout2/receipt.json?project=alloy-hack-so101)

The separately frozen auxiliary training cohorts use one Codex-authored program across many independent table placements. This two-trial demonstration records two new model invocations in response to a particular student failure. [Auxiliary training protocol](aux_data.md)
