# Experiment evidence

Each row links an experimental question to its recorded outcomes. The videos show individual attempts. The JSON files report the full comparison for each group of trials.

[Project page](https://adityasolanki24.github.io/so101-failure-recovery/) · [Full report](https://adityasolanki24.github.io/so101-failure-recovery/report.html) · [Run and reproduce](../reproduction.md)

## Retraining the GR00T action head

| Question | Records |
| --- | --- |
| What happened after two further native pick updates and independent confirmation? | [Main scorecard](native-continual-pick/scorecard.json) · [Reward confirmation](native-continual-pick/reward-confirmation.json) · [Spatial test](native-continual-pick/spatial-scorecard.json) · [Method](../native-continual-pick.md) |
| What happens when only the motion after a native pickup is retrained? | [Paired placements](native-transport/scorecard.json) · [Camera intervention](native-transport/bowl-cue.json) · [Side-by-side replay](native-transport/comparison.mp4) · [Study](../native-transport.md) |
| Did the native pick checkpoint learn placement and retain picking? | [Paired outcomes](native-retention/scorecard.json) · [Same-scene replay](native-retention/comparison.mp4) · [Method](../native-retention.md) |
| Why did the second stage fail, and did corrections beat fresh teaching after an earlier handoff? | [Paired placements and full chains](placement-feedback/scorecard.json) · [Video](placement-feedback/comparison.mp4) · [Study](../placement-feedback.md) |
| What did native retraining, longer SO-101 sequences and the comparison to SmolVLA produce? | [Paired scorecard](native-transfer/scorecard.json) · [All 50 tasks](../transfer-benchmark.html) · [Six matched replays](native-transfer/metaworld.mp4) |
| Can a new recovery head learn three skills from native V3 failures? | [Paired scorecard](continual-landmark/result.json) · [Video of matched trials](continual-landmark/examples.mp4) · [Mathematics and study](../landmark-learning.md) |
| Did verified lessons transfer across pick, place and push? | [Recorded training flowchart](../run-tracker.html) · [Three-task scorecard](continual-three-task/result.json) · [Method and findings](../continual-run-tracker.md) |
| What did GR00T pick from home after learning from its own misses? | [All native decoder trials](native-decoder-study.json) · [Revisiting an actual miss](native-mass-revisit.mp4) · [First gained unseen layout](native-mass-pick.mp4) · [Training mathematics](../native-decoder-learning.md) |
| Which native weights and actions produced the picks? | [Study archives and hashes](native-decoder-archives.json) · [Mass-normalized checkpoint replay](native-mass-export-verification.json) · [Final-layer export](native-export-verification.json) · [Two-layer export](native-mlp-export-verification.json) |
| What happened after the visually conditioned decoder learned from 65 misses? | [All paired cohorts](native-decoder-study.json) · [Same layout before and after corrections](native-few-pick.mp4) |
| Do target-shift training and corrections improve native first-attempt picks? | [Five checkpoints on matched layouts](native-pairs-pilot.json) · [Derivation](../native-vla-math.md) |
| What changes when a head reads early and contextual image features? | [First cohort, replication and equal-budget control](vlm-readout-study.json) · [Replayed pick before and after learning](gr00t-patch-learning.mp4) · [Contextual-only replay](native-readout-learning.mp4) |
| Where are the checkpoints, training examples and individual trials? | [Study and commands](../native-pair-experiment.md) · [Public release](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/native-pairs-v1) · [Archive checksums](native-pairs-archives.json) |

The native model with mass-normalized attention returned to its own previously missed pick on layout 74064. The training-validation record measures where the block appears at the input to the motor layers. The V3 release reconstructs the exact native parent used for all of these comparisons. [Native miss and retry](native-mass-revisit.mp4) · [All 24 motor-input measurements](native-mass-localization.json) · [Public parent weights and processors](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/native-v3-parent)

## Continual learning and recovery

| Experiment | Teacher-off result | Evidence |
| --- | --- | --- |
| Learn color words sequentially on one set of 32 unseen layouts | Red/green/blue picks progressed from 32/0/0 to 32/20/0 to 32/20/11. Swapped words yielded 0/96. | [384 trials](continual-grounding-fresh32.json) · [Replay](continual-grounding-three-targets.mp4) |
| Learn color masks from 20 misses and test on another 32 unseen layouts | All three colors correct on 14/32 layouts before training and 28/32 after. Total picks rose from 75/96 to 92/96. | [192 trials](grounded-calibration-fresh32.json) · [RGB head](grounded-pick-rgb-head.npz) · [Checkpoints](grounded-pick-checkpoints.json) |
| Recover from 32 recorded V3 misses with up to eight extra seconds | 30/32 with the released visual fallback. The three-lesson adapter recovered 28/32. | [Continuous replay](groot-two-stage-replay.json) · [Paired trials](recovery-transfer.json) · [Adapter](recovery-transfer-adapter.npz) |

The frozen color checkpoints replicated on a fresh 64-layout cohort. All-three successes rose from 24/64 to 55/64, and individual picks rose from 142/192 to 183/192. [Paired outcomes](grounded-replication-64.json) · [Study and reproduction](../continual-learning.md) · [Public raw archives](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/continual-picks-v1) · [Checksums](continual-research-archives.json)

## GR00T with the teacher switched off

[Download the native V6 and state-relative GR00T recordings](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/groot-followup-v1) · [Archive checksums](groot-followup-archives.json)

| Starting condition | Outcome | Evidence |
| --- | --- | --- |
| Fresh Astra recovery and original GR00T retraining | Astra lifted the block 53.1 mm. Public baseline, V3 and updated home picks were 0, 0 and 0 out of 32. | [Paired trials](original-loop-live-repeat.json) · [Recorded recovery](original-loop-live-recovery.mp4) |
| From home on seven familiar layouts | Original 0/7, V3 2/7. Both scored 0/3 on the original held-out layouts. | [Matched results](groot-v3-evaluation.json) · [Original, teacher and V3 replay](groot-v3-pick.mp4) |
| Three fresh draws at each of the two successful starts | Original 0/6, V3 2/6 | [Twelve trials](groot-repeatability.json) |
| Cube shifted 3 or 6 mm around those two starts | Original 0/16, V3 6/16 | [Paired results](groot-local-tolerance.json) · [Map](../presentation/teacher-off-pick-map.png) · [Paired replay](groot-local-tolerance-paired-pick.mp4) |
| Wider blind set | Original, V3 and V4 each scored 0/32 | [Frozen selection](groot-blind32-selection.json) · [Matched outcomes](groot-blind32-comparison.json) |
| State-relative action targets versus absolute V3 | On identical resets, absolute/relative were 2/7 and 1/7 on development, 0/3 each held out, and 0/32 each on the wider set. Only the relative model picked on development layout 3. | [All 42 outcomes](groot-relative-v3-evaluation.json) · [Training and decoder verification](groot-relative-v3-training.json) · [Replay](groot-relative-v3-pick.mp4) |
| Restored failure on layout 2 | V3 and V5 each recovered 0/3 after V5 trained on one 217-frame lesson | [V3 trials](groot-live-lesson-v3-alloy.json) · [V5 trials](groot-live-lesson-v5-alloy.json) · [Intervention analysis](../learning-from-live-interventions.md) |

## Other student policies

| Experiment | Outcome | Evidence |
| --- | --- | --- |
| SmolVLA on its own blind set | Original 0/32, tuned 1/32 across finalized recordings. The pick occurred after a restart. Both scored 0/30 on uninterrupted first attempts. | [Comparison](smolvla-blind32-comparison.json) · [Interruptions](smolvla-blind-interruptions.json) · [Replay](smolvla-blind30007-pick.mp4) |
| SmolVLA with red-block image position and area | Original 0/7, 1,500-update policy 1/7 on development. The fresh repeat stopped before completing a pair. | [Development](smolvla-spatial-1500-paired.json) · [Repeat](smolvla-spatial-fresh-repeat.json) · [Replay](smolvla-spatial-development-pick.mp4) |
| π₀.₅ native policy on seven development layouts | Original and each tuned checkpoint scored 0/7, covering 35 teacher-off attempts | [43 updates](pi05-43-paired.json) · [128](pi05-128-paired.json) · [214](pi05-214-paired.json) · [299](pi05-299-paired.json) · [Training and protocols](../../training/pi05.md) |

## Teacher and data-quality experiments

- **Teacher recovery.** The first model-written program slipped at 12 mm. Its revision reached 47 mm and held for 0.4 s from the same failed state. [Replay](live-aspire-recovery.mp4) · [First verdict](live-aspire-layout2-attempt1-alloy.json) · [Revised verdict](live-aspire-layout2-attempt2-alloy.json)
- **Regrasp lessons.** At three states visited by V5, a simple lift passed 0/3 and a camera-guided ASPIRE regrasp passed 3/3. Native V6 trained on the 528 synchronized frames for 800 updates. V6 scored 0/3 from the three training takeovers, and 0/3 from the earlier miss with each of two replanning cadences. Mean first-chunk arm error on the training takeovers fell from 8.99° to 5.82°. [Teacher trials](groot-v5-grasp-diagnostic.json) · [Dataset](groot-v5-onpolicy-dataset.json) · [V6 checkpoint](groot-v6-training.json) · [V6 outcomes](groot-v6-regrasp-evaluation.json) · [First-chunk errors](groot-v6-first-chunk.json)
- **Single-task visual regression.** A controller trained on 96 demonstrations picked on 32/32 evaluation layouts. Shuffling image–action pairs gave 0/32. This checks what the demonstrations encode under a fixed camera and grasp. The designers already knew GR00T's results on these layouts. [Student results](visual-imitation-evaluation.json) · [Shuffled control](visual-imitation-negative-control.json) · [Method](../visual-imitation.md)
