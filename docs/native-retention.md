# Can native GR00T add placement and retain picking?

We took the exported GR00T checkpoint that picked on 44/64 held-out attempts after correction training. We taught two copies to place a red block in a bowl and then asked each copy to pick and to place on the same unseen scenes. Two independent sets of teaching examples and test layouts repeat the comparison. [Interactive benchmark and footage](https://adityasolanki24.github.io/so101-failure-recovery/transfer-benchmark.html#native-retention) · [Protocol published before held-out scoring](https://github.com/adityasolanki24/so101-failure-recovery/blob/56a2e5cdd72e2c636e9b379d336fdec63b7c1f91/training/native_retention/protocol.json) · [Original pick result](native-decoder-learning.md)

## Held-out results

| Native weights | Pick A / 32 | Pick B / 32 | Place A / 32 | Place B / 32 | Placed under the pick instruction / 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Starting pick checkpoint | 27 | 19 | 1 | 0 | 1 |
| After eight verified corrections | 14 | 20 | 2 | 0 | 0 |
| After eight verified fresh demonstrations | 9 | 8 | 0 | 0 | 0 |

**Neither update acquired placement and retained picking under the prespecified rule.** The correction fits completed 2/64 placements compared with 1/64 for the parent. The single net gain occurred in run A, where pick success fell from 27/32 to 14/32. In run B, picks rose from 19/32 to 20/32, and both policies placed on 0/32. Fresh teaching yielded 0/64 placements and 17/64 picks. Each row uses the same 64 held-out geometries. [Individual trials](evidence/native-retention/scorecard.json)

The starting checkpoint failed all 14 placement attempts screened in run A and all 26 in run B. Selecting misses therefore did little to distinguish the teaching sets. Differences between branches also reflect which randomly drawn homes yielded verified demonstrations. The experiment directly tests sequential learning with this update and eight demonstrations per fit. It provides limited evidence about the value of targeting rare failures.

Relative to the starting checkpoint, corrections gained two picks and lost 14 on matched homes. The paired change was **−18.75 percentage points** (two-sided 95% interval −28.13 to −7.81). The one-sided lower bound was −26.56 points, below the allowed −10. Fresh teaching gained three picks and lost 32, for a change of **−45.31 points** (95% interval −59.38 to −31.25). On placement, corrections gained two homes and lost one, for **+1.56 points** (95% interval −3.13 to +6.25).

The new units contributed to the same six motor outputs under both instructions. The first predicted pick action chunk changed on **61/64** homes after corrections and **64/64** after fresh teaching. The action hashes for each query are included with the individual verdicts.

### What happened on the demonstrated homes

We returned each frozen policy to the exact eight starting states used to teach it. All four updated policies placed on **0/8** of their own homes. The corresponding teacher trajectories had each passed the physical gate at the same action clock. On the first correction fit, mean squared placement-command error on the recorded training views fell from **0.05939 to 0.00251**. When the policy controlled the arm and generated its own subsequent views, that reduction still yielded zero completed training-home placements. A failure of closed-loop execution was already observable on familiar layouts.

Physics replay also identified a failure before release. Under the placement instruction, the starting checkpoint lifted the block at least 30 mm with both jaws on **39/64** held-out homes. Correction-trained weights reached that stage on **14/64**, and fresh-trained weights on **10/64**. The deterioration already affected acquisition of the block. The diagnostic does not distinguish errors in visual localization from errors in the resulting motor commands.

## What was trained

The input is a language instruction, two RGB views and six joint readings. At inference, the stock GR00T model generates all six motor commands. Each policy uses the same cameras, crop, image resolution, latent noise and action clock as the published pick checkpoint. The first query supplies eight four-tick knots. Subsequent queries can supply up to 40 knots. A pick expires after 240 ticks and a placement after 300 ticks at 30 Hz. We checked the checkpoint digest and reproduced the two native predictions and all 158 applied commands for the original recorded pickup on layout 93003. [Parent checkpoint and deployment](native-decoder-learning.md#reproducing-the-comparison) · [Inference code](../training/native_retention/student.py)

Let $x$ be one frozen GR00T action token and $a_0(x)$ the starting policy's six normalized outputs. We found 688 hidden units of the native motor decoder with exactly zero outgoing weight to these six outputs. We fitted 512 of those units inside the existing two-layer network. Both tasks use the same learned parameters. The resulting action is

$$
a(x)=a_0(x)+\operatorname{ReLU}(xW+b)V.
$$

The fit starts with $V=0$. For each verified placement, its target is the teacher's joint command minus the parent's prediction. The retention target is zero change in the parent's action. Half the loss is placement mean squared error, one quarter is retention error on independently sampled pick rollouts, and one quarter is retention error on the teacher's exact camera views under the original pick instruction. The latter term helps distinguish the two instructions at the same physical state. After 400 full-batch AdamW steps, we folded the input normalization and both matrices into the native GR00T checkpoint's existing tensors. Other motor units, the visual encoder and the action transformer were frozen. [Training code](../training/native_retention/train.py)

## Teaching and evaluation

Each copy received eight verified placement demonstrations plus the same eight pick replay homes as the other copy in its training run. The correction arm first ran the starting policy under the placement instruction. After a failed attempt it rewound to the identical home state and requested a full demonstration. The fresh arm used an independent stream of homes without screening the student's result. Both used the earlier Astra-authored ASPIRE program, the same red-block RGB-D localization tools and the actual randomized bowl fixture. Only demonstrations that still succeeded when replayed at the student's four-tick action clock were admitted. The teacher ran during data collection. The native model operated alone on the test. [Demonstration collection](../training/native_retention/episodes.py)

Within each run, 32 new layouts covered the original pick workcell's entire stratified target grid, with randomized distractors and bowl position. The parent and both updated policies started from identical physics and camera images for every instruction. A pick required a 30 mm lift and 0.4 seconds of continuous contact from both jaws. Placement required bilateral lift, release within 32 mm of the bowl center, 0.4 seconds settled with the jaws open, and at most 25 mm of motion by another block. A separate control scored the pick instruction with the same placement judge and full placement time budget. It detects a policy that puts the block in the bowl regardless of the instruction. [Evaluation](../training/native_retention/evaluate.py) · [Physical gates](../teacher/continual_tasks.py)

Before training, we required each teaching method to improve placement in both runs, with a positive lower endpoint for a two-sided paired 95% interval. For retention we specified a margin of ten percentage points. A method had to stay within that margin in both runs and clear it at the one-sided 95% lower bound on the pooled difference. We resampled whole layouts within each training run 20,000 times. Intervals measure variability across these layouts, conditional on the two fits. A claim that corrections were better also required replicated placement gains over fresh teaching. [Paired audit and decision rule](../training/native_retention/audit.py)

## Reproduction

We exported the first correction fit into a full LeRobot checkpoint and reloaded it. It reproduced all three native queries under each instruction and all **195 pick commands and 300 placement commands** on the first held-out layout. Its full weight-file SHA-256 is `eef1c483818935baaf63d66da7bed77754e7313f3f7015bcc76f55207c9ed294`. Each of the four smaller published updates can be exported in the same way.

The [raw study archive](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/native-retention-v1) is 34,014,429 bytes. Its SHA-256 is `182a6163f9587b80c30da0e528cbd8ef2bcc79c9f344d5fc0fe50ff7c9d2150c`.

Use the original CUDA, LeRobot, OSMesa and MuJoCo environment. Reconstruct the original V3 weights and export the mass-normalized round-two pick model. The SHA-256 of its `model.safetensors` must be `0e03ff9b8fcea99e2c531b30edb3311d27fcf19100038a4eeaca7e3446e891ea`. The study release contains the exact teacher program, native motor-weight slices, verified demonstration windows, acquisition and test trajectories, model digests, replay video and scorecard. [Starting weights](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/native-decoder-studies-v2) · [Study release](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/native-retention-v1)

Set `PICK` to the exported pick checkpoint, `MASS` to the extracted original `mass-study` directory, `TEACHER` to the new release's `source/teacher_program.py` and `OUT` to a new output directory. Run from the repository root with the existing simulator environment active.

```bash
export PYTHONPATH="$PWD/training:$PWD/teacher:$PWD/src:$PYTHONPATH"
D=training/native_retention
mkdir -p "$OUT"
python training/verify_native_export.py "$PICK" "$MASS/mass_test/round2" "$OUT/reference.json" --before "$MASS/mass_test/round1"
python "$D/train.py" "$PICK" "$OUT" "$TEACHER"
python "$D/record_inputs.py" "$OUT" "$PICK"
python "$D/evaluate.py" "$PICK" "$OUT"
python "$D/audit.py" "$OUT"
python "$D/render.py" "$OUT" "$OUT/comparison.mp4"
python "$D/export.py" "$PICK" "$OUT/models/a/misses.pt" exported-a-misses
python "$D/verify_export.py" exported-a-misses "$OUT"
```
