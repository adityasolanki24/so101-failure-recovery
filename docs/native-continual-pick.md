# Can GR00T keep improving after its first successful update?

In this experiment GR00T sees the overhead camera, the wrist camera, its joint state and the instruction to pick the red block. It predicts all six joint targets. MuJoCo counts a pick when both jaws hold the block at least 30 mm above its starting height for 0.4 seconds. Each attempt ends at a verdict or 240 control ticks.

## Results

On 64 unseen homes, changing 64 motor-bias entries across two updates raised success from 40/64 to 46/64. GR00T recovered six missed picks and retained every previous success. On another 128 homes, the starting model picked 84/128 and the frozen update picked 90/128. It gained 17 picks and lost 11, a net gain of 4.7 percentage points (paired 95% interval −3.1 to +12.5, exact p = 0.345). The independent confirmation fell short of the prespecified improvement rule.

| Confirmation cohort | Starting picks | Updated picks | Net picks |
| --- | ---: | ---: | ---: |
| Bank A | 18 | 18 | 0 |
| Bank B | 21 | 23 | 2 |
| Bank C | 24 | 25 | 1 |
| Bank D | 21 | 24 | 3 |
| All 128 homes | 84 | 90 | 6 |

Two rounds of verified demonstrations from 33 new misses yielded 41/64, compared with 40/64 for R2 and 42/64 for equal-budget replay of old examples. The released SO-101 checkpoint picked 0/64 under both inference settings. R4 gained eight picks and lost seven versus R2, a net gain of 1.6 percentage points (paired 95% interval −10.9 to +14.1, exact p = 1.00).

| Native checkpoint | Bank A / 32 | Bank B / 32 | Total / 64 |
| --- | ---: | ---: | ---: |
| Released SO-101 GR00T, default inference | 0 | 0 | 0 |
| Released SO-101 GR00T, matched inference | 0 | 0 | 0 |
| R1 · eight motor demonstrations | 17 | 14 | 31 |
| R2 · starting checkpoint | 19 | 21 | 40 |
| R3 · first round of new corrections | 21 | 20 | 41 |
| R4 · second round of new corrections | 20 | 21 | 41 |
| R4 · old-data replay control | 24 | 18 | 42 |
| Reward update · 27 training states | 22 | 23 | 45 |
| Reward update · all 54 training states | 22 | 24 | 46 |

On 64 separately reserved layouts, R4 picked 47/64 and the spatial residual decoder picked 47/64. R2 picked 39/64 on those same homes. R4 gained 13 and lost 5 versus R2 (paired p = 0.096). The added native features fell short of their paired improvement rule.

| Native architecture | Bank A / 32 | Bank B / 32 | Total / 64 |
| --- | ---: | ---: | ---: |
| Starting GR00T R2 | 18 | 21 | 39 |
| GR00T R4 | 22 | 25 | 47 |
| GR00T R4 with spatial residuals | 20 | 27 | 47 |

Every figure above concerns simulated red-block picking. All 1,264 recorded episodes passed physics replay, including 64 baseline episodes whose native queries and motor actions matched across the two L4 workers. The saved R4 and reward-trained checkpoints also reproduced a recorded rollout after loading their exported LeRobot weights. [Discovery scorecard](evidence/native-continual-pick/scorecard.json) · [Spatial scorecard](evidence/native-continual-pick/spatial-scorecard.json) · [Confirmation scorecard](evidence/native-continual-pick/reward-confirmation.json)

## Where the weights come from

The public comparison is the released SO-100/101 GR00T checkpoint from `hqfang`, revision `f5e17af8948a647e4c23186a27927bf73d6d784e`. We use its original weight file and normalization, configure its two available cameras to the simulator and resolve the vision dependency locally. We test both its default action clock and noise settings and the settings used by the project decoder. The project checkpoints descend from the task-adapted V3 weights. R1 had eight initial motor demonstration homes. R2 learned from 54 failures that R1 encountered in 112 attempts. The frozen visual representation had already received task-specific training. The eight homes describe the initial **motor** supervision. [Public model](https://huggingface.co/hqfang/groot-so100_101/tree/f5e17af8948a647e4c23186a27927bf73d6d784e) · [Checkpoint lineage](native-decoder-learning.md)

## What happens after a miss

```mermaid
flowchart LR
  A["Native GR00T R2 or R3"] --> B["Attempt 48 fresh layouts"]
  B --> C["Restore a missed pick at tick 32"]
  C --> D["Scripted ASPIRE teacher grasps from that state"]
  D --> E["Keep corrections that pass physics replay"]
  E --> F["Refit GR00T's two motor layers with old and new labels"]
  F --> G["Freeze the next checkpoint"]
  G --> B
  G --> H["Teacher-off test from home on unseen layouts"]
  H --> I["Replay recorded commands and compare paired picks"]
```

At home, the native policy predicts 40 six-joint targets. The simulator executes the first eight, interpolating each for four ticks. GR00T observes again after 32 ticks and can execute its next 40 targets before observing again. The teacher can act only while collecting corrections. Each admitted correction matches the failed policy’s saved physical state and camera hashes and supplies 40 motor targets that passed the same grasp test when replayed at the deployed clock.

The main update retains the original training and validation split, adds the verified correction windows, then refits the two native motor layers. An equal-budget control repeats old windows and uses the same fitter. Two independent banks of 32 unseen homes test the frozen R1, R2, R3, R4 and replay checkpoints on identical starts. Each comparison counts the picks gained and the earlier picks lost. The prespecified decision rule requires a positive net change on each bank and a two-sided paired sign test below 0.05. The bootstrap resamples paired layouts separately within each bank. These banks evaluate one training chain. [Main protocol](../training/native_continual_pick/protocol.json)

The saved tensors show exactly where those updates landed. R3 and R4 each changed 267,920 entries in the first motor layer's weight matrix and 272 entries in its bias vector. The fitter produced the same second-layer readout each time. Each reward update changed 32 first-layer bias entries. The spatial update changed 20,928 first-layer weights, 512 biases and 3,072 second-layer weights. The live and archived training flowchart displays these measured changes for the main rounds. [Tensor-by-tensor measurements](evidence/native-continual-pick/decoder-changes.json)

## Two other ways to update the same policy

- **Simulator reward.** We restored the 54 historical R1 misses. We tested small joint-specific changes in GR00T’s motor biases and selected them by physical success, then by capped lift. The first update used 27 states and the next used all 54. The cached decoder speeds up training. A full camera-to-action GR00T rollout from home measures the result. [Reward protocol](../training/native_continual_pick/reward-protocol.json)
- **Spatial residual.** We kept R4’s original motor features and fit up to 512 unused units of its native decoder to predict the remaining action error from its learned camera coordinates. Each late action slot has sixteen piecewise-linear spatial features. Validation selects how much to shrink the added weights, including retaining the original weights. Two further banks of 32 unseen homes compare this architecture against R4 and R2 with the same training data available to R4 and the spatial model. [Spatial protocol](../training/native_continual_pick/spatial-protocol.json)

The spatial fit has an explicit form. For slot $t$, let $u$ be the first two learned camera coordinates and $a_{R4}$ the original six-joint output in normalized units. The intended correction is

$$
\hat a_t = a_{R4,t} + \sum_{j=1}^{16} W_{t,j} \, \mathrm{ReLU}(d_j^\top u - b_{t,j}).
$$

The eight directions each use two thresholds at training-set tertiles. Native action-slot features suppress the other slots' hidden units. For a slot's feature matrix $H$ and teacher residuals $Y-a_{R4}$, the fit solves the ridge normal equations $(H^\top H+n\lambda I)W=H^\top(Y-a_{R4})$. Validation evaluates the folded weights in native bfloat16 arithmetic. A full rollout then tests whether smaller action errors produce additional physical picks.

## Independent confirmation of the reward update

The reward branch's first two updates changed the elbow and wrist-roll bias terms for the later action slots. The selected normalized increments were +0.035 for the elbow and +0.015 for wrist roll. Across the original 64 unseen homes, the final checkpoint gained six picks and lost zero relative to R2. Because this was a secondary comparison, we published the hashes of both checkpoints and a new decision rule before testing them on another 128 homes. The confirmation uses four banks of 32. Its decision requires positive net gains in both 64-home halves and a two-sided exact paired p-value below 0.05 across the 128. We keep the original discovery cohort separate. [Frozen confirmation protocol](https://github.com/adityasolanki24/so101-failure-recovery/blob/f0da481/training/native_continual_pick/reward-confirmation-protocol.json)

## Reproduce the evaluation

The release archive contains native weight deltas, the historical feature banks, verified teacher recordings, reset snapshots, native control traces, per-layout verdicts and SHA-256 hashes. The starting V3 checkpoint can be reconstructed from the pinned public model and the V3 release. Build the R2 merged checkpoint with `training/package_native_decoder.py` before running the historical reward fit. The same packager can fold a new delta into a standard LeRobot checkpoint. [V3 restoration](native-decoder-learning.md#reproducing-the-comparison) · [Evidence archive](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/native-continual-pick-v1)

Use the repository's pinned LeRobot, GR00T, simulator and renderer environment. Put the reconstructed V3 checkpoint in `$ROOT/checkpoint`, the archived `historical/mass-study` in `$ROOT/mass-study`, and add the repository's `training`, `teacher`, `src` and `training/native_continual_pick` directories to the Python path. Use a fresh output directory for a new run. After preparing the public weights with `training/prepare_transfer_baselines.py`, the study entry points are

```bash
python training/package_native_decoder.py "$ROOT/checkpoint" "$ROOT/mass-study/round2.pt" "$ROOT/exported-mass"
python training/native_continual_pick/continual_pick.py "$ROOT" "$OUT"
python training/native_continual_pick/reward_pick.py "$ROOT" "$OUT"
python training/native_continual_pick/score_controls.py "$ROOT" "$OUT" "$PUBLIC/public-two-camera"
python training/native_continual_pick/spatial.py fit "$ROOT" "$OUT"
python training/native_continual_pick/spatial.py test "$ROOT" "$OUT"
python training/native_continual_pick/audit.py "$OUT"
python training/native_continual_pick/reward_confirmation.py test "$ROOT" "$OUT"
python training/native_continual_pick/reward_confirmation.py verify "$ROOT" "$OUT"
```

The saved event timeline includes the camera pair at each round’s first verified takeover and the hash of native actions during rollouts. [Replay the flowchart](https://adityasolanki24.github.io/so101-failure-recovery/run-tracker.html?study=native-pick)
