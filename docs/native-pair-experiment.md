# Learning to locate and pick a moved block

**A structured GR00T visual head picked the red block on 125 of 128 fresh simulated layouts (97.7%), up from 100/128 before retraining.** Both test cohorts improved. A matched training-budget control scored 60/64 using old data and 62/64 with additional verified scenes. A second study below tests what happens when the fine-detail policy learns specifically from its own misses. [Per-layout analysis](evidence/vlm-readout-study.json) · [Watch the same pick before and after retraining](evidence/gr00t-patch-learning.mp4)

We tested the prediction from the GR00T derivation on the simulated SO-101. If two scenes share the arm state and flow noise, moving the target should change the initial action velocity by the difference in the demonstrated reaches. We trained one native action head using that extra signal and one using ordinary flow matching. We then taught both policies from actual misses. A second experiment tested whether GR00T's frozen image features could drive a more structured motor head. [Derivation](native-vla-math.md) · [Native protocol](../training/native_pairs_pilot.json) · [Spatial readout protocol](../training/vlm_spatial_readout_protocol.json)

## Native flow-head experiment

Both trained policies started from the same absolute V3 weights. Rank-eight adapters changed 458,752 parameters across 16 image-attention key and value projections. Both arms used the V3 encoders, output decoder, processor and execution cadence. Updating the attention projections could change all six predicted commands, including the gripper. Both arms saw identical observations, demonstration labels, minibatch selections and flow-noise draws. Each used seed 4100, AdamW and a learning rate of 0.0002. [Trainer](../training/train_native_pairs.py) · [Native action field](../training/native_pair_model.py)

- **Round one** used 320 updates. The teacher tried 32 candidate scene pairs and passed the lift-and-hold gate on both sides of ten. At tick 33 the robot position, velocity and previous control matched across each pair. Eight pairs entered training and two were reserved as whole pairs. Both arms replayed windows from the original 16 episodes and sampled from the wider 96-demonstration collection. The extra loss supervised the difference across the final 20 offsets in a 40-action reach for pan, shoulder lift and elbow. [Pair generator](../teacher/native_target_pairs.py)
- **Round two** added 160 updates to each arm's own checkpoint. Frozen V3 missed on all 24 separately seeded acquisition layouts. We saved its state after the first 40 commands and collected 15 physically verified teacher corrections, including the observation immediately before the first teacher command. Both arms received the identical new lessons and replayed prior episodes. A separate regeneration matched both camera images, state and all 40 action labels exactly for all 98 paired-scene windows and all 74 correction windows. [Correction collection](../teacher/native_pair_corrections.py)

| Held-out paired velocity error, normalized MSE | Before training | After round one | After round two |
| --- | ---: | ---: | ---: |
| Ordinary flow matching | 0.02391 | 0.01333 | 0.01239 |
| Flow matching with the paired loss | 0.02391 | 0.01189 | 0.01244 |

Each error uses four fixed noise draws per reserved pair. The number of distinct scenes is small. The physical trials below use a fresh start from home, with the teacher disabled and 40 commands executed per model query. The gate requires 30 mm of lift and continuous positive force from both jaws for 0.4 seconds within eight seconds.

| Native policy | Development | Retention offsets | Fresh layouts |
| --- | ---: | ---: | ---: |
| Absolute V3 parent | 3/7 | 5/16 | 0/32 |
| Ordinary, round one | 2/7 | 1/16 | 0/32 |
| Paired, round one | 0/7 | 5/16 | 0/32 |
| Ordinary, round two | 2/7 | 7/16 | 0/32 |
| Paired, round two | 1/7 | 1/16 | 0/32 |

All five frozen checkpoints missed every fresh layout. Ordinary round-two training recovered some local performance, reaching 7/16 on the retention offsets. Paired round-two training fell to 1/16. The native pilot missed its prespecified fresh-pick threshold, so we kept absolute V3 as the reference and changed the action-head architecture. [All 275 matched trials summarized](evidence/native-pairs-pilot.json)

The first GPU-rendered evaluation matched all physics states and seeds but produced small RGB differences across runs. In separate repeated renders of layout 0, 13 overhead channel values and 112 wrist channel values differed by one level out of 255. We reevaluated the frozen checkpoints with MuJoCo 4.1.0's OSMesa software renderer. The comparison checks the initial physics-state hash, both initial RGB hashes and the action-noise seed for every matched trial. The seven development layouts and the 16 local offsets have been used in prior studies. Only the 32 newly generated layouts estimate wider first-attempt performance here. [Evaluator](../teacher/eval_native_pairs.py) · [Paired trial audit](../training/compare_native_pairs.py)

## Frozen GR00T visual features with a learned spatial readout

This experiment changes the architecture. The policy always executes the learned 30-command camera-clearing motion. It supplies overhead and wrist RGB, joint state and the fixed red-block prompt to the frozen GR00T model at home and again after clearing. A small trained network reads 88 contextual overhead tokens from each observation and predicts an image coordinate. The fixed motor decoder, previously fitted to the applied joint trajectories from 96 verified demonstrations, maps that coordinate to the approach, grasp and lift. Each test starts from home and includes the clearing motion in its eight-second allowance. [Spatial readout and evaluation](../training/vlm_spatial_readout.py) · [Motor decoder study](visual-imitation.md)

The initial readout learned from the first 32 training layouts, filtered for a visible red block. We selected its checkpoint by coordinate error on a separate 32-layout validation set. On 160 new acquisition layouts, the frozen initial model tried a complete pick. For failures, an RGB color rule proposed a corrected coordinate. We accepted a lesson only if the corrected trajectory physically picked from the identical post-clearing state. We initialized the second readout from the first, retained the original feature projection and motor weights, and trained on the verified lessons plus the initial examples. Both readouts were frozen before the test. No coordinate label or simulator object pose enters test inference.

The localization head reads the backbone’s image-token features. The motor interpolator uses the measured joint positions after clearing to start the trajectory. For time and grid cell $j$, the contextual network outputs a score $s_j$ and a candidate normalized position $v_j$. It predicts $c=\sum_j p_jv_j$, with $p_j=\exp(s_j)/\sum_k\exp(s_k)$. Holding the candidate positions fixed gives $\partial c/\partial s_j=p_j(v_j-c)$. Training can improve localization by increasing the score of cells nearer the target and by correcting their within-cell offsets. The loss combines cross-entropy against a target-cell distribution, squared error in each cell’s proposed position and squared error of the final point.

The motor model standardizes the predicted pixel to $(x,y)$ and evaluates $\phi=(1,x,y,x^2,xy,y^2,x^3,x^2y,xy^2,y^3)$. The pick trajectory is $A=\phi W$, where $W$ is the frozen ridge fit to the 96 demonstrated trajectories. A pixel error $\delta u$ changes the commanded trajectory to first order by $D_u A\,\delta u$. The physical scoring rule is discontinuous. A tiny displacement can change which jaws contact the cube, so even a lower mean coordinate error requires a new pick evaluation. [Motor fit](../teacher/visual_imitation.py) · [Command interpolation](../teacher/prepare_vlm_readout.py)

| Contextual head | Initial picks | After teaching | Gained layouts | Lost layouts |
| --- | ---: | ---: | ---: | ---: |
| First cohort | 12/64 | 18/64 | 14 | 8 |
| Independent repeat | 12/64 | 16/64 | 12 | 8 |
| Combined | 24/128 | 34/128 | 26 | 16 |

The 142 verified lessons reduced validation error from 22.67 to 12.69 pixels. Across the 128 physical layouts, 26 misses became picks and 16 picks became misses. The paired difference was +7.8 percentage points (two-sided exact p = 0.164). The direction repeated, with substantial uncertainty and loss of earlier successes. [Paired results](evidence/vlm-readout-study.json) · [Replay of the first newly successful layout](evidence/native-readout-learning.mp4)

The two 64-layout test cohorts use distinct layout seeds. For each before/after pair the audit checks the post-clearing physics state and both RGB streams at both observation times. The exact two-sided test counts layouts that changed verdict. The interval resamples paired differences within the workspace grid cells. Both cohorts evaluate one trained readout pair on the same simulated station and instruction. [Paired analysis](../training/compare_vlm_readout.py)

## Combining early image patches with contextual tokens

The contextual network compresses each overhead image to an 8 × 11 grid. A few pixels of localization error can place the gripper beside the block. We added a second path from GR00T’s pretrained patch projection, evaluated on the full 640 × 480 overhead images. A 16 × 16 patch embedding predicts foreground presence, fractional coverage and the centroid within that patch. The training target comes from the largest red component in the recorded overhead image. At evaluation the head sees RGB and its learned features. [Architecture and training code](../training/vlm_patch_refinement.py) · [Comparison protocol](../training/vlm_patch_refinement_protocol.json)

For patch $i$, let $p_i$ be predicted presence, $a_i$ predicted area, $u_i$ the predicted centroid in image pixels and $c$ the contextual estimate. We calculate

$$
w_i = \mathbf{1}[p_i>0.5]\,p_i a_i\exp\!\left(-\frac{\lVert u_i-c\rVert^2}{2(72\,\mathrm{px})^2}\right),
\qquad \hat u=\frac{\sum_i w_i u_i}{\sum_i w_i}.
$$

The head uses the overhead view with the largest total weight across the home and camera-clear observations. When both views have negligible weight it falls back to $c$. The same 96-demonstration motor decoder executes the pick for every arm. We first fitted the refiner on the 32 original scenes. We then resumed from that checkpoint and replayed the original scenes alongside the 142 verified misses collected by the **contextual-only** student. The validation patch loss fell from 0.1511 to 0.0309. The first evaluation compared four frozen combinations. We fixed the independent repeat after seeing early trials from the first cohort. Its weights and scoring rule stayed fixed.

| Visual head | First cohort | Independent repeat | Combined |
| --- | ---: | ---: | ---: |
| Updated contextual head alone | 14/64 | 16/64 | 30/128 |
| Initial contextual and patch heads | 53/64 | 47/64 | 100/128 |
| Updated contextual head and initial patch head | 52/64 | 49/64 | 101/128 |
| Both heads updated | 64/64 | 61/64 | 125/128 |

With both heads updated, the robot picked on **125/128 layouts (97.7%)**. It retained 97 of the 100 original picks, gained 28 and lost three. The paired change was +19.5 percentage points (95% stratified bootstrap interval +12.5 to +25.8, exact p = 0.00000465). Holding the initial patch head fixed while updating the contextual head changed the total by one pick. The contextual head alone picked 30/128 on these same layouts. The first newly successful layout, 67131, went from 5.6 to 54.8 mm of lift. [Paired outcomes and hashes](evidence/vlm-readout-study.json) · [Replayed trajectory](evidence/gr00t-patch-learning.mp4)

## Do the new lessons matter at the same training budget?

After the first 64-layout test we fixed a third, disjoint cohort for a follow-up. Two copies started from the same initial refiner. Both used the same updated contextual network, the same motor coefficients, 4,000 AdamW updates, the same minibatch permutations and the same validation selection rule. The replay control filled the extra 10,281 patch rows by sampling from the original 32 scenes with replacement. It matched each additional patch’s foreground/background class. The other copy filled those rows from the 142 verified lessons. Both used optimizer-order seed 4101. This comparison tests whether the additional scenes helped given equal training steps. Selecting failed scenes over an equally large random sample of **new** scenes is a separate question.

| Refiner with updated contextual estimate | Third cohort |
| --- | ---: |
| Original weights | 48/64 |
| Extra training on original scenes | 60/64 |
| Extra training with 142 verified lessons | 62/64 |

The equal-budget verified update gained three layouts and lost one relative to replay alone, a net +3.1 percentage points (95% paired interval −1.6 to +7.8, exact p = 0.625). Replay alone improved by 12 picks over the original weights on this cohort. The data establish high final yield. They leave the incremental benefit of the 142 new scenes over continued replay uncertain in this comparison.

## Teaching the fine-detail policy from its own misses

We ran a second acquisition loop with the **initial fine-detail policy** as the student. Its first 64-layout cohort became teaching data for this follow-up. It had missed 11 red-block picks on those layouts. The teacher restored each image pair and post-clearing state, checked their hashes against the original failed attempt, proposed a coordinate, then had to lift and hold the block. We kept the contextual readout at its original 32-scene weights throughout this experiment. Only the refiner changed. [Protocol](../training/refiner_self_correction_protocol.json) · [Teaching and training](../training/refiner_self_correction.py)

We compared three continuations from the same refiner. One replayed old training data. One added an equal number of randomly chosen acquisition scenes with verified coordinates, drawn independently of the student's verdict. The third added the verified own misses. All arms replayed the 32 original scenes. Additional foreground/background patch counts, minibatch permutations, optimizer initialization, model selection and total training steps matched. We fixed the new 128 test layouts before fitting the three arms. They share no layout with acquisition or any earlier test.

| Refiner with original contextual estimate | First 64 | Next 64 | Combined |
| --- | ---: | ---: | ---: |
| Initial 32-scene policy | 53/64 | 50/64 | 103/128 |
| Additional replay of old scenes | 54/64 | 54/64 | 108/128 |
| 11 randomly selected new lessons | 58/64 | 55/64 | 113/128 |
| 11 verified lessons from its own misses | 60/64 | 57/64 | 117/128 |

All 11 teacher corrections passed. Two randomly selected scenes overlapped the failed-scene group. Each continuation used 1,040 optimizer steps and an equal 790 additional patch rows per epoch, including 80 foreground rows. Across the 128 untouched layouts, the own-miss update retained 97 successful picks, gained 20 and lost six. It raised yield by **10.9 percentage points**, from 80.5% to 91.4% (95% paired interval +4.7 to +17.2, two-sided exact p = 0.0094).

Against old-data replay, the own-miss update gained 15 layouts and lost six (net +9 picks, exact p = 0.078). Against random new scenes it gained eight and lost four (net +4 picks, exact p = 0.388). Both fresh cohorts favored the own-miss update over its starting checkpoint. These data support learning from a policy’s own verified misses on this station. The advantage of prioritizing failures over collecting equally many random new scenes remains uncertain. [Paired comparisons](evidence/vlm-readout-study.json) · [Raw trials, teacher checks and checkpoints](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/native-pairs-v1)

The study covers one simulated station, one target color and one fixed instruction. Each reported percentage estimates variation over layouts for frozen weights. The same simulation generates the teaching and evaluation domains. Physical hardware, instruction changes, new camera placements and independent end-to-end training seeds remain open. An earlier single-task image-centroid controller also picked on 32/32 of its own layouts using the same motor family. An advantage attributable to GR00T itself would require comparing those controllers on the same layouts. [Earlier visual controller and shuffled demonstration control](visual-imitation.md)

## Reproduction

**Audit the published scores on CPU.** Extract `native-matched-adapters.zip` into a directory called `native-final`. Extract both `spatial-readouts-and-trials.zip` and `self-corrections-and-trials.zip` into `spatial-final`. These commands read the per-layout records, validate matching conditions and regenerate the tables using Python and NumPy. [Download the archives](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/native-pairs-v1) · [Archive sizes and SHA-256](evidence/native-pairs-archives.json)

~~~sh
python training/compare_native_pairs.py native-final native-summary.json --adapters native-final
python training/compare_vlm_readout.py spatial-final/readout-audit readout-summary.json \
  --refinement spatial-final/patch-results --acquisition spatial-final/readout-results/acquisition.json \
  --replay-control --own-misses spatial-final/self-results
~~~

**Run the physics experiments or refit the models.** The 112-episode dataset combines 16 earlier demonstrations and 96 wider training scenes. [Dataset and access](../teacher/aux_data.md)

The source simulator and V3 weights have the access requirements in the project reproduction guide. The release supplies the new lessons, trained adapter deltas, readout weights, fixed motor coefficients and trial records. Run from the repo root using the pinned GR00T LeRobot 0.7.0 environment and simulator dependencies. Put the expanded 112-episode LeRobot dataset at the path supplied as DATA. Set V3 to the absolute V3 checkpoint directory. The parent weight SHA-256 is 9de2b282469d38d934a2ae8a9652a95fd8bf95dc2a7c9f3c22d414035cb81422. [Setup](reproduction.md) · [Training archive and per-trial results](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/native-pairs-v1)

~~~sh
export PYTHONPATH="training:teacher:src:upstream/simulator/src:$PYTHONPATH"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python training/native_pair_model.py "$V3" "$DATA" pairs bank.pt
python training/native_pair_model.py "$V3" "$DATA" corrections corrections.pt --corrections-only
for arm in ordinary paired; do
  weight=0
  if [ "$arm" = paired ]; then weight=1; fi
  python training/train_native_pairs.py "$V3" bank.pt "$arm" --weight "$weight"
  python training/train_native_pairs.py "$V3" bank.pt "$arm-r2" --weight "$weight" \
    --previous "$arm" --corrections corrections.pt --steps 160
done
python teacher/eval_native_pairs.py "$V3" native-audit --comparison .
python training/compare_native_pairs.py native-audit native-summary.json --adapters .
~~~

To score the published visual weights, unpack the readout archive in the working directory and keep its directory structure. Each command includes the complete home-start physics simulation. The frozen-test route uses the saved checkpoints directly.

~~~sh
python training/vlm_spatial_readout.py "$V3" . motor96.npz readout-audit --frozen-test
python training/vlm_patch_refinement.py evaluate "$V3" motor96.npz readout-audit patch-results
python training/vlm_patch_refinement.py evaluate "$V3" motor96.npz readout-audit patch-results --replication
python training/vlm_patch_refinement.py evaluate "$V3" motor96.npz readout-audit patch-results --replay-control
python training/vlm_patch_refinement.py evaluate "$V3" motor96.npz readout-audit self-results --own-misses
python training/compare_vlm_readout.py readout-audit readout-summary.json --refinement patch-results \
  --acquisition readout-results/acquisition.json --replay-control --own-misses self-results
~~~

To refit from the released training views, use fresh output directories. The first command runs acquisition and physically verifies each coordinate lesson. The patch head trains on the original recorded views associated with those accepted layout IDs.

~~~sh
python training/vlm_spatial_readout.py "$V3" readout motor96.npz readout-run
python training/vlm_patch_refinement.py fit "$V3" readout readout-run/acquisition.json refit
python training/vlm_patch_refinement.py fit "$V3" readout readout-run/acquisition.json refit --replay-control
~~~

To replay the final self-correction experiment, supply the released 64 acquisition verdicts, initial patch head and motor weights. This command verifies the teaching views and post-clearing state before training its continuations.

~~~sh
python training/refiner_self_correction.py "$V3" readout patch-results motor96.npz self-refit
python training/vlm_patch_refinement.py evaluate "$V3" motor96.npz readout-audit self-refit --own-misses
~~~
