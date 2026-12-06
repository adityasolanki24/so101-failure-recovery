# Visual feedback during placement

Can a robot learn more from demonstrations of its own failed placements than from the same number of demonstrations on fresh starts? We tested two independently trained pairs of placement controllers in the simulated SO-101 workcell. [Paired results and video](https://adityasolanki24.github.io/so101-failure-recovery/transfer-benchmark.html#placement-feedback) · [Individual trials](evidence/placement-feedback/scorecard.json) · [Source and raw evidence](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/placement-feedback-v1)

## Results on the held-out placement task

| Controller | Training run A, out of 32 | Training run B, out of 32 | Total, out of 64 |
| --- | ---: | ---: | ---: |
| Original head after 40 native commands | 3 | 3 | 6 |
| Original head from stage start | 0 | 0 | 0 |
| Four-demo parent after six native commands, repeated images | 3 | 3 | 6 |
| Same four-demo parent from stage start, repeated images | 22 | 22 | 44 |
| Added lessons from misses, repeated images | 22 | 25 | 47 |
| Added fresh lessons, repeated images | 20 | 23 | 43 |
| Four-demo parent, one image | 28 | 27 | 55 |
| Same miss-trained weights, one image | 25 | 30 | 55 |
| Same fresh-trained weights, one image | 30 | 29 | 59 |

The primary comparison gained six successes and lost two when teaching from misses replaced fresh teaching. The difference was **+6.25 percentage points**, with a paired 95% interval of **−1.56 to +14.06**. Both independently trained pairs favored corrections by two starts, but the interval included zero. The experiment did not meet the prespecified replication criterion for an advantage from targeting failures.

**Handoff timing had a larger effect.** With identical four-demo weights, handing off immediately gave 44/64 and waiting six native commands gave 6/64. Thirty-eight placements changed from failure to success and none regressed. The 95% interval for the improvement was **+48.4 to +70.3 points**. Moving the original head earlier by itself scored 0/64. These results support combining the earlier handoff with the newly trained placement approach. The study does not isolate every individual motion in that approach.

**Repeated visual updates reduced placement success in this implementation.** With the correction-trained weights, keeping the first target estimate gave 55/64 compared with 47/64 after repeated updates. With the fresh-trained weights, keeping the first estimate gave 59/64 compared with 43/64. Sixteen placements regressed and none improved in that fresh-trained comparison. The experiment tests a centroid-based update during approach. It does not establish that feedback from a more capable visual estimator would have the same effect.

## Finishing all three instructions

With the same four-demo weights, the immediate handoff finished **39/64** full sequences, compared with **7/64** after six native commands. That changed 34 failures to successes and lost two successes, a gain of 50.0 percentage points (95% paired interval +35.9 to +62.5). The previous 40-command hybrid also completed 7/64.

With eight additional demonstrations, the correction-trained controllers finished **21/32 and 23/32** sequences. The fresh-trained controllers finished **17/32 and 22/32**. That is **44/64 versus 39/64**, with a 95% paired interval of **0.0 to +15.6 points** for the difference. With a single camera observation, the equivalent systems completed **52/64 and 55/64**, respectively. The primary result and these controls give us reason to keep the earlier handoff and stop this failure-selection experiment under its prespecified decision rule.

The placement and full-chain counts answer different questions. The placement outcome checks that the first block still satisfies its push goal at tick 600. The chain checks all three stage gates in order and requires that the final pick holds the first block while the second stays in the bowl at tick 900. A run can therefore pass the chain even if the first block was outside the push goal at tick 600. [All nine controllers and individual verdicts](evidence/placement-feedback/scorecard.json)

## Why the handoff changed

In the earlier 12 push–place–pick sequences, the hybrid passed the first push 12 times and the full chain twice. We replayed its original motor commands against the original judge. In all nine placements scored as moving another block, the pushed block crossed the 25 mm collateral-motion limit on the **third command** of the placement stage. The remaining failed placement timed out. The earlier recovery head took control after 40 commands. [Earlier benchmark](transfer-benchmark.md) · [Timing diagnostic](../training/placement_feedback/diagnose.py)

The initial protocol shortened the native opening to six commands. The teacher could produce zero verified examples in the first eight red-target starts of each training run. On the first development layout, replaying three native commands displaced the previously pushed block by 31.4 mm. Holding the current command displaced it by less than 0.1 mm, and a vertical lift displaced it by 0.1 mm. This was a paired physical intervention from the same state.

We recorded an amendment before scoring either test cohort. The new placement head starts when the placement instruction arrives. Two controls give the same four-demo head six native opening commands and the original frozen head zero native opening commands. The test layouts, gate thresholds, demonstration budget and decision rule stayed fixed. [Initial protocol](../training/placement_feedback/protocol-initial.json) · [Amended protocol](../training/placement_feedback/protocol.json)

## What the robot learns

The two training runs use disjoint layouts. Each placement parent learns from four successful demonstrations, two of each target color. Training from misses then screens the parent's own placements on additional layouts. The teacher returns to the actual state at the placement decision on a failed rollout and demonstrates a successful continuation. Fresh teaching uses the same teacher after a real push on different layouts, without using the student's result to select them. Each branch gets eight successful examples, four per color, and keeps its four base examples.

The teacher runs the earlier Astra-authored ASPIRE placement program with an added kinematic lift before the arm moves sideways. Both branches fit the same Cartesian waypoint and camera model. Every accepted teacher trajectory must reproduce the placement and preserve the push in a second physics execution. Trained parameters include the mapping from image pixels to target position and the reference-frame weight and offset of each waypoint coordinate. [Teacher and fitting](../training/placement_feedback/train.py) · [Waypoint regression](../training/landmark_policy.py)

The student reads the overhead RGB camera every six commands during placement, or every 0.2 simulated seconds. During the open-gripper approach, it updates the target's estimated table position when the named block is visible and the estimate is within 25 mm of the previous one. It fixes the table reference after closing the gripper, so lifting a block does not move its intended grasp point. Each single-observation control executes the exact same fitted weights and reads the target once after clearance. [Feedback controller](../training/placement_feedback/controller.py)

The native GR00T V3 weights remain frozen throughout this experiment. V3 issues the opening for the first push and for the final pick. The existing learned push and pick heads complete those stages. The revised placement heads are separate task-specific policies. The scheduler gives every system the same three instructions, 300 ticks apart, without a reset.

## Evaluation and decision rule

For each independent training run, 16 new geometries with both color orders give 32 matched starts per controller. The primary outcome requires a successful first push, a verified placement of the other block, and both objects still satisfying their goals at tick 600. The full-chain outcome requires the original three stage gates plus the final hold and bowl position at tick 900. Each candidate's last pickup is generated from its actual resulting state. The three-stage test includes every scheduled start, including an unsuccessful first push if it occurs.

The comparison passes only if corrections beat fresh teaching in **both** independent runs and the lower endpoint of the pooled 95% paired bootstrap interval exceeds zero. The bootstrap resamples whole layouts separately within each training run. Colors on one layout stay together. This interval measures layout variability conditional on the two fitted pairs. It does not estimate variability over robots, camera setups or arbitrary tasks. [Evaluation](../training/placement_feedback/evaluate.py) · [Paired audit](../training/placement_feedback/audit.py)

## Reproduction

The [raw study archive](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/placement-feedback-v1) is 15,481,617 bytes. Its SHA-256 is `934683ff69cd7efbb8d4f2441f4d689fdc59f88ccbdaa6e946cdfb646746b074`.

To inspect the outcomes without running the simulator, extract the release and open `published.json`. Each row identifies the training run, layout, color order and controller. `primary` records both goals at the end of placement. `chain` records the full three-stage verdict. Run this Python snippet in the extracted directory to count complete sequences directly from the individual verdicts.

```python
import json
from pathlib import Path

study = json.loads(Path("published.json").read_bytes())
for arm in study["protocol"]["arms"]:
    trials = [row for row in study["rows"] if row["arm"] == arm]
    print(arm, sum(row["chain"] for row in trials), "/", len(trials))
```

Use the environment and reconstructed V3 checkpoint from the preceding benchmark. The previous landmark-learning archive contains the frozen skill heads. The new release contains the actual ASPIRE source, both protocols, the native opening commands on each layout, each fitted sensor and head, the acquisition and teaching tapes, all test actions, replay checks and the run journal. [Environment and model sources](transfer-benchmark.md#reproduce) · [Frozen push and pick heads](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/continual-landmark-v1)

From the repository root, put the repository's `training`, `teacher` and `src` directories on the Python path. Set `V3` to the verified native checkpoint folder, `PRIOR` to the extracted landmark `run` directory, `TEACHER` to the new archive's `source/program.py`, and `OUT` to a new output location. The following commands reproduce the amended experiment. Fit and test commands for the two banks may run independently once their input trajectories exist.

```bash
D=training/placement_feedback
P="$D/protocol.json"
python "$D/contexts.py" "$P" "$OUT" "$PRIOR" "$V3"
for bank in a b; do
  python "$D/train.py" "$P" "$OUT" "$TEACHER" "$bank"
  python "$D/evaluate.py" "$P" "$OUT" "$PRIOR" "$V3" "$bank"
done
python "$D/evaluate.py" "$P" "$OUT" "$PRIOR" "$V3" chains
for bank in a b; do
  python "$D/verify_pick.py" "$P" "$OUT" "$bank"
done
python "$D/audit.py" "$P" "$OUT"
python "$D/render.py" "$P" "$OUT" "$OUT/comparison.mp4"
```
