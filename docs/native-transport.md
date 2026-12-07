# Can GR00T learn the movement from a grasp to the bowl?

This study tests whether teaching the motor decoder from the arm position its own pickup produces helps it place the red block. The SO-101 runs in simulation. It receives two RGB camera views, six joint readings and a language instruction. The starting policy is the project's trained GR00T pick checkpoint. [Checkpoint provenance](native-decoder-learning.md) · [Frozen comparison protocol](../training/native_transport/transport-protocol.json)

## What went wrong with the previous update

On the original cloud simulator we replayed all 32 verified demonstration layouts from the previous placement study. At the two native camera-query boundaries, we spliced together the commands originally executed by the teacher and by the student. A recorded command sequence that ended early held its final command when a counterfactual required additional ticks. These open-loop interventions test the physical effect of the commands. The mixed controllers receive no new observations. [Previous closed-loop study](native-retention.md) · [Replay code](../training/native_transport/diagnose.py)

| Command source, ticks 0–31 / 32–191 / 192–299 | Lifted with both jaws | Placed |
| --- | ---: | ---: |
| Teacher / teacher / teacher | 32/32 | 32/32 |
| Student / student / student | 10/32 | 0/32 |
| Student / teacher / teacher | 32/32 | 32/32 |
| Teacher / student / teacher | 10/32 | 3/32 |
| Teacher / teacher / student | 32/32 | 3/32 |

The robot's jaw midpoint first differed from the teacher's by more than 5 mm for four consecutive ticks at a median of tick 5. Despite that early difference, the teacher's remaining commands recovered every placement. Giving the student only the middle window cost 22 lifts. Giving it only the final window preserved all 32 lifts and lost 29 placements. Both parts of the motion needed attention.

## The new training loop

1. Run the established native **pick** behavior through tick 192. A pick-only request continues to use the original weights. A placement request switches to a **place** instruction for the final 108 ticks, with one camera observation at the switch.
2. On training layouts, let the unchanged final movement attempt placement. For each miss, replay the identical pickup commands and verify the full simulator-state hash at the switch. A calibrated scripted teacher can then demonstrate transport, lowering and release. The teacher receives the bowl coordinates. Only a successful physical replay on the deployed action clock becomes a lesson.
3. Fit 512 available hidden units in the native motor decoder on the first eight verified corrections in each independent bank. Each of the 27 deployed action tokens has a six-joint target. If the parent predicts $a_0(x)$ and the teacher supplies $a^*$, the fitted residual is $f(x)=\operatorname{ReLU}(xW+b)V$. We minimize the mean squared error of $a_0(x)+f(x)-a^*$ over the 216 tokens in each bank. During deployment the changed weights run only for the final placement query.
4. Freeze both banks before scoring 64 new layouts. Give each controller the same starting layout and the same physical handoff within each layout. The judge requires a bilateral lift of at least 30 mm, an open-jaw release within 32 mm of the randomized bowl center, and 0.4 s of settling. Displacing a distractor by more than 25 mm fails the trial.

The two explicitly routed native controls use the unchanged parent or the preceding study’s whole-episode correction weights at the same switch. A separate controller plays the same bank-specific mean demonstration on every layout. The calibrated teacher gives a measure of what its tool can complete from those handoffs. The direct native pick and place instructions are also scored from home. Comparing the trained suffix to the routed parent measures the contribution of the update. Comparing it to the mean tests whether this task rewards an input-dependent motor policy.

## Reproduction

Use the same Linux simulator, GR00T environment and restored native pick checkpoint as the preceding study. Set `PICK` to that checkpoint, `ARCHIVE` to the preceding study's ZIP, `PRIOR` to its extracted `run` directory and `OUT` to a new study directory. The prior archive supplies both independently fitted control heads. [Environment and checkpoint](native-retention.md) · [Prior release](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/native-retention-v1)

```bash
export PYTHONPATH="$PWD/training/native_retention:$PWD/training:$PWD/teacher:$PWD/src:$PWD/upstream/simulator/src:$PYTHONPATH"
D=training/native_transport
mkdir -p "$OUT"
python "$D/diagnose.py" "$ARCHIVE" "$OUT/phase-swaps.json"
python "$D/handoff.py" "$PRIOR" "$OUT/pilot.json"
python "$D/transport.py" "$PICK" "$PRIOR" "$OUT"
python "$D/transport_audit.py" "$OUT"
python "$D/transport_video.py" "$OUT"
```
