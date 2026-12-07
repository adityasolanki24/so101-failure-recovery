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

```mermaid
flowchart LR
    H[New layout] --> P[Native GR00T pick commands]
    P --> S[Tick 192 · two camera images and six joint readings]
    S --> B[Original placement commands]
    B -->|Miss during training| R[Replay the identical pick to tick 192]
    R --> T[Teacher transports and releases the block]
    T -->|Physical replay succeeds| D[8 corrections × 27 six-joint targets]
    D --> W[Fit native placement weights]
    S --> N[Native placement query]
    W --> N
    N --> J[Judge lift, release and settling]
```

1. Run the established native **pick** behavior through tick 192. A pick-only request continues to use the original weights. A placement request switches to a **place** instruction for the final 108 ticks, with one camera observation at the switch.
2. On training layouts, let the unchanged final movement attempt placement. For each miss, replay the identical pickup commands and verify the full simulator-state hash at the switch. A calibrated scripted teacher can then demonstrate transport, lowering and release. The teacher receives the bowl coordinates. Only a successful physical replay on the deployed action clock becomes a lesson.
3. Fit 512 available hidden units in the native motor decoder on the first eight verified corrections in each independent bank. Each of the 27 deployed action tokens has a six-joint target. If the parent predicts $a_0(x)$ and the teacher supplies $a^*$, the fitted residual is $f(x)=\operatorname{ReLU}(xW+b)V$. We minimize the mean squared error of $a_0(x)+f(x)-a^*$ over the 216 tokens in each bank. During deployment the changed weights run only for the final placement query.
4. Freeze both banks before scoring 64 new layouts. Give each controller the same starting layout and the same physical handoff within each layout. The judge requires a bilateral lift of at least 30 mm, an open-jaw release within 32 mm of the randomized bowl center, and 0.4 s of settling. Displacing a distractor by more than 25 mm fails the trial.

The two explicitly routed native controls use the unchanged parent or the preceding study’s whole-episode correction weights at the same switch. A separate controller plays the same bank-specific mean demonstration on every layout. The calibrated teacher gives a measure of what its tool can complete from those handoffs. The direct native pick and place instructions are also scored from home. Comparing the trained suffix to the routed parent measures the contribution of the update. Comparing it to the mean tests whether this task rewards an input-dependent motor policy.

## Reproduction

### Secondary camera intervention

Before opening the held-out results, we specified a test of how much the new movement depends on seeing the bowl. At tick 192, render the same scene and robot state with the bowl at the farthest admissible point on a 7 by 15 grid over its original sampling range, keeping at least 75 mm of clearance from each block's starting location. Feed the altered images to the frozen placement head and execute its commands in the original physical scene. Score both conditions on all 64 layouts, counting any pre-handoff termination identically. For homes reaching the query, also measure the change in the jaw midpoint at tick 252 projected toward the displayed alternative bowl. The success comparison measures how much correct visual information helps. The projection is a separate measure of whether the robot moves in the displayed direction.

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
python "$D/deploy.py" "$PICK" verify "$OUT"
```

To run one uninterrupted placement from the release, pass one head and one layout to the deployment entry point. The controller reads the cameras and joint state at ticks 0, 32 and 192 and executes directly in one simulator instance.

```bash
python "$D/deploy.py" "$PICK" place "$OUT/models/a/native.pt" "$OUT/test/a/0/new_fit.json"
```
