# Can GR00T learn the movement from a grasp to the bowl?

This study tests whether teaching the motor decoder from the arm position its own pickup produces helps it place the red block. The SO-101 runs in simulation. It receives two RGB camera views, six joint readings and a language instruction. The starting policy is the project's trained GR00T pick checkpoint. [Checkpoint provenance](native-decoder-learning.md) · [Frozen comparison protocol](../training/native_transport/transport-protocol.json)

## Results

**Using the visible bowl to set the destination produced 14 placements on 32 reserved layouts.** The same learned path aimed at the mean training destination placed zero. All 14 were gains on identical starting grasps, with eight in bank A and six in bank B. The paired difference was **+43.8 percentage points** (stratified bootstrap 95% interval **+28.1 to +59.4**, exact paired two-sided *p* = 0.000122). This met the secondary study's criteria in both banks. [Reserved trials and comparisons](evidence/native-transport/frame-scorecard.json) · [Matched examples](evidence/native-transport/frame-comparison.mp4)

| Controller after GR00T pickup | Reserved bank A | Reserved bank B | Total |
| --- | ---: | ---: | ---: |
| Learned path toward the visually localized goal | 8/16 | 6/16 | **14/32** |
| Identical controller toward a fixed goal | 0/16 | 0/16 | 0/32 |
| Newly trained native placement head | 0/16 | 0/16 | 0/32 |
| Original native placement head | 0/16 | 0/16 | 0/32 |
| Calibrated transport teacher | 5/16 | 2/16 | 7/32 |

The visual controller succeeded on every reserved layout where this particular teacher succeeded and on seven additional layouts. The teacher contributed the successful training trajectories. Its fixed program supplied joint targets sampled on the native four-tick clock. The goal-relative controller recomputed inverse kinematics at every tick. The visual controller fitted its path and gripper timing to physical replays of those trajectories. This comparison covers one simulated task, these two fits and this teacher.

The fixed-destination comparison identifies a benefit from seeing the target. Both arms received demonstrations from misses. The value of selecting misses over an equally sized set of fresh demonstrations remains open, as does improvement across successive rounds or new tasks.

**The native retraining experiment failed its primary test.** On all 64 layouts, the new motor weights placed **0/64**, compared with **2/64** for the same pickup and instruction switch using the original weights. The paired difference was −3.1 points (95% interval −7.8 to 0.0, exact *p* = 0.50). Direct picking succeeded on **48/64** with the original pick policy. Each placement branch shared the same pickup through tick 192, and 49/64 layouts had registered a bilateral lift by then. A block could subsequently slip. Reusing the original pick policy preserves its behavior by construction. [All 448 primary replays](evidence/native-transport/scorecard.json)

| Full 64-layout comparison | Bank A | Bank B | Total |
| --- | ---: | ---: | ---: |
| Original native pick instruction, scored for picking | 24/32 | 24/32 | 48/64 |
| Original native place instruction from home | 1/32 | 1/32 | 2/64 |
| Original native weights, switch instructions after pickup | 2/32 | 0/32 | 2/64 |
| Prior whole-episode correction weights, applied after pickup | 0/32 | 1/32 | 1/64 |
| New native correction weights, applied after pickup | 0/32 | 0/32 | 0/64 |
| Fixed mean of the same motor demonstrations | 0/32 | 0/32 | 0/64 |
| Calibrated transport teacher | 12/32 | 9/32 | 21/64 |

Banks A and B screened 15 and 20 training layouts to obtain eight verified corrections each. On those 16 demonstrated grasps, the goal-relative controller placed 13 blocks and its fixed-goal control placed zero. The median error in visually locating the training bowl was 0.46 mm. The reserved-layout results above use fresh starts and count every failed pickup. [Training-home replays](evidence/native-transport/frame-revisit.json) · [Study freeze and evaluation times](evidence/native-transport/timing.json)

After reloading the saved native weights, GR00T completed **6/8 and 4/8** placements on the exact homes where it received corrections. The new native head could reproduce ten familiar placements and failed on every new layout. Fresh, uninterrupted rollouts also reproduced the full recorded motor commands for the first native test home in each bank and a successful camera-guided placement from each bank. [Reloaded policy checks](evidence/native-transport/uninterrupted.json)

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

A Windows replay of the same commands produced 31/32 all-teacher placements and 1/32 all-student placements. The original Linux worker reproduced the archived outcomes exactly, so all primary numbers use that runtime. [Linux trajectories](evidence/native-transport/phase-swaps.json) · [Windows replay and runtime](evidence/native-transport/phase-swaps-windows.json)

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
    D --> F[Fit travel fraction, height and gripper timing]
    S --> I[Locate the bowl in overhead RGB]
    I --> C[Track the learned path with joint feedback]
    F --> C
    C --> J
```

1. Run the established native **pick** behavior through tick 192. A pick-only request continues to use the original weights. A placement request switches to a **place** instruction for the final 108 ticks, with one camera observation at the switch.
2. On training layouts, let the unchanged final movement attempt placement. For each miss, replay the identical pickup commands and verify the full simulator-state hash at the switch. A calibrated scripted teacher can then demonstrate transport, lowering and release. The teacher receives the bowl coordinates. Only a successful physical replay on the deployed action clock becomes a lesson.
3. Fit 512 available hidden units in the native motor decoder on the first eight verified corrections in each independent bank. Each of the 27 deployed action tokens has a six-joint target. If the parent predicts $a_0(x)$ and the teacher supplies $a^*$, the fitted residual is $f(x)=\operatorname{ReLU}(xW+b)V$. We minimize the mean squared error of $a_0(x)+f(x)-a^*$ over the 216 tokens in each bank. During deployment the changed weights run only for the final placement query.
4. Freeze both banks before scoring 64 new layouts. Give each controller the same starting layout and the same physical handoff within each layout. The judge requires a bilateral lift of at least 30 mm, an open-jaw release within 32 mm of the randomized bowl center, and 0.4 s of settling. Displacing a distractor by more than 25 mm fails the trial.

The simulator draws the bowl as a flat, non-colliding disk. The physical score tests lifting the cube, transporting it, releasing it over the marked region and letting it settle. Real bowl walls, impacts and containment are outside the scope of this test.

The two explicitly routed native controls use the unchanged parent or the preceding study’s whole-episode correction weights at the same switch. A separate controller plays the same bank-specific mean demonstration on every layout. The calibrated teacher gives a measure of what its tool can complete from those handoffs. The direct native pick and place instructions are also scored from home. Comparing the trained suffix to the routed parent measures the contribution of the update. Comparing it to the mean tests whether this task rewards an input-dependent motor policy.

## Does the native head use the visible bowl?

Moving the displayed bowl by a median of **195 mm** changed the native arm's position by a median of **11.1 mm toward the false target** at tick 252. All 64 starts reached the camera query. Correct images yielded **0/64** successful placements at the true target and altered images yielded **1/64**. The signed movement shows some visual sensitivity. The placement scores provide no evidence of reliable goal-directed transport. [Paired camera interventions](evidence/native-transport/bowl-cue.json)

Before opening the held-out results, we specified a test of how much the new movement depends on seeing the bowl. At tick 192, render the same scene and robot state with the bowl at the farthest admissible point on a 7 by 15 grid over its original sampling range, keeping at least 75 mm of clearance from each block's starting location. Feed the altered images to the frozen placement head and execute its commands in the original physical scene. Score both conditions on all 64 layouts, counting any pre-handoff termination identically. For homes reaching the query, also measure the change in the jaw midpoint at tick 252 projected toward the displayed alternative bowl. The success comparison measures how much correct visual information helps. The projection is a separate measure of whether the robot moves in the displayed direction.

## A controller that learns the motion relative to the bowl

When the first 12 primary test layouts gave the trained native head zero placements and the teacher six, we reserved the still-unopened final 16 layouts in each bank for a separate comparison. The new controller learned from the same eight corrections per bank. The original primary protocol, weights, denominators and tests stayed fixed. [Dated secondary protocol](https://github.com/adityasolanki24/so101-failure-recovery/blob/73dc582/training/native_transport/frame-protocol.json)

At tick 192, a calibrated image template locates the white disk in the full overhead RGB image. Known camera geometry converts its center into a table coordinate. On each teaching trajectory, encoder-based forward kinematics gives the jaw position over time. For every tick, the controller fits the fraction of the distance traveled from the starting grasp to the observed bowl by least squares across the eight demonstrations. It also fits the vertical motion and averages the gripper commands. At deployment, inverse kinematics tracks the learned path using joint feedback at 30 Hz and eight ticks of position lookahead. Only the pickup runs native GR00T. This placement head uses an explicit visual feature, known geometry and a faster motor feedback loop.

For demonstration $i$, let $s_i$ be the planar jaw location at handoff, $g_i$ the visually measured bowl center and $p_i(t)$ the position reached at tick $t$. Minimizing $\sum_i\|p_i(t)-s_i-\alpha_t(g_i-s_i)\|^2$ gives

$$
\alpha_t = \frac{\sum_i (g_i-s_i)^\top (p_i(t)-s_i)}
                  {\sum_i \|g_i-s_i\|^2}.
$$

The implementation clips the fraction to $[0,1.08]$. At a new grasp $s$, the reference position is $s+\alpha_{t+8}(g-s)$ with the index capped at the end of the profile. The gripper uses the current tick’s mean demonstration command. A ridge fit accounts for differences in the initial jaw height. The matched control has identical training, kinematics and feedback, and substitutes the mean training destination for $g$. All 32 reserved layouts count, including failed grasps. [Camera and movement fit](../training/native_transport/frame_transport.py)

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
python "$D/frame_transport.py" "$OUT"
python "$D/frame_revisit.py" "$OUT"
python "$D/transport_video.py" "$OUT" --relative
python "$D/deploy.py" "$PICK" verify "$OUT"
```

To run one uninterrupted placement from the release, pass one head and one layout to the deployment entry point. The controller reads the cameras and joint state at ticks 0, 32 and 192 and executes directly in one simulator instance.

```bash
python "$D/deploy.py" "$PICK" place "$OUT/models/a/native.pt" "$OUT/test/a/0/new_fit.json"
python "$D/deploy.py" "$PICK" frame-place "$OUT/frame/a.json" "$OUT/test/a/16/new_fit.json"
```
