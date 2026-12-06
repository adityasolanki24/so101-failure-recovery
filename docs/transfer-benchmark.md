# GR00T retraining, longer tasks and transfer to a Sawyer arm

[Interactive results](https://adityasolanki24.github.io/so101-failure-recovery/transfer-benchmark.html) · [Per-episode scorecard](evidence/native-transfer/scorecard.json) · [Weights, demonstrations and actions](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/native-transfer-v1)

```mermaid
flowchart LR
    L[Verified SO-101 teacher actions] --> N[Fit GR00T's six native motor outputs]
    L --> W[Fit a separate waypoint head]
    N --> A[GR00T issues all six motor commands]
    W --> H[Original V3 acts for 40 ticks, then the head drives]
    A --> S[Judge the physical SO-101 outcome]
    H --> S
    D[Public Sawyer expert demonstrations] --> R[Fit the same waypoint method for each Sawyer task]
    R --> E[Evaluate on held-out Meta-World starts]
    V[Released Meta-World SmolVLA] --> E
    R --> C[Choose one policy per task on separate calibration starts]
    V --> C
    C --> E
```

## Benchmark outcomes

The strongest result was on known Sawyer tasks. Combining the fitted waypoint policy with the frozen released SmolVLA completed **322 of 500** starts. SmolVLA alone completed **277**. Choosing a single policy for each task using five separate calibration starts added 51 successes and lost six. The paired gain was **9.0 percentage points**, with a 95% task-bootstrap interval of **+3.4 to +15.6**. The selector used the waypoint student on 14 tasks and SmolVLA on 36. The method uses this extra calibration budget and knows the task identity at deployment.

| Sawyer method | Successes / 500 | Success rate |
| --- | ---: | ---: |
| Published scripted experts with full simulator state | 493 | 98.6% |
| SmolVLA or waypoint student, chosen per task | 322 | 64.4% |
| Waypoint student alone | 300 | 60.0% |
| SmolVLA or absolute-waypoint student, same selection budget | 285 | 57.0% |
| Published SmolVLA alone | 277 | 55.4% |
| Absolute-waypoint student alone | 189 | 37.8% |

All 50 students received 12 successful task-specific demonstrations. The standalone waypoint model won 19 tasks, tied 16 and lost 15 against SmolVLA. Its **+4.6-point** aggregate advantage has a task-bootstrap interval of **−3.2 to +13.0**. Against its own matched absolute-waypoint control, it gained **22.2 points** (interval **+15.8 to +28.6**). This provides evidence that using the object as a movement reference helped. With identical selection budgets, the waypoint-based combination beat the absolute-waypoint combination by **7.4 points** (interval **+2.2 to +13.8**).

The policies had different strengths. The waypoint student won stick pushing **10/10 versus 0/10** and dial turning **9/10 versus 2/10**. SmolVLA won ordinary pushing **7/10 versus 2/10** and reaching behind a wall **10/10 versus 5/10**. These are results from one simulator and camera setup. They support using a calibrated specialist alongside a general policy for known tasks. Whether failure-triggered retraining alone improves a backbone across tasks remains open.

## What changed in GR00T

The native parent is the project's V3 fine-tune of the public SO-101 GR00T checkpoint. We also ran the original Hugging Face weights with their saved normalization and original number of flow steps. To operate in our workcell we used its overhead and wrist camera inputs, pointed its base-model dependency at the local copy and supplied six joint channels. Every checkpoint used the same fixed noise tensor at inference. [Original SO-101 weights](https://huggingface.co/hqfang/groot-so100_101) · [V3 weights](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/native-v3-parent) · [Camera and weight preparation](../training/prepare_transfer_baselines.py)

We taught two copies of V3 from the prior experiment's two independent banks. Those SO-101 labels came from Astra-authored programs run through the ASPIRE teacher. This weight update reused the verified trajectories. The Sawyer study used Farama's scripted experts as its teachers. One copy received 32 trajectories that included the first 40 commands from a native miss and ended with a successful teacher takeover. The other received 32 successful demonstrations from fresh homes. We replayed each trajectory in MuJoCo, collected a native hidden vector for each valid action slot in a 40-command window every 20 commands, and trained the last six outputs of the SO-101 motor decoder. That changes 6,144 weight values and six biases. [Earlier teaching experiment](landmark-learning.md) · [Native fitting code](../training/transfer_native_fit.py)

For a frozen hidden vector $h$, original prediction $a_0$ and demonstrated action $a^*$, the new prediction is $a_0+h\Delta W+\Delta b$. We minimized squared error against $a^*-a_0$, penalized the size of $\Delta W$ in standardized coordinates, and gave a second squared-error term half weight. The second term fits the difference between differently colored goals at matched skill and tick. We selected the ridge penalty on the second demonstration bank and refit on the union. Every native training comparison uses a one-step solver. The hybrid keeps V3's original solver and switches after its first chunk to a separately trained task-specific recovery head.

On the demonstration bank used for penalty selection, normalized action MSE fell from **0.04064 to 0.01437** for takeover lessons and from **0.04278 to 0.01270** for fresh lessons. These errors measure predicted movements on recorded teacher trajectories. The teacher-off tests below measure whether the robot can produce the grip, placement or push from home.

The full-trajectory correction fit also imitated V3's own 40 commands before the teacher took over. We tested whether that choice explained the failure. A second fit used the same 32 episodes and regression objective with only windows starting at or after the teacher handoff. Four additional layouts supplied 24 skill/color cases. On each case every branch inherited exactly the same 40 original V3 commands and the same physical state. Each native branch saw the same first post-handoff camera pair. This allowed the updated decoder to act from the kind of state that generated its training examples. [Teacher-only fit and matched handoffs](../training/transfer_native_takeovers.py)

On these 24 matched handoffs, native V3 completed **0/24**, the full-trajectory native update **0/24**, the teacher-actions-only update **0/24**, and the external recovery head **22/24**. The teacher-only update still reduced demonstration action MSE from 0.04753 to 0.01572. Removing the failed prefix from the training targets and evaluating at the handoff did not rescue task success in this test.

## Longer SO-101 trials

Six new layouts contributed 36 single-command episodes and 12 two-stage episodes. An independent six layouts contributed 12 three-stage episodes. In the three-stage sequence the robot must push A, place B in the bowl, then pick and hold A. Both choices of target color are represented. Two-stage sequences require both stage verdicts and both objects to remain at their final goals. The third instruction about A supersedes its earlier position goal. Every chain runs continuously for 300 control ticks per stage. A scheduler supplies the next instruction to every policy at the same deadline. This tests physical sequencing with supplied subgoals. Autonomous decomposition of a novel instruction is an open question.

The evaluator independently replayed every policy's six recorded motor commands at every tick from the original initial state. The three-stage comparison shares the exact first camera exposures across all five policies. The primary comparison shares initial physics, with separately rendered cameras. The hybrid parses the three named skills and two colors and uses the arm's kinematics. The pick gate requires bilateral contact and 30 mm of lift for 0.4 seconds. Placement requires a prior bilateral lift, release into the bowl and an open gripper. A push must travel 30 mm in the instructed direction and stay within the lateral and lift tolerances. [Evaluator and final-goal checks](../training/transfer_so101.py) · [Task definitions](../teacher/continual_tasks.py)

Across the 60 home-start trials, the public SO-101 GR00T checkpoint, project V3, takeover-trained native weights, and fresh-demo native weights each completed **0/60**. This measures their transfer to our two-camera workcell. The hybrid completed **33/36 single tasks**, **6/12 two-stage tasks** and **2/12 three-stage tasks**. It pushed the first block on all 12 three-stage episodes. During placement, it displaced another block beyond tolerance on nine layouts and timed out on one. Both placements that passed led to successful final picks. Median peak lift during the 12 single-task picks was 58.6 mm for the hybrid and 0 mm for the full-trajectory native takeover fit. These traces show where the longer sequences broke down. [Watch the first two- and three-stage trial](evidence/native-transfer/so101-chains.mp4)

## A different arm and 50 different tasks

All 50 public Meta-World v3 task names entered the benchmark. Each has ten held-out randomized starts and a 500-step limit. The official environment decides success. Every method received an identical initial RGB frame on each start. We pinned Meta-World 3.1.2 and MuJoCo 3.3.0. This is a matched evaluation under our protocol. Scores from other evaluation distributions require a separate comparison. [Farama benchmark definitions](https://metaworld.farama.org/benchmark/benchmark_descriptions/) · [LeRobot environment](https://huggingface.co/docs/lerobot/metaworld)

| Policy | Training and information available during execution |
| --- | --- |
| Waypoint student | Up to the first 12 successful public expert demonstrations per task. A ridge model estimates the initial object reference from a downsampled camera frame. The action generator receives the task identity, the estimated reference and robot control constants. |
| Absolute-waypoint control | Identical demonstrations, normalized trajectory phases, median gripper commands and servo. Each phase uses the mean demonstrated world position. |
| SmolVLA | Frozen public Meta-World checkpoint. Uses the released image and state processors, canonical task prompt, camera images and current four-component robot state to generate action chunks. |
| Scripted expert | Official public, task-specific reference controller. Reads full simulator state while acting. It also supplied the students' training labels. |

For each temporal phase, each waypoint coordinate has the form $b+s\hat{p}$, where $\hat{p}$ is the camera estimate of the reference coordinate. The slope $s$ is the fitted covariance divided by variance, clipped to $[0,1]$. Values near one follow the object. Values near zero stay close to a fixed world position. The 32 phases are interpolated over the median demonstration length. On Sawyer, a single initial estimate drives the trajectory. The SO-101 hybrid and this port share the waypoint fitting principle. They use different action interfaces and different trained weights. [Waypoint implementation](../training/landmark_policy.py) · [Sawyer rollout](../training/transfer_metaworld.py) · [Released SmolVLA](https://huggingface.co/lerobot/smolvla_metaworld) · [Farama experts](https://github.com/Farama-Foundation/Metaworld)

We also calibrated a task-level policy selector. Each task has five additional layouts shared by both frozen candidates. Select the waypoint student if it wins more calibration episodes. Ties keep SmolVLA. The comparison selector applies the identical rule to SmolVLA and absolute waypoints. The selection is fixed before deployment on a test layout. The combined test score uses the selected candidate's exact recorded actions. An independent simulation replays a predetermined selected trace per task. This measures the value of choosing a policy for a known task, with five calibration outcomes per candidate and task. [Selection and matched control](../training/transfer_routing_audit.py)

## Moving a trained skill to an unseen wall variant

Five public task names have both a wall-free version and a version with an obstacle. We used the names to map every wall version to its corresponding wall-free student. The camera model, movement parameters and duration were copied byte for byte. The source-only student received zero demonstrations and zero calibration trials from the target variant. Each of the five targets used ten further unseen layouts. An independently trained target-specific student, SmolVLA and the published expert faced identical initial observations. The released VLA was trained for the Meta-World suite, so the zero-target-demonstration condition applies specifically to our transferred student. [Task mapping, model hashes and evaluator](../training/transfer_unseen_variants.py)

The wall-free student completed **16/50** episodes, the target-trained student **36/50**, frozen SmolVLA **39/50**, and the privileged experts **50/50**. Top-down button pressing transferred on all ten layouts. The wall-free push policy failed every layout, while the separately trained wall-push policy and SmolVLA each completed all ten. These results distinguish repeatability on new starts of a known task from transfer to a changed task.

## Teaching from misses on six Sawyer tasks

We first tested drawer opening, door opening, faucet closing, hammering, peg insertion and assembly using a separate 12-demonstration training bank per task. An initial setup used a common nominal hand position. The environment specifies a different starting hand position for faucet closing and hammering. We corrected the servo to use each environment's documented home, repeated acquisition and ran confirmation on a fresh seed range.

On the corrected first 96 trials, the waypoint policy completed 65 tasks, SmolVLA completed 50 and the public expert completed 95. On 96 new starts the respective scores were **61, 56 and 95**. The five-episode margin over SmolVLA in the second cohort has a wide task-bootstrap interval. Peg insertion scored 0/16 for the student on both cohorts. Assembly fell from 2/16 to 0/16.

The intervention collected up to eight successes from teacher takeovers during the student's own failed acquisition attempts for each task. Every admitted trajectory passed physical replay. The fresh branch received the same number of additional successful demonstrations from different homes. This produced 17 new lessons per branch, distributed across hammer (one), peg insertion (eight) and assembly (eight). On confirmation the unchanged student scored **61/96**, the takeover-trained student **61/96**, and the fresh-demo student **62/96**. Teaching from failures changed **zero individual outcomes** in the takeover branch. [Teaching implementation](../training/transfer_metaworld_corrections.py) · [Matched six-task replays](evidence/native-transfer/metaworld.mp4)

## Reproduce

Use the project's existing Linux/CUDA LeRobot and SO-101 simulation environment, including the local GR00T base-model assets and the V3 parent. Add the repository's `training`, `teacher` and `src` directories to the Python path. Use an isolated Meta-World 3.1.2 / MuJoCo 3.3.0 installation for the Sawyer commands. The full archive includes the training receipts, actual weight deltas, fitted heads, first exposures, evaluation controls and scores. The Hugging Face model and processor digests are in `sources/`. [Original environment](continual-run-tracker.md#running-the-study) · [Native teacher bank](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/continual-landmark-v1) · [Pinned protocol](../training/transfer_benchmark_protocol.json)

The released `native-transfer-study.zip` is 405,486,770 bytes. Its SHA-256 is `34595a0d924966f8f77a9121046335de045d3a73b65cafd8727ef1a00810f0f3`.

Set `PRIOR` to the earlier archive's extracted `run` folder, `V3` to the reconstructed V3 checkpoint directory and `LAB` to a new absolute output directory. Run from the repository root.

```bash
P=training/transfer_benchmark_protocol.json
R="$LAB/run"
mkdir -p "$R"
python training/prepare_transfer_baselines.py "$LAB" "$V3"
python training/transfer_native_fit.py "$PRIOR" "$V3" "$R"
for stages in "" "--three-stage"; do
  python training/transfer_so101.py "$PRIOR" "$V3" "$R" "$P" parent hybrid misses uniform $stages
  python training/transfer_so101.py "$PRIOR" "$LAB/public-two-camera" "$R" "$P" public $stages
done
python training/transfer_native_takeovers.py "$PRIOR" "$V3" "$R" "$P"
python training/transfer_audit.py "$P" "$R" so
```

The full-suite commands below use independent training, calibration and test seeds. Raw JSON records include task, seed, observation hash, action length and final outcome. The full-suite audit checks every first observation and replays one predetermined test trajectory for every available method and task. Differences compare matched episodes. The 95% percentile intervals resample whole tasks, or whole layouts for SO-101, over 20,000 resamples. These intervals describe variation across the units in this protocol.

```bash
for mode in frames students expert smolvla; do
  python training/transfer_full_metaworld.py "$P" "$R" "$LAB" "$mode"
done
python training/transfer_full_audit.py "$P" "$R"
for mode in frames rgb-landmark absolute smolvla; do
  python training/transfer_router.py "$P" "$R" "$LAB" "$mode"
done
python training/transfer_routing_audit.py "$P" "$R"
python training/transfer_unseen_variants.py "$P" "$R" "$LAB"
```

To reproduce both six-task cohorts and assemble the complete release, use these paths. The first six-task released policies' traces are kept under `metaworld/`. The adapted student branches are under `calibrated/`.

```bash
for arm in expert smolvla; do
  python training/transfer_metaworld.py "$P" "$R/metaworld" "$arm" --assets "$LAB"
done
for arm in fit rgb-landmark state-landmark absolute; do
  python training/transfer_metaworld.py "$P" "$R/calibrated/metaworld" "$arm" --assets "$LAB"
done
python training/transfer_metaworld_corrections.py "$P" "$R/calibrated"
python training/transfer_matched_camera.py "$P" "$R/calibrated" "$LAB" frames before takeovers fresh absolute expert smolvla
python training/transfer_audit.py "$P" "$R" meta
python teacher/render_transfer_trials.py "$R" "$P" "$R/metaworld.mp4"
python teacher/render_transfer_chains.py "$R" "$P" "$R/so101-chains.mp4"
python training/package_transfer_study.py "$LAB" "$P" "$LAB/native-transfer-study.zip"
```
