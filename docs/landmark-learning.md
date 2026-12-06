# Teaching GR00T a recovery head from its own misses

All experiments use the simulated SO-101 arm, three canonical instructions and two target colors. Each test starts at home. The frozen GR00T V3 policy sees both cameras, the six joint positions and the instruction through the VoLo WebSocket and issues 40 absolute six-joint commands. The new student takes over at that decision point. It clears the camera view, reads the overhead RGB image, and uses a learned sequence of Cartesian goals, gripper positions and durations. A shared low-level kinematic controller converts those goals into joint targets. The teacher is off throughout evaluation. [Replay the experiment](https://adityasolanki24.github.io/so101-failure-recovery/run-tracker.html?study=landmark&round=3&step=train) · [Watch matched trials](https://adityasolanki24.github.io/so101-failure-recovery/evidence/continual-landmark/examples.mp4)

## What transferred

V3 is the project's SO-101 fine-tune of the public `hqfang/groot-so100_101` checkpoint. Its transformer weights stayed fixed. [Checkpoint provenance](evidence/native-v3-parent.json) · [Native VLA training and flow-head derivation](native-vla-math.md)

Across 16 previously unseen physical layouts, the sequential recovery head trained from native failures finished **88/96** teacher-free attempts. Teaching the same architecture from equally many fresh home demonstrations produced **77/96**. Both branches used six verified pick lessons, four place lessons and six push lessons. The miss-trained head gained eleven successes, including nine placements, and did at least as well on each of the 16 layouts.

| Frozen policy | Pick /32 | Place /32 | Push /32 | Confirmation /48 | Replication /48 | Total /96 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native V3 | 0 | 0 | 0 | 0 | 0 | 0 |
| Sequential, verified native takeovers | 32 | 24 | 32 | 43 | 45 | **88** |
| Sequential, matched fresh home demonstrations | 30 | 15 | 32 | 38 | 39 | **77** |
| Head trained on the 15 previous pilot correction-arm lessons | 32 | 23 | 32 | 44 | 43 | 87 |
| Same head after one additional verified placement intervention | 32 | 22 | 32 | 43 | 43 | 86 |
| Same updated head using absolute waypoints throughout | 0 | 3 | 8 | 7 | 4 | 11 |

![Teacher-off task success on the original two cohorts and both independent training pairs on the new live layouts](evidence/continual-landmark/results.png)

### Does the gain survive retraining?

We rebuilt both policies from scratch with a second, disjoint bank of 16 verified demonstrations per arm. We then ran all four frozen policies through live VoLo on the same eight entirely new layouts. Each of the 192 rollouts issued its own native GR00T query from home. The four branches had identical native opening commands for each test, and every final outcome reproduced when the recorded commands were replayed in a new simulator.

| Lesson bank and training source | Pick /16 | Place /16 | Push /16 | Total /48 |
| --- | ---: | ---: | ---: | ---: |
| First bank, native misses | 16 | 9 | 16 | **41** |
| First bank, fresh homes | 15 | 7 | 16 | **38** |
| Independent bank, native misses | 16 | 8 | 16 | **40** |
| Independent bank, fresh homes | 16 | 11 | 16 | **43** |

The first training pair kept a three-success advantage on new layouts. Changing the training examples reversed that advantage by the same margin. Both fits learned pick and push. Placement remained sensitive to which demonstrations were available. These tests support the architecture's ability to acquire skills sequentially in this workcell. A repeatable advantage for targeting misses across training sets remains unestablished.

### Outcomes on the original two cohorts

The matched sequential advantage was **11.5 percentage points**. A paired bootstrap over the 16 physical layouts gave a 95% interval of **7.3 to 16.7 points**. Ten layouts favored teaching from misses and six tied. The 16 layouts share a simulator and training run. This interval measures layout variability within that setup. The starting postures also differ. The intervention arm learns from native takeovers and the control arm learns from home.

On a matched 24-attempt subset, the earlier native transformer adapter scored **0/24** when given the exact same GR00T prefix. Removing target-relative movement from the new head reduced the 96-attempt result from 86 to 11. Together these comparisons show that the new representation affects physical behavior. The recovery head also receives waypoint-level supervision and uses a Cartesian servo, so the measured gain combines those changes. [Full per-trial scorecard](evidence/continual-landmark/result.json) · [Weights, controls and teacher evidence](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/continual-landmark-v1)

The miss-trained student completed 42/48 red-target and 46/48 blue-target attempts. The fresh-home student completed 36/48 and 41/48. All eight failures of the miss-trained student were placement timeouts. Four target blocks rose less than 6 mm. The other four rose more than 85 mm and still missed the release-and-settle gate. Pickup and delivery failures both contribute to the remaining placement error.

**How much did GR00T's first motion contribute?** After seeing these results, we replaced the first 40 native commands with 40 repetitions of the initial six actuator targets and reran all 96 trials. The initial physics, fitted head, 260 remaining ticks and scorer matched the hybrid test. The head scored **86/96** with home held fixed (32 picks, 22 placements and 32 pushes). Exactly two placements succeeded only with the native prefix. Every other paired outcome matched. The recovery head therefore carried most of the measured performance in this workcell. [Prefix control and physical replay](../training/landmark_prefix_control.py)

## What changed

The previous pilot used only three 40-tick action windows per verified episode to train low-rank updates inside the native action transformer. Its correction candidates finished 0/36 validation attempts. The teacher recorded more information than those windows preserved. An ASPIRE demonstration includes the target estimate and the ordered Cartesian goals it actually sent to the robot. A grasp has to follow a moving target across layouts. A release over a fixed bowl has to land in the same place across layouts.

The new head learns which coordinates vary with the named block, which remain fixed in the workcell, and when to open or close the gripper. At test time it uses a fixed red/blue pixel filter plus learned image calibration, a fixed parser for the six supported instructions, and robot kinematics. Its weights live outside the native GR00T transformer. Teacher calls, RGB-D, ground-truth object poses and the generated ASPIRE program are absent from the deployed controller. The independent simulator judge uses object poses and jaw contacts to determine success. [Failed adapter study](continual-run-tracker.md) · [Student implementation](../training/landmark_policy.py)

~~~mermaid
flowchart LR
    O["Two cameras, joint state, instruction"] --> V["Frozen native GR00T via VoLo"]
    V --> P["Execute 40 joint commands"]
    P --> S["Saved takeover state"]
    S --> T["Training only: Astra program in ASPIRE"]
    T --> J["Replay controls and verify physical success"]
    J --> W["Fit image calibration, waypoint frames, timing and grip"]
    S --> H["Learned recovery head for the requested skill"]
    W --> H
    R["Overhead RGB after clearing the view"] --> H
    H --> I["Cartesian servo uses robot kinematics"]
    I --> E["Execute six joint targets; score the named object"]
    E -->|miss on acquisition layouts| T
~~~

### Fitting the weights

Interactive imitation learning has long collected expert labels in states visited by the learner. Here an executable Astra program supplies the labels and an independent physical replay decides which lessons enter training. The specific empirical question is whether that improves a GR00T-started policy when the fresh-home control gets the same number of verified demonstrations and the same architecture. [Kelly et al., HG-DAgger](https://arxiv.org/abs/1810.02890)

For demonstration $i$, let $r_i$ be the teacher's measured target location, and let $y_{ij}$ be one coordinate of the commanded waypoint at phase $j$. Within each task, align the recorded phases in command order. The fitted coordinate is

$$
\widehat y_{ij}=b_j+s_j r_i,\qquad
b_j=\overline y_j-s_j\overline r.
$$

The binary head compares the residual sums of squares for $s_j=0$ and $s_j=1$. After fitting the offset, the difference in mean squared error (target frame minus fixed frame) is $\operatorname{Var}(r)-2\operatorname{Cov}(r,y_j)$. A moving target therefore favors a target-relative reach when the commanded waypoint tracks it strongly enough. A release over a fixed bowl favors a fixed waypoint. For a blended waypoint, the least-squares slope constrained to $[0,1]$ is

$$
s_j=\operatorname{clip}_{[0,1]}
\frac{\sum_i(r_i-\overline r)(y_{ij}-\overline y_j)}
{\sum_i(r_i-\overline r)^2}.
$$

When the reference barely varies, the implementation uses a constant. This matters for the independently revised teacher, which explicitly commanded a waypoint halfway between the target and the bowl. Heights during the clearance motion can instead be expressed relative to the robot's initial tool pose. The head learns the gripper position and duration of each phase from the median verified command. No task-specific waypoint coordinates were written into the student.

For example, the first miss-trained placement head learned horizontal slopes $(1,1)$ for the grasp. It follows the block to a height of 15 mm and commands the gripper to close to $-0.13$ rad for 0.8 s. For the release, both horizontal slopes are zero. The head targets $(225,-95,35)$ mm in the workcell and opens to $0.52$ rad for 0.8 s. These numbers are from the saved `run/sequential/misses-place.json` weights. They explain why the grasp follows a relocated block and why moving the bowl would require a different reference.

**What caused the nine extra placements in the first fit?** Both students learned the same clearance motion and all eight of the same movement, timing and gripper commands. Each had a single clearance option. The only parameters that could change the commanded placement trajectory were the camera-to-target calibration coefficients. The vertical image coordinate of the calibration examples had a standard deviation of 28.0 pixels for the takeover lessons and 9.0 pixels for fresh homes. That difference shows how the training inputs changed. It does not establish that increasing their spread alone causes a better calibration. In the second training fit, both heads again shared the first eight phases, and the miss-trained head added a ninth retreat after releasing.

At deployment, an affine ridge fit maps the named target's two pixel-centroid coordinates into the three-dimensional reference used by the head. Training uses the teacher's RGB-D estimates as calibration labels. Only overhead RGB is required for this measurement at inference. This work uses an established idea in task-parameterized imitation learning. The experiment tests its role inside this particular VLA failure-recovery loop. [Calinon, Bruno and Caldwell, ICRA 2014](https://publications.idiap.ch/publications/show/2856)

## Comparisons

- **Sequential teaching from misses.** Start with the project's native V3 policy. For each task, run its existing Astra program from the second-query state of at most six of V3's own failed acquisitions. Admit physical successes that pass an independent replay of the actuators. Fit the new skill using the available lessons, then freeze the prior skill modules, including their image calibration. The matched branch gets the same number of new, verified home demonstrations of the same colors. Earlier-stage success counts use the unchanged module for a taught skill and the measured native baseline for skills not yet taught. Four older-skill trials are physically rerun to check exact action retention.
- **Refitting the previous pilot.** Train separate heads on its 15 correction-arm or 15 ordinary-arm demonstrations. On four new acquisition layouts, identify misses by the correction head, re-execute the teacher, and add each newly verified demonstration. Compare adding the same number of fresh home examples and suppressing all target-relative movement in an absolute-waypoint control.
- **Revising the teacher.** For placement, replay the initial correction head's four acquisition failures and inspect both camera views, gripper history, bilateral contact and distance from the bowl. Give those data to GPT-6.2 Astra for a replacement ASPIRE program. Fit the revised head using verified actions on the four misses, and a separate control using equally many verified homes. Compare binary and blended waypoint frames. This is a follow-up motivated by the acquisition results.
- **Running the selected system.** Across eligible placement candidates, select using the eight acquisition attempts, retaining every earlier success and preferring the earlier candidate on ties. Pick and push keep their original fitted heads. The live test loads V3 and invokes VoLo from home on four additional layouts with both target colors and all three instructions. Both selected branches issue their own native query and must match the first 40 applied commands exactly.

The principal confirmation and replication cohorts contain eight new layouts apiece. Each layout is evaluated under six instructions, giving 96 attempts per full policy across 16 physical layouts. The reported paired interval resamples whole layouts so that the six correlated trials stay together. One simulation, one fixed camera arrangement, a calibrated workcell and a closed instruction set bound the scope of the result. Earlier skills retain their weights by construction. Transfer to new instructions or objects and retention when a shared motor model changes remain open questions. [Split definitions](../training/continual_landmark_protocol.json) · [Sequential experiment](../training/landmark_sequential.py) · [Audit](../training/landmark_report.py)

### Testing a local override

The previous teacher recovered one of the four placement failures. After Astra inspected the failed rollouts and revised its ASPIRE program, the teacher recovered all four from those same saved robot states. These are teacher successes on the acquisition set. The autonomous student results below measure whether that behavior transferred.

The first placement head succeeded in four of eight acquisition trials. The teacher's revised head succeeded in seven. It recovered every old miss and lost one old success, so the no-regression rule retained the first head. We also tested a local override. For acquisition image feature $x_i$, the training label is $d_i=s_{\rm revised}(x_i)-s_{\rm original}(x_i)$, with each success coded 0 or 1. A Gaussian kernel over the post-prefix RGB centroid gives a predicted gain

$$
g(x)=\overline d + k(x,X)(K+0.1I)^{-1}(d-\overline d).
$$

The length scale is the median nearest-neighbor distance in the acquisition set. A positive prediction switches to the revised head. This decision uses only a camera exposure before the recovery. We froze the selector on the eight acquisition outcomes and compared it with both original and revised heads on two new 12-layout cohorts. A further training replication uses different teacher interventions and home demonstrations to fit both sequential policies from scratch and compares them with the first pair on eight new live VoLo layouts. For this second fit, the first eligible native failures in the original replication cohort become teaching examples. None of those layouts enter its live test. [Selector and end-to-end test](../training/landmark_router.py)

The revised blended placement head and RGB selector produced the following teacher-off results. Each column tests a different set of 12 new layouts, once per color. Both matched fresh-home branches scored the same as their corresponding takeover-trained branches in each cohort.

| Placement policy | First new cohort /24 | Second new cohort /24 | Total /48 |
| --- | ---: | ---: | ---: |
| Earlier placement head | 11 | 12 | 23 |
| Revised teacher, blended head | 20 | 19 | **39** |
| RGB selector over earlier and revised heads | 20 | 17 | 37 |

The selector used the revised head on 39 of 48 attempts. Adding the selector cost two successes relative to always using the revision. On the original two cohorts, the earlier head had scored 23/32 placements and the blended revision 21/32. The effect of the teacher revision varies across layouts. The no-regression gate retained the earlier placement head in both branches. With that choice locked, each branch completed 20/24 tasks on four further new layouts through live VoLo.

## Reproduction

The hosted Alloy recording contains 311 worker events, 87 overhead image messages and three wrist image messages. The public tracker reads the same journal and shows waypoint parameters from the checkpoint whose hash was recorded at each update. [Hosted Alloy recording](https://aus.usealloy.ai/storage/data?modal=inspect&files=sdk-uploads%252Fso101%252Freviews%252Fcontinual-landmark-v1%252Fcontinual-run.mcap&size=326807) · [Interactive tracker](https://adityasolanki24.github.io/so101-failure-recovery/run-tracker.html?study=landmark&round=3&step=train)

Use the same simulation, CUDA, VoLo, ASPIRE and V3 checkpoint environment as the [previous pilot](continual-run-tracker.md#running-the-study). Point `PRIOR` at the extracted `run` directory from that pilot and `STUDY` at a new output directory. Put `training` and `teacher` on the Python path. The following commands collect the native baselines, train the two curricula and test the earlier native adapter. Each reads the same protocol and records the controls used in each trial.

~~~sh
P=training/continual_landmark_protocol.json
python training/landmark_native_trials.py "$V3" "$STUDY" "$P"
python training/landmark_experiment.py "$STUDY" "$PRIOR" "$P" --workers 2
python training/landmark_sequential.py "$STUDY" "$PRIOR" "$P" --workers 2
python training/landmark_adapter_control.py "$V3" "$PRIOR/round-3-corrections.pt" "$STUDY" "$P"
~~~

The release stores the actual revised program under `run/revision/program.py`. Its sibling `authorship.json` includes the exact acquired failures sent to Astra, the source program, six image hashes, the reference-skill digest and the raw structured model response. The [Astra author](../teacher/continual_author.py) accepts those inputs. Supply the archived program as `PROGRAM` to repeat the revision study, then run the selected system and audit.

~~~sh
python training/landmark_place_review.py "$STUDY" "$P"
python training/landmark_revise.py "$STUDY" "$PROGRAM" "$P"
python training/landmark_revise.py "$STUDY" "$PROGRAM" "$P" --blend
python training/landmark_deploy.py "$STUDY" "$V3" "$P" --select-only
python training/landmark_deploy.py "$STUDY" "$V3" "$P"
python training/landmark_sequential.py "$STUDY" "$PRIOR" "$P" --repeat-training
python training/landmark_router.py "$STUDY" "$V3" "$P" --fit-only
python training/landmark_router.py "$STUDY" "$V3" "$P"
python training/landmark_prefix_control.py "$STUDY" "$P"
python training/landmark_report.py "$STUDY" "$P"
~~~
