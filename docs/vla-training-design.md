# Teaching a student policy to pick

## Which model to train next

The chart supplied by the team comes from a study comparing six VLAs on four LIBERO suites. Each point is the best checkpoint success rate for a demonstration budget, evaluated on 400 rollouts. π0.5 used two to five times fewer demonstrations than π0 for comparable performance in that study. The budget runs used AdamW with effective batch size 48 and roughly six to eight passes over the data. The robot, images and action representation differ from the SO-101 setup. [Original paper, protocol and plots](https://arxiv.org/html/2611.09964v1)

We chose native **SmolVLA** as the first alternative. Its 450-million-parameter checkpoint has a published SO-100 pick-and-place recipe, and we can measure development results quickly on the existing compute. For a matched comparison, the original and fine-tuned weights share the same two assigned camera views, six-joint action scaling, training-cohort normalization, task text and 50-action execution horizon. A separate 32-layout cohort was committed before either model predicted on it. [Hugging Face model and pick recipe](https://huggingface.co/docs/lerobot/smolvla) · [Team evaluation protocol](smolvla-evaluation.md)

The ASPIRE data also supports a single-task visual imitation experiment. A ridge regression trained on 96 verified demonstrations picked from home on 32/32 separate table layouts with the teacher disabled. The original GR00T, V3 and V4 each scored 0/32 from those exact starting states. This shows that the demonstrations contain an image-to-action mapping sufficient for this fixed station. It focuses the VLA experiment on visual grounding, dose of training and action representation. [Single-task model, results and reproduction](visual-imitation.md)

## Which changes can we test on this station?

| Question | What the published experiment found | Our matched test |
| --- | --- | --- |
| Should the robot look again sooner? | The SmolVLA authors held the predicted chunk at 50 actions. Mean LIBERO success was 82.8% when executing 10 before taking a new observation and 51.8% when executing 50. [SmolVLA, Table 13](https://arxiv.org/html/2506.01844v1#S4.T13) | Both original and 500-update SmolVLA receive two RGB views and the same six measured joints. Both return 50 native commands. On the same A100, each executes the first 10 at 30 Hz before observing again. All seven development trials count. |
| Would another pretrained VLA learn from a small set of successful picks? | The study in the team's chart used effective batch 48 and six to eight passes for the π models. Its strongest π0.5 results used full fine-tuning. [Study and optimization protocol](https://arxiv.org/html/2611.09964v1) | The native π0.5 pilot adapts its action expert with low-rank updates on 16 spatially balanced ASPIRE demonstrations. We compare original and tuned policies with the same normalization, camera ordering, task text and physical success criterion. |
| Which recovery states deserve more demonstrations? | DAgger collects expert labels for the states the learner actually visits. A learner's previous action can move it into a scene missing from successful demonstrations. [Ross, Gordon and Bagnell](https://proceedings.mlr.press/v15/ross11a.html) | GR00T V5 reached two-jaw contact in two failed recovery trials. Replaying a lift and a camera-guided regrasp from the exact recorded state tests which correction the teacher can demonstrate. [Intervention analysis](learning-from-live-interventions.md) |

The teaching trace, imitation loss and camera ablations answer different questions. The release metric is the number of first-attempt lifts from home with both jaws holding the block at least 30 mm above its starting height for 0.4 seconds. Separate, unseen layouts measure transfer.

## Diagnosing GR00T

The simulator results point to a particular weakness. GR00T V2 learned the shared opening motion across seven development layouts. After 1.1 seconds, its gripper averaged 15 mm from the teacher’s pose, compared with 118 mm for the original VLA. At the end of the teacher’s descent, V2 averaged 34 mm from the teacher, and at the end of closure it averaged 47 mm. The block is about 20 mm wide. Different policies can complete a pick along different paths, so these time-aligned distances help diagnose the problem. The independent lift-and-hold judge measures success. V2 scored 0/7. [Measured waypoints](evidence/groot-development-waypoints.json) · [Teacher-off results](learned-pick.md)

## What the student learns

During fine-tuning, each training example gives GR00T two camera images, the measured arm state, the instruction and the next sequence of demonstrated commands. The vision-language backbone represents what the robot sees and what it was asked to do. Its action transformer learns to recover the demonstrated command sequence from noise, conditioned on those inputs. During evaluation, the model sees the images, joints and instruction and generates commands itself. The teacher’s code and the simulator’s object pose are absent from the student interface. [NVIDIA GR00T N1.7 model card](https://huggingface.co/nvidia/GR00T-N1.7-3B)

## What to collect

| Training source | What it teaches | How we use it |
| --- | --- | --- |
| Complete picks from reset | Where the object is, how to approach, when to close and how to lift. | Collect varied target positions, yaw and distractors. Keep the camera mounts, command units and timestamps consistent. Include both sides of the workspace. |
| Corrections from the student’s own states | What to do with jaws slightly off-center, a slipping block or a grasp that never lifted. | Replay the student to the exact saved state. ASPIRE corrects it. Save the passing teacher actions and link them to the failed rollout. Keep failed commands in Alloy for diagnosis. |
| Measured lift and hold | How the next action should change once the object is in the jaws. | Record sufficient real post-grasp observations for the 40-action sampler. Check height and bilateral contact every 5 ms. Count these frames as part of the same episode. |

NVIDIA’s real-world guide gives approximately 30 episodes as a possible starting point for a very narrow skill, recommends starting with 100 valid single-task episodes, and reports that 200 or more are usually steadier. These are planning ranges. V3 has six complete home-start picks and ten intervention episodes from six original target positions. Its 3,050 frames are highly correlated. The next cohort adds 32 independently seeded scenes, with a separately frozen extension of 64. A distinct set of 32 blind evaluation seeds was fixed before collection. [NVIDIA deployment guide](https://github.com/NVIDIA/Isaac-GR00T/blob/main/getting_started/real_world_deployment.md)

The distinction between new scenes and repeated trajectories matters. In a large real-world manipulation study, varying objects and environments improved generalization more than repeatedly demonstrating the same setup after sufficient coverage. MimicGen showed that successful simulated demonstrations can be generated across new scenes and used for imitation learning. DAgger explains the other half of our collection loop: a learned controller visits states an expert demonstration may never encounter. We use these results to motivate two separate data sources, broad clean examples and corrections from actual student rollouts. Their experiments do not establish our SO-101 success rate. [Data scaling study](https://arxiv.org/abs/2410.18647) · [MimicGen](https://proceedings.mlr.press/v229/mandlekar23a.html) · [DAgger](https://proceedings.mlr.press/v15/ross11a.html)

The first additional cohort produced 32 verified picks in 32 seeded scenes, split evenly across the two sides of the table. The teacher used 5,632 controls including 1,280 measured post-success hold controls. The added teacher program checks whether the target is visible before moving the arm to clear the overhead view. The original home-start teacher always clears the view. Training on the combined data therefore tests the effect of adding the entire collection, including its different approach trajectories. [Collection protocol](../teacher/aux_data.md) · [Auxiliary teacher program](../teacher/aux_pick.cap.py)

## Training system

```mermaid
flowchart TD
    Split["Freeze training scenes and blind evaluation seeds"] --> Sim["MuJoCo scene generator"]
    Sim --> Demo["ASPIRE demonstrates a full pick from reset"]
    Sim --> Student["VoLo calls the learned student"]
    Student -->|"development miss and saved state"| Fix["ASPIRE demonstrates a correction"]
    Demo --> Record["Record two RGB views, joints, applied action, time and controller"]
    Fix --> Record
    Record --> Judge["Independent MuJoCo check of object lift and jaw contacts"]
    Judge --> Alloy["Alloy episode and verdict with source hashes"]
    Alloy --> Mix["Versioned LeRobot training manifest<br/>complete picks, interventions and phase coverage"]
    Mix --> GPU["Cloud GPU fine-tunes GR00T"]
    GPU --> Open["Query the saved student on exact expert observations<br/>measure arm and gripper error by phase"]
    GPU --> Closed["Teacher-off rollouts from reset<br/>matched base and candidate, then blind evaluation"]
    Open --> Diagnose["Find the next data or model change"]
    Closed -->|"development results"| Diagnose
    Diagnose --> Sim
```

The student’s loss and its physical score answer different questions. Querying the saved model on the expert's own images and joints tests whether it learned the mapping there. Running the model from reset tests whether its own sequence of decisions reaches the block. Recovery-only evaluations start from a published near-miss snapshot and measure that narrower skill separately. The simulator judge uses a 30 mm lift with continuous bilateral contact for 0.4 seconds. The held-out score is opened only after checkpoint selection. [Open-loop diagnostic](../examples/evaluate_expert_frames.py) · [NVIDIA SO-101 training and evaluation example](https://github.com/NVIDIA/Isaac-GR00T/blob/main/examples/SO100/README.md)

One observation isolates the role of the cameras. At frame 33 the teacher has moved the arm to exactly the same measured pose in all seven development scenes. Its next 40 commands must differ to reach the block. The target shoulder-lift angles at the end of that chunk span 63°, and the elbow targets span 83°. We query the same checkpoint three times on each scene's images to measure both its response to the different scenes and the spread of its own predictions. The identical instruction and joint state rule out those two inputs as explanations for a systematic difference. [Diagnostic and per-joint measurements](../examples/evaluate_expert_frames.py)

V3 responded to the change in images. On the six training placements its terminal target differed from the teacher by 1.46° on shoulder pan, 1.66° on shoulder lift and 1.48° on elbow flex, averaged across the three draws. On development layout 5, reserved from training, the same errors were 21.21°, 16.86° and 17.92°. Across all seven layouts, the within-image spread for these joints was approximately 1°. V3 learned to aim at familiar placements with its cameras. The reserved placement exposes a remaining problem with transfer, and the seven closed-loop attempts show how much more is required to complete the grasp. [Actual expert-frame predictions](evidence/groot-v3-expert-frame-errors.json)

## Decisions if the student still misses

1. **Check a familiar scene and the point of failure.** Compare the opening, approach, descent, closure and lift against the teacher, then inspect predicted commands at exactly the same observation. Poor predictions on a familiar trajectory call for checking representations, synchronization and the training objective. Good expert-state predictions followed by a drifting rollout call for corrections from the drifting states.
2. **Test data diversity with a matched comparison.** Keep the initialization, optimizer budget, action representation and evaluation fixed when comparing existing demonstrations with the broader cohort. Report complete independent scenes separately from corrective suffixes. Record the acceptance rate of generated demonstrations by workspace region so difficult positions do not disappear from the training data unnoticed.
3. **Test action representation as its own change.** NVIDIA’s SO-101 example predicts future arm movements relative to the current joint state and predicts the gripper target in absolute units. Our inherited checkpoint uses absolute targets for all six channels. A relative-action experiment needs training-only normalization statistics, an encode/decode round-trip test and a matching inference decoder. The final simulator command can still be an absolute joint target. Simply querying the absolute-action checkpoint more frequently already scored 0/7 in development. [NVIDIA SO-101 recipe](https://github.com/NVIDIA/Isaac-GR00T/blob/main/examples/SO100/README.md)
4. **Keep the release decision physical.** Publish scores for every paired attempt, including failures, with ASPIRE disabled. A pass on a familiar scene demonstrates reproduction. A pass on a previously unseen scene gives separate evidence of generalization. A correction starting with the cube already between the jaws demonstrates the lift subgoal.

### Single-scene control

If V3 still misses from home, one diagnostic is to specialize a copy on development layout 1. It has a complete pick, a pre-contact correction and two V1 near-miss corrections, including a verified lift. The V3 manifest assigns these four episodes indices 1, 7, 12 and 14. They contain 672 measured frames. The trainer's `--train-layout 1` records the selected episode indices and only sends these examples to the optimizer. Evaluate a specialized checkpoint from the unchanged home state with the teacher disabled and report every attempt. This asks whether the learned controller can reproduce an example it saw, a narrower question than transfer to blind scenes. [Training entry point](../training/finetune_groot.py)

### Matched data experiment

V3 passed the home-start gate on two of seven development layouts, including layout 1, so the single-scene control was unnecessary. V3 then missed all three original held-out picks. For V4 we fixed the comparison before looking at any policy predictions on the additional 32 evaluation seeds. V3 and V4 both start from the identical V2 weights, train the same action head for 2,400 updates with batch size four, seed 4100 and peak learning rate 0.00005, and use the absolute joint targets of the original checkpoint. The changed input is the data. V3 used 16 episodes. V4 adds the 32 independently verified scenes, giving 48 episodes and 8,682 frames. Its source-manifest SHA-256 is `0d5692ac073a8bd9e6d5a607821cbb37aa94f8de182d320d8c73097b0ddda92c`. We will report the original, V3 and V4 on the same 32 reserved scenes with the teacher disabled, including every failure. The original three layouts can still be used for comparison after this point, but their V3 outcomes are already known. [V3 checkpoint selection](evidence/groot-v3-selection.json) · [Frozen additional seeds](../teacher/aux_split.json)

V4 missed all ten original benchmark picks and all 32 additional blind picks. On those 32, 24 attempts reopened the jaws and eight timed out. The largest rise was 8.58 mm. At the shared camera-clear pose, V4's errors on the six original training placements rose to 3.13°, 2.08° and 3.43° for shoulder pan, shoulder lift and elbow. Its corresponding errors on reserved layout 5 were 16.17°, 16.07° and 18.67°. Both runs processed 9,600 sampled training windows. The larger V4 corpus contains 6,810 valid windows compared with 2,426 for V3, so each window had fewer opportunities to be drawn. The experiment establishes a negative result for this mix at this budget. It does not isolate the effects of repetition, scene diversity or the teacher's changed approach trajectory. [Original benchmark](evidence/groot-v4-evaluation.json) · [V4 expert-frame predictions](evidence/groot-v4-expert-frame-errors.json) · [Checkpoint training receipt](evidence/groot-v4-training.json)
