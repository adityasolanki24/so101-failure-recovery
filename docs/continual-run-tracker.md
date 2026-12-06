# Three-task GR00T run tracker

The [recorded flowchart](https://adityasolanki24.github.io/so101-failure-recovery/run-tracker.html) shows the worker events for a simulated SO-101 continual-learning pilot. Choose Pick, Place or Push to inspect a round. Select a node for its most recent payload, select an event to inspect the flow at that instant, or replay that round. The two views under the teacher stage are the actual overhead and wrist images sent to Astra. Each evaluation thumbnail shows the initial overhead exposure for that trial.

## What the student learned

All three correction candidates missed all 12 teacher-off validation attempts in their round. The matched ordinary-demonstration candidates and parents scored the same. The loop retained the original V3 checkpoint each time. From four exact saved states where Astra had previously succeeded, the correction candidates, ordinary candidates and parents each recovered **0/4**. The corrected student produced zero measurable target lift on the taught blue pick and zero movement toward the goal on both taught pushes.

| Teacher-off comparison | Parent or initial | Correction candidate | Ordinary candidate |
| --- | ---: | ---: | ---: |
| Round 1 validation, 4 attempts per task | 0/12 | 0/12 | 0/12 |
| Round 2 validation, 4 attempts per task | 0/12 | 0/12 | 0/12 |
| Round 3 validation, 4 attempts per task | 0/12 | 0/12 | 0/12 |
| Previously taught takeover states, across rounds | 0/4 | 0/4 | 0/4 |

On untouched confirmation layouts, the initial and retained students both scored **0/4 pick, 0/4 place and 0/4 push**. They had identical weights. The results establish that the system could verify a teacher recovery and update real student parameters. This pilot found no improvement in autonomous manipulation. Its two physical layouts per validation round, two target colors, one training seed sequence and one simulated arm limit inference about other tasks and training recipes. [Recorded scorecard](evidence/continual-three-task/result.json) · [Checkpoints, authored programs and raw action traces](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/continual-three-task-pilot-v1)

The independent audit re-executed all **144** scored action recordings in the physics simulator. The 108 validation, 24 confirmation and 12 saved-state trials reproduced their recorded outcomes. Alloy indexed the complete timeline of 343 worker events plus 193 overhead and five wrist image messages, including repeated events after the two interruptions. [Hosted Alloy recording](https://aus.usealloy.ai/storage/data?modal=inspect&files=sdk-uploads%252Fso101%252Freviews%252Fcontinual-three-task-r1%252Fcontinual-run.mcap&size=431988)

## What the teacher delivered

GPT-6.2 Astra received the saved overhead and wrist images for one failed attempt in each round and wrote one ASPIRE program per task. The simulator executed each program across eligible red and blue examples. Four of six attempted takeovers reached the goal from the student's exact failure state. The correction branch also admitted eleven successful demonstrations from home. The ordinary branch received fifteen successful demonstrations from separate home layouts. All thirty admitted demonstrations passed physical replay.

| New lessons in the round | Verified takeovers | Verified home demonstrations in the correction branch | Verified ordinary demonstrations | Optimizer steps per branch |
| --- | ---: | ---: | ---: | ---: |
| Pick | 1 | 3 | 4 | 40 |
| Place | 1 | 4 | 5 | 40 |
| Push | 2 | 4 | 6 | 40 |

## Watch a live experiment

From the repository root, the following command opens a read-only HTTP endpoint on the worker's loopback interface. Run it in a separate terminal alongside the experiment, pointed at the same output directory. Open [the local tracker](http://127.0.0.1:8767/) in the side panel. For a remote worker, forward the port over SSH. The chart polls the event log every 1.5 seconds. A missing connection or a long interval since the last event is visible on the page.

~~~sh
python training/run_tracker.py outputs/three-task-study --port 8767
~~~

A worker reports a stage change when it actually occurs. Each training branch reports the first optimizer step and every fifth step thereafter, with its loss and the L2 distance of the trainable weights from their values at the start of that branch. The evaluation panel updates on completion of each trial. A round includes a correction branch and an equal-budget ordinary-demonstration branch. Each branch starts from the same accepted checkpoint.

The animated arrow points into the running stage. Select a training event to read the optimizer step, flow-matching loss and weight change. Select a student trial to see its initial camera frame alongside the first and last applied targets for all six actuators. After a run ends, **Replay round** animates those events in order. The slider lets you stop on one update, and **Latest event** returns to the end.

## What runs on the worker

The native GR00T action head receives the instruction, two RGB images and the six joint positions through the VoLo passthrough. It predicts 40 absolute targets for the six actuators. The physics engine checks the task at each 5 ms substep. The same geometry supports both red and blue instructions. Training, checkpoint selection and final confirmation use distinct layout seeds.

- **Pick.** Raise the named block by 30 mm while both jaws support it for 0.4 seconds.
- **Place.** Lift it under bilateral contact, then release it within 32 mm of the bowl center and leave it there for 0.4 seconds.
- **Push.** Move it at least 30 mm toward negative world Y, within a 22 mm lateral tolerance, without lifting it 12 mm. Maintain the result for 0.4 seconds.

All three reject moving another block by more than 25 mm. The independent simulator judge has access to object pose and contact forces. Student inputs contain camera images, joints and language. The teacher localizes the target using overhead RGB-D and has access to the fixed bowl fixture position.

The first two eligible acquired misses can supply a takeover at the second policy query and a full demonstration from home. Two additional new home demonstrations are attempted. The comparison branch collects fresh home demonstrations to match the number of admitted episodes. Each admitted episode supplies three 40-target training windows. The updater samples current and earlier episodes. It trains rank-four adapters on the image- and language-attending blocks of the native action transformer for 40 optimizer steps per branch. Equal update counts and window budgets make the branches comparable. These are small pilot budgets.

In the training panel, **Flow loss** is the minibatch mean squared error between the predicted action velocity and the target $a-\epsilon$ on the six motor channels. Here $a$ is a normalized demonstrated action chunk, $\epsilon$ is sampled Gaussian noise, and the head receives $(1-t)\epsilon+ta$ at training time $t$. The adapters change the key and value projections from $Wx$ to $Wx+BAx$, with rank four and a frozen $W$. **Weight Δ (L2)** measures the Euclidean distance between the current trainable adapter parameters and their values at the start of that branch. Task success is measured separately by executing the new weights in the simulator. [Training implementation](../training/continual_student.py) · [Full native VLA derivation](native-vla-math.md)

Each round evaluates all three tasks on two new physical layouts with both target colors on each layout, giving four attempts per task per model. A candidate must gain a success on the current task and maintain each previously introduced task's count to be promoted. The separate confirmation set stays outside this decision. The recovery audit restores the verified training takeovers and scores the student with the teacher off.

Two issues surfaced during this run. Fresh renders of identical initial physics differed in the first validation pass. We repeated that comparison with the same trained checkpoints and one captured camera pair per full initial simulation state and layout. The archived timeline retains the interrupted pass. During placement training, the original batch helper could not stack different-length pick and place instructions. The resumed trainer kept each instruction intact and accumulated gradients for the two examples before taking one optimizer step. It reused the previously verified actions.

## Running the study

Use the project's GR00T training environment and reconstructed V3 parent. Add the repository root, `src`, `teacher`, `training`, the pinned simulator, the VoLo fork and the NVIDIA ASPIRE runtime to the Python import path. The experiment needs a CUDA GPU and a MuJoCo renderer. Use a fresh output directory for a new run. The worker writes teacher requests and waits for matching ASPIRE programs. The authoring process reads the actual takeover images over a forwarded loopback HTTP connection and delivers the programs atomically over SSH.

~~~sh
python training/continual_rounds.py /path/to/verified-v3 /path/to/study
~~~

For a remote worker, serve the study folder with a loopback-only file server and forward that port to the authoring workstation. In the workstation's authenticated Codex and simulation environment, run the following command. Use the actual instance name, zone, project and remote study directory.

~~~sh
python teacher/continual_author.py local-study /path/to/ASPIRE/.claude/skills/iterative-debugging/skills/grasp.md \
  --base http://127.0.0.1:18876 --instance INSTANCE --zone ZONE \
  --project PROJECT --remote-dir PATH_TO_STUDY
~~~

A local mirror can retain the worker events and the displayed camera frames after the remote machine stops. Serve that local directory with the tracker command above.

~~~sh
python training/mirror_tracker.py http://127.0.0.1:18876 local-study
~~~

The independent audit reconstructs the reported home and saved-state scores from the raw action recordings. It requires the compatible simulation environment and works without loading model weights.

~~~sh
python teacher/audit_continual_rounds.py /path/to/study
~~~
