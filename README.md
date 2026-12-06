# RecoverArm · Teach the Miss

Can a robot learn from the pick it just missed? On a simulated SO-101 arm, GR00T tries to pick up a red block. When it fails, a coding agent writes a recovery program, ASPIRE executes it, and MuJoCo checks the grip. We use verified demonstrations to train the student, then switch the teacher off to measure what it learned.

**[Project page and replay](https://adityasolanki24.github.io/so101-failure-recovery/)** · [Research guide](docs/README.md) · [Full report](https://adityasolanki24.github.io/so101-failure-recovery/report.html) · [Original hackathon deck (PDF)](docs/presentation/Teach-the-Miss.pdf) · [Evidence index](docs/evidence/README.md)

## Latest teacher-off results

**Pick, place and push with the original teacher pipeline.** Astra recovered 4/6 attempted takeovers from the native V3 student's actual misses. Each training branch received 15 verified demonstrations across three rounds. With the teacher off, the correction candidates scored **0/36** on round validation, as did the matched ordinary-demonstration candidates and their parents. The loop retained the starting checkpoint in every round. [Replay the weight updates](https://adityasolanki24.github.io/so101-failure-recovery/run-tracker.html?round=3&step=train&play) · [Protocol, results and live tracker](docs/continual-run-tracker.md)

**Native GR00T learning from its own misses.** Starting from eight motor demonstrations, the stock model missed 54/112 acquisition picks. A fixed script using the team's teacher tools demonstrated the corrections. Retraining on its verified misses recovered **43/54** from the original homes. On two fresh cohorts, picks rose from **25/64 to 44/64**, with 20/64 under old-data replay and 45/64 with uniformly sampled fresh labels. On two more cohorts the frozen original and corrected weights picked **28/64 and 50/64**, respectively, with replay at 25/64. The policy uses two cameras, existing native layers and all six motor channels. [Derivation and tests](docs/native-decoder-learning.md) · [Full VLA training mathematics](docs/native-vla-math.md) · [Checkpoints and raw trials](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/native-decoder-studies-v2) · [Watch an original miss and retry](https://adityasolanki24.github.io/so101-failure-recovery/evidence/native-mass-revisit.mp4)

**GR00T with a trained visual connection.** Starting with eight motor demonstrations and a previously trained patch classifier, the decoder missed 65/112 acquisition layouts. A teacher recovered all 65 from the learner’s recorded second-query states. On 64 fresh layouts, picks rose from **27/64 to 55/64** after teaching. Replaying equally many old action windows yielded **29/64**. Labeling 65 uniformly sampled fresh homes also yielded **55/64**. The two fresh cohorts went from 14 to 29 and from 13 to 26 picks out of 32. This variant adds camera-patch and action-slot inputs to the native decoder at inference. [Matched outcomes and controls](docs/evidence/native-decoder-study.json) · [Watch the first gained pick](https://adityasolanki24.github.io/so101-failure-recovery/evidence/native-few-pick.mp4)

A new head used GR00T’s early image patches and contextual tokens to locate a red block. After training on verified misses, the simulated arm picked **125/128** fresh layouts on its first attempt, up from **100/128** with the initial head. The first cohort went from 53/64 to 64/64 and the frozen repeat from 47/64 to 61/64. All trials used the same learned motor decoder and a fixed red-block instruction. [Study and training commands](docs/native-pair-experiment.md) · [Paired results](docs/evidence/vlm-readout-study.json) · [Before/after replay](https://adityasolanki24.github.io/so101-failure-recovery/evidence/gr00t-patch-learning.mp4)

**Learning from its own mistakes.** We taught a copy of the initial fine-detail policy from 11 of its own failed picks. On another 128 untouched layouts, success rose from **103/128 to 117/128** (20 newly successful layouts and six lost). Equal-budget updates scored 108/128 with old-data replay and 113/128 with 11 random new scenes. The improvement over the initial policy repeated across both cohorts. The advantage over random new scenes remains uncertain. [Self-correction experiment and controls](docs/native-pair-experiment.md#teaching-the-fine-detail-policy-from-its-own-misses) · [Weights, training views and raw trials](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/native-pairs-v1)

### Earlier three-color learning and recovery

On **32 fresh simulated layouts**, training a color detector from 20 failed picks increased the number of layouts where the arm could pick all three requested colors from **14/32 to 28/32**. The same robot went from **75/96 to 92/96** individual picks. An earlier round taught green and then blue while retaining red. These experiments used a task-specific visual student with a fixed motor decoder. [Study, checkpoints and reproduction](docs/continual-learning.md) · [Paired trial results](docs/evidence/grounded-calibration-fresh32.json) · [Replay](https://adityasolanki24.github.io/so101-failure-recovery/evidence/continual-grounding-three-targets.mp4)

The two frozen checkpoints repeated the comparison on a further **64 new layouts**. All-three successes went from **24/64 to 55/64**, and individual picks from **142/192 to 183/192**. [Independent replication](docs/evidence/grounded-replication-64.json) · [Raw rollout downloads](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/continual-picks-v1)

On the original wide GR00T test, a visual fallback recovered **30/32** native V3 misses from their actual end states with eight additional seconds per attempt. A three-lesson recovery adapter scored **28/32** on the same misses. [Continuous replay audit](docs/evidence/groot-two-stage-replay.json) · [Recovery comparison](docs/evidence/recovery-transfer.json)

**Rerun of the original VoLo and ASPIRE pipeline.** On a fresh V3 failure, GPT-6.2 Astra wrote a recovery that lifted the block 53.1 mm on its first attempt. Fine-tuning GR00T on the resulting 199 frames reduced initial arm error from 15.28° to 2.73° on that same failure. The public SO-101 checkpoint, V3 parent and updated V3 each picked 0/32 from home on new layouts. [Report and controls](docs/learning-from-live-interventions.md#fresh-run-of-the-original-pipeline) · [Watch both students and the teacher on the same failure](https://adityasolanki24.github.io/so101-failure-recovery/evidence/original-loop-matched-recovery.mp4)

## Earlier native VLA experiments

We derived a target-shift loss for the native GR00T flow head and trained matched adapters with and without it. Both reduced held-out action error. Frozen V3 and all four trained checkpoints scored **0/32** on fresh first attempts. On the 16 retention offsets V3 scored 5/16, ordinary round two scored 7/16, and paired round two scored 1/16. [Action-head derivation](docs/native-vla-math.md) · [Training, results and reproduction](docs/native-pair-experiment.md#native-flow-head-experiment) · [Paired audit](docs/evidence/native-pairs-pilot.json)

A state-relative GR00T checkpoint trained for the same 2,400 updates as absolute-action V3. It picked on a different development layout, lifting 41.8 mm, but the overall count fell from 2/7 to 1/7. Both models scored 0/3 on the original held-out layouts and 0/32 on the wider set. [42 matched layouts](docs/evidence/groot-relative-v3-evaluation.json) · [Native pick replay](https://adityasolanki24.github.io/so101-failure-recovery/evidence/groot-relative-v3-pick.mp4)

GR00T V6 trained for 800 updates on 528 frames from three camera-guided regrasp demonstrations. Its mean first-chunk arm error on those starts fell from 8.99° to 5.82°. It completed **0/3** teacher-off picks from the training takeovers and **0/3** at each of two replanning cadences from an earlier miss. [Training receipt](docs/evidence/groot-v6-training.json) · [Trials](docs/evidence/groot-v6-regrasp-evaluation.json) · [Action errors](docs/evidence/groot-v6-first-chunk.json)

After training on 16 ASPIRE episodes, GR00T V3 picked the block on two familiar layouts. It also picked at six nearby cube positions. The gain stopped at the wider blind test. A pick required at least 30 mm of lift with force from both jaws for 0.4 continuous seconds.

| Teacher-off GR00T test | Original | V3 | Recorded outcomes |
| --- | ---: | ---: | --- |
| Seven development layouts | 0/7 | **2/7** | [Development and original held-out trials](docs/evidence/groot-v3-evaluation.json) |
| Three fresh attempts at each of the two successful starts | 0/6 | **2/6** | [Exact-start repeats](docs/evidence/groot-repeatability.json) |
| Cube shifted 3 or 6 mm around those two starts | 0/16 | **6/16** | [Matched positions](docs/evidence/groot-local-tolerance.json) · [Side-by-side replay](https://adityasolanki24.github.io/so101-failure-recovery/evidence/groot-local-tolerance-paired-pick.mp4) |
| Wider blind layouts | 0/32 | **0/32** | [All three checkpoints, including V4](docs/evidence/groot-blind32-comparison.json) |

On its own blind cohort, SmolVLA recorded **1/32** finalized picks after fine-tuning, with the sole pick on a restarted trial. Both policies scored **0/30** on uninterrupted first attempts. A spatially conditioned SmolVLA improved from **0/7 to 1/7** on development. Its fresh repeat produced zero completed pairs. The original π₀.₅ and all four tuned checkpoints scored **0/7** each. [SmolVLA evaluations](docs/smolvla-evaluation.md) · [π₀.₅ pilot](training/pi05.md)

## Find your way around

| I want to… | Start here |
| --- | --- |
| Watch the experiment or present it | [Project page](https://adityasolanki24.github.io/so101-failure-recovery/) · [Interactive pipeline](https://adityasolanki24.github.io/so101-failure-recovery/presentation/pipeline.html) · [Presenter notes and slide downloads](docs/presentation/present.md) |
| Find an experiment or check a number | [Research guide](docs/README.md) · [Evidence index](docs/evidence/README.md) · [Native GR00T study](docs/native-decoder-learning.md) |
| Understand the system | [Architecture](docs/architecture.md) · [How complete picks and corrections enter training](docs/vla-training-design.md) |
| Understand how the VLA learns | [Derivation of the native action head](docs/native-vla-math.md) · [Matched retraining, frozen visual features and first-attempt picks](docs/native-pair-experiment.md) |
| Run a demo or replay a recording | [Standalone ASPIRE-inspired demo](aspire_demo/README.md) · [Reproduction and setup](docs/reproduction.md) |
| Work on the runtime or a physical arm | [VoLo runtime](src/so101_recovery/volo/) · [Proxy and hardware guide](docs/volo-howto.md) · [Physical VLA interface](docs/hardware-vla.md) |
| Collect lessons, train, or serve a policy | [Teacher](teacher/README.md) · [Training](training/README.md) · [Cloud inference](cloud/README.md) · [Antioch simulation](docs/antioch-howto.md) |

The project page, videos, and trial summaries are public. Replaying the full experiments requires access to the pinned simulator and, for some runs, the team's cloud archives or served checkpoints. The standalone demo bundles its own simulation assets. [Access and setup by task](docs/reproduction.md) · [Contributors and source provenance](docs/reproduction.md#ownership-and-interfaces)
