# Research guide

RecoverArm studies whether a simulated SO-101 arm can pick a block on its own after learning from a failed attempt. The project page shows recorded rollouts. The experiment reports below link the corresponding weights, training programs, controls and per-layout results. [Project page](https://adityasolanki24.github.io/so101-failure-recovery/) · [Evidence index](evidence/README.md)

| Research question | Report and implementation |
| --- | --- |
| Can further native weight updates improve the trained GR00T pick policy? | [Independent reward confirmation and two correction rounds](native-continual-pick.md) · [Recorded flowchart](run-tracker.html?study=native-pick) |
| Can a placement head learn from the grasps GR00T actually reaches? | [Phase swaps, system diagram and training method](native-transport.md) · [Matched placements](transfer-benchmark.html#native-transport) |
| Can the trained pick checkpoint learn placement and retain picking with shared native weights? | [Matched native retraining and retention](native-retention.md) · [Teacher-off footage and scores](transfer-benchmark.html#native-retention) |
| Does an earlier placement handoff or teaching from the student's own misses help? | [Paired placement study](placement-feedback.md) · [Nine controllers on two independent cohorts](transfer-benchmark.html#placement-feedback) |
| Does the recovery head work on longer tasks or on a different arm? | [Public-policy benchmark](transfer-benchmark.html) · [Method and reproduction](transfer-benchmark.md) |
| Can a hybrid policy learn pick, place and push sequentially from native GR00T failures? | [Architecture, results and paired controls](landmark-learning.md) · [Experiment tracker](run-tracker.html?study=landmark&round=3&step=train) |
| How does GR00T turn camera images and an instruction into joint commands? | [VLA training objective and gradients](native-vla-math.md) · [Native action decoder and attention derivations](native-decoder-learning.md) |
| Does native GR00T pick its own previously missed homes after teaching? Does the gain transfer? | [Native teaching experiments](native-decoder-learning.md#native-gr00t-returning-to-its-own-misses) · [Per-layout comparisons](evidence/native-decoder-study.json) · [Training entry points](../training/README.md) |
| What changes when a learned spatial head connects the camera to the motor decoder? | [GR00T visual-head study](native-pair-experiment.md) · [Workcell visual connection](native-decoder-learning.md#a-spatial-connection-into-the-native-decoder) |
| How do I watch a continual-learning run? | [Three-task flowchart](run-tracker.html) · [Worker setup and task definitions](continual-run-tracker.md) |
| Does a sequentially taught color detector retain earlier targets? | [Three-color study](continual-learning.md) · [Independent replication](evidence/grounded-replication-64.json) |
| How did the original student and teacher work? | [Original native GR00T experiments](learned-pick.md) · [Fresh VoLo and ASPIRE run](learning-from-live-interventions.md#fresh-run-of-the-original-pipeline) · [System architecture](architecture.md) · [Teacher and recovery programs](../teacher/README.md) |
| How do I rerun the experiments? | [Environment and simulator](reproduction.md) · [Reconstruct the V3 checkpoint](native-decoder-learning.md#reproducing-the-comparison) · [Weights, commands and teacher trajectories](https://github.com/adityasolanki24/so101-failure-recovery/releases/tag/native-decoder-studies-v2) |
