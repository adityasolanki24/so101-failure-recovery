# What the live lesson changed

The first learned chunk after the layout-2 takeover moved closer to the teacher after fine-tuning. Across three trials, mean arm error fell from 10.58° to 4.02° and gripper error fell from 28.98 to 0.80 percentage points. Both checkpoints succeeded in 0/3 trials. Two V5 trials developed sustained contact while the cube remained below the required lift height. [First-chunk comparison](evidence/groot-live-lesson-first-chunk.json) · [Trial evaluator](../teacher/live_teacher_off.py)

The earlier V3 experiment tested a different starting condition. From home, V3 produced two teacher-off picks on seven development layouts and six on 16 nearby positions around the two successful layouts. Original GR00T scored 0/16 on the same nearby positions. The successful nearby lifts ranged from **42.46 to 54.41 mm**. Each held for 0.4 s. Original GR00T and V3 scored 0/32 on the wider test. [From-home results](learned-pick.md) · [All 16 nearby trials in Alloy](evidence/groot-local-tolerance-v3-alloy.json)

Reobserving after eight predicted commands also gave 0/3 qualified recoveries for both V3 and V5 at the saved layout-2 failure. In a separate comparison starting at the three later states where V5 first touched the block or closed its jaws, the unmodified V5 student scored 0/3. The camera-guided teacher regrasp passed those same three states. [Eight-command comparison](evidence/groot-v3-v5-prefix8-comparison.json) · [Three teacher-off V5 controls](evidence/groot-onpolicy-grasp-v5.json)

| Checkpoint | Peak block rise in the three trials | Longest run of positive contact on both jaws, by trial |
|---|---|---|
| V3 | 8.43, 9.01, 8.14 mm | 0, 0, 5 ms |
| V5 | 7.01, 4.14, 5.22 mm | 275, 0, 295 ms |

Contact durations above count consecutive 5 ms samples. V5's third trial accumulated 435 ms of bilateral contact across separate intervals. None of the six trials crossed the 30 mm rise threshold. A qualified hold requires simultaneous height and contact for 400 ms. Closer early targets can therefore coexist with a failed pickup once the arm experiences a different contact geometry. The early errors and contact traces cannot identify an occluded cube, a grip that slipped, or an insufficient lift command as the individual cause.

The 217-frame lesson ends with 40 measured hold commands. Under uniform sampling of its 178 complete 40-action windows, those 40 commands occupy 820 of 7,120 action-label positions, or 11.52%. Exactly one window contains only the terminal hold. A proposed change to pause weighting should also measure repeated or near-stationary targets during approach and closure. [Lesson construction and timestamp accounting](../teacher/live_aspire.md)

## From V5's mistakes, which recovery actually works?

We restored each of the three recorded V5 trials to the first 5 ms sample with positive contact on both jaws. For trial 2, which never had bilateral contact, we used the first closure command. From each identical state, ASPIRE executed two programs. The first kept the gripper closed and lifted vertically. The second ran the previously recorded GPT-6.2 Astra recovery, which opens the jaws, moves the arm to reveal the target, locates it using overhead RGB-D, closes again and lifts. An independent MuJoCo replay reproduced every applied command, contact sample and final state. These were six teacher interventions in one development layout. [Branch evaluation](../teacher/diagnose_live_grasp.py) · [All six results and source hashes](evidence/groot-v5-grasp-diagnostic.json) · [V5 parent recordings in Alloy](evidence/groot-live-lesson-v5-alloy.json)

| V5 trial and takeover time | Closed-gripper lift, peak rise | Regrasp, peak rise | Regrasp hold |
| --- | ---: | ---: | ---: |
| 1 · bilateral contact at 7.020 s | 7.73 mm | 47.58 mm | 0.400 s |
| 2 · closure at 9.670 s | 0.00 mm | 49.79 mm | 0.400 s |
| 3 · bilateral contact at 7.130 s | 6.00 mm | 47.05 mm | 0.400 s |

The simple lift passed 0/3. The camera-guided regrasp passed 3/3. Both contact cases needed a change to the tested lift strategy. The evidence supports collecting demonstrations of the full regrasp from learner-visited states. The experiment did not isolate which part of the regrasp mattered. The student score at those original trials remains 0/3.

Reproduce with the archived V5 and teacher recordings available in their original experiment directories.

```sh
python teacher/diagnose_live_grasp.py outputs/v5-grasp-branch-replay
```

We subsequently recorded the three successful regrasp branches at 30 Hz, published each to hosted Alloy and queried its action count, both camera counts, verdict and program identity. We exported **528 aligned frames in three LeRobot episodes**. The first control from each takeover began partway through a control period and is excluded. Every serialized image, joint measurement and action was checked against its recording. The recovery program is the same GPT-6.2 Astra revision in all three. This dataset was created after V5. [Dataset and immutable archive](evidence/groot-v5-onpolicy-dataset.json) · [Trial 1 in Alloy](https://aus.usealloy.ai/storage/data?modal=inspect&files=sdk-uploads%252Fso101%252Fteacher-off%252Fso101-teach-20261205%252Fv5-onpolicy-teaching%252Ftrial-1%252Freview.mcap&size=43979966)

Ross, Gordon and Bagnell show how behavior cloning's errors can compound as a learner changes its future inputs. DAgger asks the expert for labels at states that the learner visits. Laskey et al. demonstrated another way to collect correction-rich data by perturbing expert control, including a physical cluttered-grasping task. [DAgger](https://proceedings.mlr.press/v15/ross11a.html) · [DART](https://proceedings.mlr.press/v78/laskey17a.html)

Kim, Finn and Liang report improvements from a combined OpenVLA fine-tuning recipe with continuous action targets, chunking, parallel decoding and an L1 objective. An absolute-versus-relative SO101 action comparison would need matched data, normalization, replanning and closed-loop scoring. Chand and Villa Floran compared VLA demonstration budgets on LIBERO using effective batch 48, a π learning rate of 0.00005, 6–8 epochs and 400 evaluation episodes per checkpoint. Their primary runs adapted the full model and their π models were sensitive to VLM freezing. Our compact native π0.5 LoRA pilot adapts action-expert and projection layers on a different robot task. [OpenVLA-OFT](https://arxiv.org/abs/2502.19645) · [VLA sample-efficiency study](https://arxiv.org/html/2611.09964)
