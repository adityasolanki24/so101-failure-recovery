# Teach the Miss

[Open the judge presentation](https://docs.google.com/presentation/d/1Y-k1T2ZbasOhRN37xfBVlWhwnXZf8b6bJ97VEg3eIB0/present). The team can edit the [native Google Slides deck](https://docs.google.com/presentation/d/1Y-k1T2ZbasOhRN37xfBVlWhwnXZf8b6bJ97VEg3eIB0/edit). The [PowerPoint copy](Teach-the-Miss.pptx) includes both animated replays, and the [PDF](Teach-the-Miss.pdf) is a static copy.

## Presenting the three-minute pitch

| Time | Slide | On stage |
| --- | --- | --- |
| 0:00–0:19 | 1 | Introduce the empty-gripper problem and the simulated SO-101. |
| 0:19–0:47 | 2 | Click **Play the recorded comparison**. Ask the room to watch the right-hand wrist camera. Click **Continue the pitch** to return. |
| 0:47–1:12 | 3 | Show the overhead and wrist views. Explain how Alloy records a miss alongside the actual commands and the physics verdict. |
| 1:12–1:39 | 4 | Play the two recorded Codex-authored ASPIRE attempts from the same failure. The revision holds the block. |
| 1:39–2:01 | 5 | Follow that verified recovery into the 217-frame lesson and the V5 cloud training job. |
| 2:01–2:22 | 6 | Explain the three requirements for a pick. V3 and V5 each missed three teacher-off recovery attempts. |
| 2:22–2:42 | 7 | Return to the earlier V3 experiment shown on slide 2. Two of seven familiar picks succeeded. All 32 additional blind starts failed. |
| 2:42–2:58 | 8 | The original scored 0/16 and V3 scored 6/16 on matching 3 or 6 mm shifts around two known starts, a gain of 37.5 percentage points. The first shifted pick plays here. **See all 16 positions** opens the paired map. |
| Q&A | 9 | Three paired ASPIRE branches locate the next lesson. A camera-guided regrasp worked on all three failed student states. |

The four-click diagram spans slides 3–6. Slide 3 also opens a 36-second animated walkthrough that holds on the final stage. For live control, open the [interactive flow](pipeline.html). The [pipeline movie](pipeline.mp4) and the original 30 Hz recordings of the [first-attempt comparison](../evidence/groot-v3-pick.mp4) and [teacher revision](../evidence/live-aspire-recovery.mp4) work offline. The embedded robot replays sample the recordings at 12 fps.

The deck’s **Inspect the trace in Alloy** links open the recorded student pick and the revised ASPIRE program in the team’s Alloy workspace. Access to that workspace is managed through Alloy. The embedded replays are available to viewers of the deck.

The six nearby picks rose 42.46–54.41 mm. Each held for 0.4 seconds with zero teacher actions. Fresh attempts from the two exact selected starts scored 0/6 for the original and 2/6 for V3. Both scored 0/32 on the wider blind layouts. [Nearby comparisons](../evidence/groot-local-tolerance.json) · [Exact-state repeats](../evidence/groot-repeatability.json) · [Paired replay](../evidence/groot-local-tolerance-paired-pick.mp4)

Slide 7 links to a separate SmolVLA Q&A slide. The original scored 0/32 on its fresh blind set. The selected 500-update model and the original both scored 0/8 on uninterrupted first attempts among the nine completed pairs. The tuned model picked on one restarted trial within those nine pairs. Server logs confirm it had already predicted actions on layouts 30007 and 30009 before their interruptions. The remaining 23 selected outcomes were pending at this interim check. [Matched evidence](../evidence/smolvla-blind32-interim.json) · [Interruption record](../evidence/smolvla-blind-interruptions.json) · [Recorded pick](../evidence/smolvla-blind30007-pick.mp4)

