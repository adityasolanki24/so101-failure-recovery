# Corrections from GR00T v1's own approach and grasp states

On development layouts 0–2, the calibrated GR00T v1 checkpoint missed its first pick. We replayed each candidate attempt to a specific control tick, then let an ASPIRE program take over on the same MuJoCo state. The original eight-second clock continued. The judge required a 30 mm rise with continuous positive-force contact from both jaws for 0.4 seconds.

| Layout | What the candidate did | Maximum candidate rise | Original ASPIRE demonstration |
| --- | --- | ---: | ---: |
| 0 | The gripper command stayed above the closure threshold. The fixed jaw pushed the block without establishing bilateral contact. | 7.1 mm | 49.9 mm |
| 1 | The gripper first closed at 2.405 s. Bilateral contact lasted up to 1.000 s, with a maximum rise of 12.4 mm while gripped. The jaws later reopened. | 14.8 mm | 49.8 mm |
| 2 | The gripper first closed at 4.470 s. Its longest continuous bilateral contact lasted 0.115 s, with a maximum rise of 0.9 mm while gripped. | 7.0 mm | 49.5 mm |

The pre-grasp program uses the overhead RGB-D camera to locate the red top face. When the arm obscures the face it moves aside before descending. For the separate lift on layout 1, ASPIRE kept the existing grasp closed and raised the tool vertically.

| Approved source | Takeover time | Teacher frames | Corrected rise | Hold achieved by |
| --- | ---: | ---: | ---: | ---: |
| `pregrasp-0` | 3.000 s | 124 | 55.3 mm | 7.125 s |
| `pregrasp-1` | 1.635 s | 123 | 55.1 mm | 5.720 s |
| `pregrasp-2` | 3.335 s | 125 | 53.7 mm | 7.480 s |
| `lift-1` | 3.200 s | 45 | 49.9 mm | 4.675 s |

The four corrections contain 417 teacher transitions. An attempted lift from layout 2's sliding bilateral contact failed its physical gate and was excluded. Each accepted source preserves its original candidate MCAP hash and full MuJoCo takeover state, both RGB cameras, pre-action joints, exact applied commands, generated program and 5 ms physics samples. The loader independently replays both the candidate prefix and the teacher suffix, then converts the six joints into the checkpoint's native units. [Collector](extra_candidate.py) · [Verified dataset loader](../training/read_candidate_corrections.py)

The private archive includes the four accepted sources, the three parent candidate recordings and source lineage. The receipt lists episode and snapshot hashes and the archive SHA-256. [Archive receipt](https://console.cloud.google.com/storage/browser/_details/alloy-hack-so101-data/runs/so101-teach-20261205/calibrated/training/v1-near-miss/receipt.json?project=alloy-hack-so101) · [Source archive](https://console.cloud.google.com/storage/browser/_details/alloy-hack-so101-data/runs/so101-teach-20261205/calibrated/training/v1-near-miss/v1-near-miss-sources.zip?project=alloy-hack-so101)
