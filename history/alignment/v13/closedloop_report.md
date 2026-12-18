# Calibrated readout coefficient: actual fixed1000 development outcomes

30 new rollouts and60 reused reference rollouts;60 paired comparisons use only30 unique new starts. All cases are exposed development, not full LIBERO-Plus or formal evaluation.

|Model|Clean|OOD|Light|Background|Sensor|
|---|---:|---:|---:|---:|---:|
| memory_consistency | 80.0% (8/10) | 50.0% (10/20) | 71.4% (5/7) | 50.0% (3/6) | 28.6% (2/7) |
| action_readout_consistency | 100.0% (10/10) | 55.0% (11/20) | 71.4% (5/7) | 66.7% (4/6) | 28.6% (2/7) |
| calibrated_readout | 90.0% (9/10) | 50.0% (10/20) | 85.7% (6/7) | 33.3% (2/6) | 28.6% (2/7) |

Against memory_consistency, Clean: difference +10.0pp; descriptive task interval [0.0, 30.0].
- Gains: clean_case008
- Losses: none

Against memory_consistency, OOD: difference +0.0pp; descriptive task interval [-15.0, 15.0].
- Gains: plus_case018
- Losses: plus_case013

Against action_readout_consistency, Clean: difference -10.0pp; descriptive task interval [-30.0, 0.0].
- Gains: none
- Losses: clean_case009

Against action_readout_consistency, OOD: difference -5.0pp; descriptive task interval [-20.0, 10.0].
- Gains: plus_case018
- Losses: plus_case007, plus_case025

Pairs share the exact initial state/input and RNG rule. Subsequent physical trajectories naturally diverge. Real520-step failures are retained. All videos, including unchanged successes/failures, are in the per-case CSV. No human review or population-level significance is claimed.

Both the original0.1 readout control and the calibrated model align moving clean-student targets. Equal initial H17 norm with the memory method does not equalize other gradients. Offline loss changes alone are not control improvement.

Scheduler states: 6886738:COMPLETED, 6886968:COMPLETED, 6887480:COMPLETED. New GPU seconds:4085; prior completed cohort:17944. A TIMEOUT is not labelled a successfully terminated job even when every trial is valid.
