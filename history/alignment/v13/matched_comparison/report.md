# Four matched1000 policies: complete development comparison

120 unique model/case evaluations:60 newly evaluated and60 reused.90 paired comparisons share30 candidate starts; they are not90 independent new trials.

|Model|Clean|OOD|Light|Background|Sensor|
|---|---:|---:|---:|---:|---:|
| augmentation_only | 90.0% (9/10) | 45.0% (9/20) | 71.4% (5/7) | 33.3% (2/6) | 28.6% (2/7) |
| memory_consistency | 80.0% (8/10) | 50.0% (10/20) | 71.4% (5/7) | 50.0% (3/6) | 28.6% (2/7) |
| action_readout_consistency | 100.0% (10/10) | 55.0% (11/20) | 71.4% (5/7) | 66.7% (4/6) | 28.6% (2/7) |
| calibrated_readout | 90.0% (9/10) | 50.0% (10/20) | 85.7% (6/7) | 33.3% (2/6) | 28.6% (2/7) |

Calibrated vs augmentation_only, Clean: +0.0 pp; descriptive task interval [0.0, 0.0].
- Gains: none
- Losses: none

Calibrated vs augmentation_only, OOD: +5.0 pp; descriptive task interval [-10.0, 20.0].
- Gains: plus_case016, plus_case018
- Losses: plus_case007

Calibrated vs memory_consistency, Clean: +10.0 pp; descriptive task interval [0.0, 30.0].
- Gains: clean_case008
- Losses: none

Calibrated vs memory_consistency, OOD: +0.0 pp; descriptive task interval [-15.0, 15.0].
- Gains: plus_case018
- Losses: plus_case013

Calibrated vs action_readout_consistency, Clean: -10.0 pp; descriptive task interval [-30.0, 0.0].
- Gains: none
- Losses: clean_case009

Calibrated vs action_readout_consistency, OOD: -5.0 pp; descriptive task interval [-20.0, 10.0].
- Gains: plus_case018
- Losses: plus_case007, plus_case025

The augmentation-only comparison asks about alignment beyond data augmentation. Original-readout0.1 versus calibrated-readout asks about the coefficient. Moving targets, different gradient routes, one seed and exposed cases still limit causal/general robustness claims. Initial state/input and RNG rules match; later physical trajectories naturally diverge.

All true520-step failures, unchanged cases and both outcome directions remain in by_case.csv with video paths. Scheduler statuses and actual costs remain in the two original summaries; no human semantic review is claimed.

Incremental allocation: candidate cohort4085s + null-reference evaluation1403s = 5488s. Prior cohort17944s is separate; none is labelled the whole-project total.
