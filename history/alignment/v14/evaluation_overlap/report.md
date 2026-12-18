# v14 actual fixed2000 development results

One seed, fixed exposed development40; no training-seed or unseen-perturbation uncertainty. Not full LIBERO-Plus.

| Model | Clean | OOD | Light | Background | Sensor |
|---|---:|---:|---:|---:|---:|
| native_photometric | 10/10 (100.0%) | 19/30 (63.3%) | 9/10 (90.0%) | 6/10 (60.0%) | 4/10 (40.0%) |
| native_background_aug | 9/10 (90.0%) | 18/30 (60.0%) | 9/10 (90.0%) | 5/10 (50.0%) | 4/10 (40.0%) |
| native_background_readout | 9/10 (90.0%) | 17/30 (56.7%) | 9/10 (90.0%) | 5/10 (50.0%) | 3/10 (30.0%) |

The three policies share starts and RNG rules, not whole trajectories. Step-limit failures are retained; no valid failure was rerun.

The background-augmentation baseline isolates data augmentation within the new-render domain. Readout alignment must be compared with that baseline. Old LeRobot-domain results cannot isolate the auxiliary effect.

Task-bootstrap intervals are descriptive for these fixed cases and one training seed. Representation loss, action changes, or a small success-count difference do not establish general robustness.

All case videos and raw successes/failures are linked in by_case.csv; gains and losses are both retained in paired_cases.csv. There was no human video review recorded by this script.

Scheduling amendment only: model-ready evaluation overlaps remaining frozen training. Each actual2000 hash and CPU certificate were bound before its first rollout. All40 cases,120 trials, policy, renderer and statistics remain unchanged.
