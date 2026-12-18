# v8 closed-loop development results

**All10 tasks, one training seed,4000-step warm-start checkpoints. Fixed development perturbations, not full LIBERO-Plus.**

| Model | Clean | OOD | Completed |
|---|---:|---:|---:|
| augmentation_only | 10/10 (100.0%) | 15/30 (50.0%) | 40/40 |
| memory_consistency | 10/10 (100.0%) | 16/30 (53.3%) | 40/40 |

Valid trials: 80/80; paired initial states/inputs verified: 40/40.
Cases and4000-step checkpoints were locked before any new control result. All trials reset counter,cache and RNG. Later states naturally diverge.
A genuine520-step limit is a policy failure; incomplete/renderer failures are unavailable, never zero-success imputations.
Recorded action differences cover commands generated from the shared first observation. They do not establish better control or equal later physical states.
Small task counts and one seed cannot establish general OOD benefit. Consistency learning does not itself prove robust control.
All clips are actual simulator observations. Human semantic failure annotation remains unavailable.
