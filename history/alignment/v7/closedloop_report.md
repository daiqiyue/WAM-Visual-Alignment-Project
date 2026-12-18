# v7 closed-loop development results

**All10 tasks, one training seed,2000-step warm-start checkpoints. Fixed development perturbations, not full LIBERO-Plus.**

| Model | Clean | OOD | Completed |
|---|---:|---:|---:|
| warm_baseline | 10/10 (100.0%) | 15/30 (50.0%) | 40/40 |
| warm_dinov2 | 9/10 (90.0%) | 16/30 (53.3%) | 40/40 |
| warm_theia | 9/10 (90.0%) | 16/30 (53.3%) | 40/40 |

Valid trials: 120/120; paired initial states/inputs verified: 80/80.
Cases and2000-step checkpoints were locked before any new control result. All trials reset counter,cache and RNG. Later states naturally diverge.
A genuine520-step limit is a policy failure; incomplete/renderer failures are unavailable, never zero-success imputations.
Recorded action differences cover commands generated from the shared first observation. They do not establish better control or equal later physical states.
Small task counts and one seed cannot establish general OOD benefit. Different teachers' auxiliary losses are not directly rankable.
All clips are actual simulator observations. Human semantic failure annotation remains unavailable.
