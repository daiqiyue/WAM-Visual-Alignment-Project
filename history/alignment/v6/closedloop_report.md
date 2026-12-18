# v6 closed-loop development results

**4/10 task subset, one training seed,500-step fresh-head checkpoints. Not full LIBERO-10 or LIBERO-Plus.**

| Model | Clean | OOD | Completed |
|---|---:|---:|---:|
| multilayer_baseline | 0/4 (0.0%) | 0/4 (0.0%) | 8/8 |
| agra_dinov2 | 0/4 (0.0%) | 0/4 (0.0%) | 8/8 |
| agra_theia | 0/4 (0.0%) | 0/4 (0.0%) | 8/8 |

Valid trials: 24/24; paired initial states/inputs verified: 16/16.
Cases and500-step checkpoints were locked before any new control result. All trials reset counter,cache and RNG. Later states naturally diverge.
A genuine520-step limit is a policy failure; incomplete/renderer failures are unavailable, never zero-success imputations.
Recorded action differences cover commands generated from the shared first observation. They do not establish better control or equal later physical states.
Small task counts and one seed cannot establish general OOD benefit. Different teachers' auxiliary losses are not directly rankable.
All clips are actual simulator observations. Human semantic failure annotation remains unavailable.
