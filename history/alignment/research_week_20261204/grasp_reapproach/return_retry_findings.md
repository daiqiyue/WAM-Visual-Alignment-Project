# Full-episode result of the frozen grasp retry

The two active retry controllers both reduced task success on the exposed 320-case LIBERO-Plus Long development panel compared with the previous controller, which returns immediately to native control. The clean fixture reproduced the prior full action trace in both arms. Each of the 23 OOD trigger cases executed the entire 72-command retry in both arms. The initial conditions and all commands before each trigger matched.

| Seven-category development outcome | Immediate native return | Retry at clean position | Retry at DINOv2 position |
| --- | ---: | ---: | ---: |
| Clean | 38/40 | 38/40 | 38/40 |
| OOD | 220/280 | 215/280 | 213/280 |
| Previously unsuccessful trigger cases recovered | 0/12 | 0/12 | 0/12 |
| Previously successful trigger cases retained | 11/11 | 6/11 | 4/11 |

Both retries lost the same four previously successful starts. The clean target retained three additional starts that the DINOv2 target lost. The DINOv2 target retained one start that the clean target lost. The target-position comparison uses the same selected clean grasp primitive in both arms. It measures a net two fewer successes for the DINOv2-target variant on these 23 trigger cases. The separate short-window acquisition experiment used a different set of warning cases.

Slurm job 7610755 accepted all 48 new trials, including the two clean fixture runs. The remaining 296 entries per arm reuse the unchanged parent scores. Failed GPU initialization and RGB pairing attempts did not enter the reported denominator. No model parameters were updated and the independent 159-case panel remained untouched. The immediate return stays in the current policy. [Verified scores and trajectories](return_retry_verified.json) · [Frozen protocol](return_retry_protocol.md)

The 482 evidence files are checksum-verified on the course share. Usage after archiving was 399,365,522,944 bytes, below the 400 GB cap with the retained reserve. [Shared archive receipt](retry_shared_receipt.json)

## Exact physical replay

All 69 recorded motion sequences at the 23 OOD trigger cases reproduced their terminal outcomes. The planned object's goal was pending in every case at the intervention. Among the twelve prior failures, the DINOv2-target retry increased sustained two-finger contact in the next 72 commands from 3/12 to 7/12. The clean-position retry reached 5/12. By the end, the planned object's goal had been attained in 1/12, 4/12, and 5/12 respectively, with zero whole tasks completed in every group. Across all 23 cases, both immediate return and the DINOv2 retry reached short-window contact in 13/23. This records where grasping and completing all task goals diverged. The intervention altered motion and the time when native control resumed together. [Exact case-level stages](retry_physics_verified.json)
