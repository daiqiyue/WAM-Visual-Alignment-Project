# Future-noise pairing for frozen LIBERO control

Each replanning call preserves the observed latent, camera layout, language conditioning, native 784-token interface, eight action memories, and v184 checkpoint. It builds two video memories from the same observation. One method uses the original future noise and its exact negative. The equal-compute control uses the original future noise and an independent Gaussian draw. Both methods average the two predicted velocities at each of the four denoising steps on a single shared action trajectory. The initial action noise uses the original seed plus one. The simulator still receives eight physical commands per call.

The test asks whether opposing future-noise draws cancel enough incidental variation to improve the action. The independent-draw control separates this question from the benefit of evaluating two draws. Both methods require two video reads and two action velocity evaluations per step. They use zero optimizer updates and no images from perturbed environments for fitting or selection.

The precommitted evaluation uses the same 142 validation windows from 71 original clean episodes. Both full eight-step and first-four-step continuous action MAE must stay within 3% of the native baseline. The GPU screen first checks bitwise reproduction of the native route, the noise pairing, and IPC. Eligible policies then run the same 20 clean cases. At least 19 must succeed before the fixed 120 exposed LIBERO-Plus cases run. The upper gate avoids using Plus results to choose the method or strength. Any scope beyond the exposed development cases remains unevaluated.

The CPU fixture passed. Plan freeze `7242001` completed successfully and recorded the immutable source hashes. H100 screen `7242002` awaits scheduler priority. Independent CPU audit `7242003` and gated dispatch `7242004` await their dependencies. No closed-loop score is available yet. The independent case audit checks the actual per-chunk video seed alongside archived physical commands and initial states. All new outputs stay in personal scratch. [Slurm receipts](submission.tsv) · [Frozen plan](plan.json) · [Policy](symmetry.py) · [Closed-loop audit](audit.py)

## Offline clean verification and first closed-loop allocation

H100 `7242002` and independent CPU `7242003` completed successfully. Native actions were reproduced bit for bit at three actual seeds. Both representations preserved the observed latent, used distinct future noise and passed IPC. Both policies changed all 142 clean validation windows without modifying model parameters or consuming global sampling RNG.

| Condition | Full eight-step action MAE | First four-step action MAE |
| --- | ---: | ---: |
| Native v184 | 0.012051 | 0.012054 |
| Opposite-sign future draws | 0.011864 | 0.011849 |
| Independent future draws | 0.011944 | 0.011972 |

The episode-paired interval for the first-four-step relative change was [−2.85%, −0.59%] for opposite-sign draws versus native. The comparison between the two equal-cost pairing rules was −1.03%, with an interval of [−2.17%, +0.02%]. These errors cover only the six continuous action components on 71 clean episodes. Actual LIBERO and Plus success still require closed-loop trials. [Independent screen](verified.json) · [Episode paired readback](clean_paired_readback_20261122.json) · [Actual IPC and seeds](GPU_7242002/runtime_checks.json)

Both frozen policies were admitted to the fixed 20-episode clean evaluation. H100 `7242161` and `7242162` started. The inherited evaluation controller checks only the first arm when deciding whether to advance a multi-arm experiment to Plus. It was stopped before any Plus submission, with both active clean H100 jobs untouched. Replacement CPU `7242195` independently verifies actions, actual video seeds and the 19/20 gate for each arm before admitting it to the fixed 120-case Plus suite. Scope, weights, cases and all policy code remained as originally locked. [Controller handoff](multi_arm_controller_handoff_7242004.json) · [Per-arm gate](per_arm_submission.tsv)

## Complete clean scores and direct Plus submission

Both H100 clean shards completed. The opposite-sign and independent paired policies each scored **20/20**, as did v184 on the same starts. The independent CPU supervisor verified 654 and 651 actual video seeds and the corresponding physical action receipts. The recorded complete neural-policy median times on their respective H100 allocations were 0.4531 s and 0.4538 s per eight-action block. The archived native median was 0.2572 s on its allocation. These timings were recorded in the real rollout processes and are not a controlled same-node benchmark.

Both policies independently passed the fixed gate. CPU `7242195` submitted all 12 GPU shards `7242297` through `7242308`, covering the same 120 cases per candidate. At submission none had scored yet. The same controller will perform the full per-case audit, including the actual video seed for every planned block. [Verified per-arm gate](clean_gate_per_arm.json) · [Actual Plus jobs](development/dispatch.json)

The 17:58 UTC snapshot independently verified the actions and actual generator seeds of both candidates. Across the 46 completed Plus cases shared by both runs, all three policies were 30/46. The sensor slice was 7/14, 7/14 and 9/14 for native, opposite-sign and independent draws respectively. The corresponding background slice was 7/14, 7/14 and 5/14. This common subset grows with actual completions. [Timestamped paired results](paired_development_20261122T175832Z.json)

At 18:06 UTC the verified common Plus set grew to 78. Native, opposite-sign and independent pairing were 51/78, 46/78 and 48/78. The trials covered 20 historically shared failures, with zero recovered under either pairing rule. On the earlier fixed 64-case snapshot, each candidate had two wins and two losses relative to native. All of those flipped cases used the same first eight gripper commands as native, while continuous actions differed. This describes the first plan from the common starting state. Later states can diverge. The last opposite-sign shard was moved while still pending to a node that had already passed this evaluation protocol. Both policies, cases and job IDs are preserved. CPU `7242431` combines only the complete independent receipts. [78-case paired evidence](paired_development_20261122T180607Z.json) · [First executed commands](action_prefix_development_20261122T180122Z.json) · [Node change](pending_node_reassignment_20261122.json) · [Final comparison job](final_compare_submission.tsv)

## Complete same-case closed-loop comparison

All 12 Plus shards, the per-arm CPU supervisor and final CPU `7242431` completed successfully. Both frozen alternatives kept clean at 20/20. The original 120-case exposed Plus set is fully matched for each arm.

| Fixed development cases | v184 native | Opposite-sign noise | Independent draws |
| --- | ---: | ---: | ---: |
| Clean | 20/20 | 20/20 | 20/20 |
| LIBERO-Plus | 72/120 | 67/120 | 70/120 |
| Light conditions | 36/40 | 35/40 | 36/40 |
| Background texture | 13/40 | 12/40 | 10/40 |
| Sensor noise | 23/40 | 20/40 | 24/40 |

Opposite-sign noise gained 4 and lost 9 cases relative to v184. Independent draws gained 6 and lost 8. The corresponding task-resampled intervals were [−10.00, +0.83] and [−6.67, +2.50] percentage points. Neither arm recovered a case from the 38 fixed historical common failures. CPU audit verified 12,514 actual video seeds across the two complete 140-case policies. The clean-only offline benefit did not yield a higher Plus score at this endpoint. All new optimizer updates were zero, and the held-out formal cases remained sealed. [Complete comparison and per-case accounting](paired_full_development_7242431.json) · [Full generator audit](full_seed_audit.json) · [Task-resampled paired table](development/paired.json)
