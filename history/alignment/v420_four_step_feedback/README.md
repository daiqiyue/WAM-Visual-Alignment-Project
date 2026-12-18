# Four-step visual feedback with the frozen native policy

Keep the clean-trained v184 10k checkpoint, native 784 visual positions, and the eight-action prediction intact. Execute four commands and get a fresh current observation before asking the action expert again. Keep the official environments, observations, action units, gripper threshold, physics, seeds for startup and 520-step horizon. The H100 comparisons use the same original 20 exposed clean cases and 120 exposed LIBERO-Plus cases as the archived eight-step outcome. At shared physical replanning steps the two methods use the same video seed, with the action seed one higher. The extra replans receive their own predetermined seed. After different commands execute, physical trajectories can diverge.

This is an inference-only comparison. The more frequent feedback also increases compute and adds samples at intermediate steps, so the result measures that complete controller change. It does not estimate a denoising or alignment loss effect. The validator checks the canonical starting RGB and proprioception, reset, actual seed and every executed command against the first four of the eight planned actions, including the terminal partial block. Independent audit also checks the first four executed commands exactly against archived v184. All output stays in personal scratch. No policy update, fitting from Plus observations, or formal evaluation is added.

CPU lock `7245432` passed and clean shard `7245433` received a single H100. Before either original audit began, the archived action lookup was bound to the paired v184 summary's `candidate_video` field. The clean and whole-roster readbacks are `7245449` and `7245450`. The six unchanged Plus jobs `7245435`–`7245440` wait for the clean execution audit. Passing it certifies the rollout protocol regardless of the clean success count. [Initial submissions](submission.tsv) · [Correction receipt](audit_sources_submission.tsv) · [Archive binding](audit_sources.py)

Clean finished **20/20**, matching the eight-step v184. CPU `7245449` independently verified all trials, first four executed commands, seeds and bounded execution of the four-command prefix. There were 1,310 replans with median policy wall time 0.255 s. Among the 20 paired successes, the median per-case completion-step change was +8. All six direct Plus shards completed and CPU `7245450` verified all 140 trials and physical action traces. [Verified clean cases and videos](verified_clean.json) · [Verified full roster](verified.json)

The earlier v289 run used the same eight-step seed at the extra midpoint, while v420 deliberately draws a separate video and action seed there. v289 finished 56/120 Plus on this roster with the same checkpoint. The earlier v290 clean-calibrated output fusion finished 60/120, so output averaging was not repeated. The separate v421 experiment keeps the v420 video path and changes only the corresponding initial action noise slots. [Same-midpoint archive](../v289_observation_refresh/closed_loop/verified.json) · [Prior fusion](../v290_overlap_action_fusion/closed_loop/verified.json) · [Time-aligned action noise](../v421_time_aligned_action_noise/README.md)

| Fixed development roster | Eight-step native | Four-step, same midpoint seed | Four-step, independent midpoint seed |
| --- | ---: | ---: | ---: |
| Clean | 20/20 | 20/20 | 20/20 |
| Plus overall | 72/120 | 56/120 | 60/120 |
| Lighting | 36/40 | 31/40 | 31/40 |
| Background | 13/40 | 9/40 | 12/40 |
| Sensor | 23/40 | 16/40 | 17/40 |

The independent-midpoint controller gained one case and lost 13 against the native policy. Its −10.0 percentage-point difference has a task-resampled descriptive interval of −14.17 to −5.83 points. Against the earlier same-midpoint seed, it gained 11 cases and lost seven. That +3.33 point difference has a descriptive interval of −3.33 to +9.17 points. Both four-step variants recovered zero of the 24 repeatedly failed background cases. The full comparison has one training seed on the already exposed development roster. [Paired comparison and all cases](../v421_time_aligned_action_noise/paired_independent_midpoint.json)
