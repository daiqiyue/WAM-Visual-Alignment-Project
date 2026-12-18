# First new equal-budget continuation validation:2500

Both arms have measured2500 validation on the same20 windows from10 episode-disjoint episodes. Window identities and order match. Both3000/3500/4000 comparisons remain unavailable until the method reaches those points; the completed4000 control is not ranked against this2500 method.

|Metric|Control2500|Consistency2500|Relative difference|Lower-loss task episodes|
|---|---:|---:|---:|---:|
|action_loss|0.00306442|0.00303028|-1.11%|5/10|
|augmented_action_loss|0.02787251|0.02827410|+1.44%|5/10|
|alignment_loss|0.10926682|0.09218572|-15.63%|10/10|

The added loss reduces normalized memory discrepancy across10/10 validation task episodes. Clean actionFM becomes slightly lower in aggregate (5/10 tasks), while augmented actionFM is slightly higher (5/10 tasks lower). These small mixed offline changes do not establish control benefit or convergence. Each model supplies its own detached clean-student memory target; lower relativeMSE does not establish common semantic target quality.

No new policy rollout has run. Fixed4000 endpoints, the80-case development comparison, initialization, teachers, losses, and checkpoint-selection rules remain unchanged. The140 heldout cases remain unused. This is not a new formal or fullLIBERO-Plus result.

Sources: paired_validation_summary.csv, paired_validation_by_task.csv and evidence/paired2500_validation.json. Future matches are automatically summarized by CPU6861152 after the existing training job ends; it does not run policy inference.
