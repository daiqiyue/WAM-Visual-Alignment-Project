# Augmentation-only3500 validation: mixed progress

Same20 fixed windows/10 episode-disjoint validation episodes. Matching3500 method validation has not run. No new rollout or success rate.

|Metric|3000|3500|Change|Improved task episodes|
|---|---:|---:|---:|---:|
|action_loss|0.00293338|0.00311083|+6.05%|5/10|
|augmented_action_loss|0.02697459|0.02508459|-7.01%|6/10|
|alignment_loss|0.10671807|0.10553204|-1.11%|10/10|

Clean action validation worsens at3500 while augmented action and monitored memory discrepancy improve. This does not establish convergence, clean-control recovery, or an alignment benefit; this control has memory-loss coefficient0. Fixed4000 target and80-case plan unchanged. Dataset-to-benchmark mapping is explicit in the companion CSV.
