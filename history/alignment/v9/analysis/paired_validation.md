# Equal-budget validation comparisons

CPU arithmetic on existing raw measurements. Same20 windows/10 episode-disjoint episodes;
sample identities and order are checked for each matched step. Missing steps are not ranked.

|Step|Metric|Control|Consistency|Difference|Lower-loss task episodes|
|---:|---|---:|---:|---:|---:|
|0|action_loss|0.00189449|0.00189449|+0.00%|0/10|
|0|augmented_action_loss|0.07334503|0.07334503|+0.00%|0/10|
|0|alignment_loss|0.09428898|0.09428898|+0.00%|0/10|
|1000|action_loss|0.00264341|0.00271173|+2.58%|1/10|
|1000|augmented_action_loss|0.05124060|0.05015910|-2.11%|7/10|
|1000|alignment_loss|0.09005441|0.08361572|-7.15%|10/10|
|2000|action_loss|0.00245474|0.00256520|+4.50%|1/10|
|2000|augmented_action_loss|0.03971787|0.03928724|-1.08%|6/10|
|2000|alignment_loss|0.08536789|0.07449033|-12.74%|10/10|

Availability of predeclared points:

- 0: paired measurements available
- 1000: paired measurements available
- 2000: paired measurements available

Memory relativeMSE uses each model's own detached clean-student target;
these are not common frozen semantic targets. A lower discrepancy alone establishes neither
better semantics nor useful control. No cross-teacher ranking, significance claim, plateau,
or closed-loop benefit is inferred. Checkpoints and case lists are not selected by this analysis.
Dataset task indices are explicitly mapped to benchmark indices in the companion CSV.
