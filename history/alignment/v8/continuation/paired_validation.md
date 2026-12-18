# Equal-budget validation comparisons

CPU arithmetic on existing raw measurements. Same20 windows/10 episode-disjoint episodes;
sample identities and order are checked for each matched step. Missing steps are not ranked.

|Step|Metric|Control|Consistency|Difference|Lower-loss task episodes|
|---:|---|---:|---:|---:|---:|
|0|action_loss|0.00189449|0.00189449|+0.00%|0/10|
|0|augmented_action_loss|0.07706744|0.07706744|+0.00%|0/10|
|0|alignment_loss|0.13232503|0.13232503|+0.00%|0/10|
|1000|action_loss|0.00347420|0.00356694|+2.67%|2/10|
|1000|augmented_action_loss|0.03800539|0.03737374|-1.66%|5/10|
|1000|alignment_loss|0.12142323|0.10779598|-11.22%|10/10|
|2000|action_loss|0.00322557|0.00329232|+2.07%|1/10|
|2000|augmented_action_loss|0.02913445|0.02914556|+0.04%|6/10|
|2000|alignment_loss|0.11267343|0.09515002|-15.55%|10/10|
|2500|action_loss|0.00306442|0.00303028|-1.11%|5/10|
|2500|augmented_action_loss|0.02787251|0.02827410|+1.44%|5/10|
|2500|alignment_loss|0.10926682|0.09218572|-15.63%|10/10|
|3000|action_loss|0.00293338|0.00294021|+0.23%|3/10|
|3000|augmented_action_loss|0.02697459|0.02672122|-0.94%|7/10|
|3000|alignment_loss|0.10671807|0.09028210|-15.40%|10/10|
|3500|action_loss|0.00311083|0.00314823|+1.20%|2/10|
|3500|augmented_action_loss|0.02508459|0.02405299|-4.11%|9/10|
|3500|alignment_loss|0.10553204|0.08951371|-15.18%|10/10|
|4000|action_loss|0.00303322|0.00303522|+0.07%|5/10|
|4000|augmented_action_loss|0.02378035|0.02302176|-3.19%|7/10|
|4000|alignment_loss|0.10376687|0.08712496|-16.04%|10/10|

Availability of predeclared points:

- 0: paired measurements available
- 1000: paired measurements available
- 2000: paired measurements available
- 2500: paired measurements available
- 3000: paired measurements available
- 3500: paired measurements available
- 4000: paired measurements available

Memory relativeMSE uses each model's own detached clean-student target;
these are not common frozen semantic targets. A lower discrepancy alone establishes neither
better semantics nor useful control. No cross-teacher ranking, significance claim, plateau,
or closed-loop benefit is inferred. Checkpoints and case lists are not selected by this analysis.
Dataset task indices are explicitly mapped to benchmark indices in the companion CSV.
