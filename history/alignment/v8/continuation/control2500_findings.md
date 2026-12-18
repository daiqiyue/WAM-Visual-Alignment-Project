# First new validation point: augmentation-only2500

Same20 windows/10 independent episodes as2000. No new rollout or GPU computation is performed by this CPU analysis.

|Validation metric|2000|2500|Relative change|Improved task episodes|
|---|---:|---:|---:|---:|
|action_loss|0.00322557|0.00306442|-5.00%|6/10|
|augmented_action_loss|0.02913445|0.02787251|-4.33%|7/10|
|alignment_loss|0.11267343|0.10926682|-3.02%|10/10|

CleanFM remains61.75% above the initial C0 value, despite late improvement. The no-alignment control monitors memory discrepancy with coefficient0; its decrease is not an added-alignment effect or fixed-teacher semantic accuracy.

The method has no matching2500 validation yet. Do not compare the displayed2500/2000 endpoints as an equal-budget method comparison. No plateau, robustness improvement or new success rate is inferred. Target4000 and the80-case development list remain unchanged.

Raw per-task comparison uses the explicit dataset-to-benchmark mapping:control2500_validation_by_task.csv.

![Actual raw validation markers](figures/validation_loss_controlval2500_methodval2000.png)
