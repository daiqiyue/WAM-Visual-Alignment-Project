# Second new validation point: augmentation-only3000

The same20 windows/10 independent validation episodes are used throughout. No new model training or rollout is performed by this CPU analysis.

|Metric|2000|2500|3000|2500→3000 change|Improved task episodes|
|---|---:|---:|---:|---:|---:|
|action_loss|0.00322557|0.00306442|0.00293338|-4.28%|7/10|
|augmented_action_loss|0.02913445|0.02787251|0.02697459|-3.22%|8/10|
|alignment_loss|0.11267343|0.10926682|0.10671807|-2.33%|10/10|

CleanFM remains54.84% above the initialC0 value. Late offline progress does not establish control recovery or convergence. Memory discrepancy is monitored with coefficient0 in this control; its decrease is not an effect of the added alignment term.

Matching3000 validation for the consistency method has not run. No unequal-budget ranking or new success rate is inferred. The fixed4000 endpoint and80-case development list remain unchanged.

Per-task source:control3000_validation_by_task.csv; explicit dataset-to-benchmark task mapping is retained.

![Actual validation markers](figures/validation_loss_controlval3000_methodval2000.png)
