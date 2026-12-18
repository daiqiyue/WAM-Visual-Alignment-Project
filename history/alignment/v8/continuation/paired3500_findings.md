# Matched3500 validation: augmented actionFM improves, cleanFM does not

Actual3500 measurements use the same20 fixed windows/10 episode-disjoint episodes, with sample identity and order checked. Both earlier and current milestones remain retained;4000 method validation has not run. No checkpoint selection is made from these values.

|Metric|Control3500|Consistency3500|Relative difference|Lower-loss task episodes|
|---|---:|---:|---:|---:|
|action_loss|0.00311083|0.00314823|+1.20%|2/10|
|augmented_action_loss|0.02508459|0.02405299|-4.11%|9/10|
|alignment_loss|0.10553204|0.08951371|-15.18%|10/10|

Augmented actionFM is lower in9/10 validation task episodes and by4.11% in aggregate. Clean actionFM is1.20% higher, with only2/10 task episodes lower. This is mixed offline evidence. Memory relativeMSE is15.18% lower across10/10 task episodes; each model supplies its own detached clean-student target, so this is not a comparison to a common fixed semantic teacher.

No new rollout or4000 control success rate exists. Existing6859750 continues toward the fixed4000 method endpoint; the control4000 component is completed with exact restoration and native sampling checks. The80-case development comparison remains unchanged.140 heldout cases remain unused; no new formal or fullLIBERO-Plus claim is made. This analysis neither establishes a plateau nor improved closed-loopOOD behavior.

Evidence: paired_validation.md, paired_validation_by_task.csv and evidence/paired3500_validation.json.
