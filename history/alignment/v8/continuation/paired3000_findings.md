# Matched3000 validation: memory discrepancy improves, action evidence remains mixed

Both arms have actual3000 validation on the same20 windows/10 episode-disjoint episodes. Sample identity and order match. All previously declared milestones remain retained;3500 and4000 method comparisons have not run. The first arm completed4000 and restoration; the enclosing job6859750 remainsRUNNING for the second arm.

|Metric|Control3000|Consistency3000|Relative difference|Lower-loss task episodes|
|---|---:|---:|---:|---:|
|action_loss|0.00293338|0.00294021|+0.23%|3/10|
|augmented_action_loss|0.02697459|0.02672122|-0.94%|7/10|
|alignment_loss|0.10671807|0.09028210|-15.40%|10/10|

Clean actionFM is slightly higher in aggregate; augmented actionFM is slightly lower. These small mixed offline differences do not establish improved control. Normalized memory discrepancy is lower across10/10 task episodes, with a relative difference similar to2500. The metric compares each model with its own detached clean-student memory, not a common fixed semantic teacher; lower memory discrepancy is not semantic or robustness proof.

No checkpoint is selected from these values; target4000 and the80-case development protocol remain fixed. No new rollout has run.140 reserved heldout cases remain unused. See paired_validation.md and the raw-source hashes in evidence/paired3000_validation.json.
