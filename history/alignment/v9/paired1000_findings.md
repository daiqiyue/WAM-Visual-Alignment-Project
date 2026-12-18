# v9 paired1000 validation: mixed offline evidence

Both models have actual measurements at the same1000-update budget. Control has already finished2000; the consistency arm is still RUNNING toward its prelocked2000 endpoint. No v9 closed-loop success is measured yet.

|Metric|Control|Consistency|Relative change|Lower windows/20|Lower task means/10|
|---|---:|---:|---:|---:|---:|
|action_loss|0.00264341|0.00271173|+2.58%|5|1|
|augmented_action_loss|0.05124060|0.05015910|-2.11%|13|7|
|alignment_loss|0.09005441|0.08361572|-7.15%|20|10|

All20 fixed validation sample identities, dataset-task indices and augmentation metadata match in order across models. Their first1000 actual training sample/augmentation records also match; both started the sameC0 action/reader initialization independently. Validation comprises10 episodes disjoint from train. Per-task IDs in the CSV are dataset indices, not benchmark task IDs.

The memory metric measures each model against its own detached clean-student memory, not a common frozen semantic teacher; lower discrepancy is not better semantic accuracy by definition. Augmented loss is under the new training recipe, not official Plus success. Different augmented validation distributions must not be directly ranked against v8.

Clean loss is higher with consistency while augmented action loss and memory discrepancy are lower. This mixed evidence does not establish OOD control benefit, convergence, or an early-stop/checkpoint choice. Continue the existing fixed2000 endpoint and locked80-case development protocol. No new teacher, architecture, LR, coefficient, or rollout was introduced.

Raw case comparisons: paired1000_validation.csv; dataset-task means: paired1000_by_task.csv; source/input-prefix hashes: evidence/paired1000_validation.json. CPU curves6864674 COMPLETED23seconds/0:0 and visually inspected. Snapshot contains2000 control updates and1062 method updates, with5 actual validation points total. The paired table above compares1000 vs1000 only; unequal curve endpoints must not be ranked as a matched comparison.

[Actual validation curve](figures/validation_loss_partial_2000_1062.png) · [Actual training curve](figures/training_loss_partial_2000_1062.png). Independent saved provenance:evidence/paired1000_curve_snapshot.json.
