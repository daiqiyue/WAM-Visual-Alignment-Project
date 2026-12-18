# v9 first arm completed2000: augmentation-only control

Only the augmentation-only model component is complete. Enclosing job6863653 remains RUNNING for the independently initialized memory-consistency arm. No v9 closed-loop success rate exists.

|Updates|Clean action FM|New-recipe augmented action FM|Memory MSE|
|---:|---:|---:|---:|
|0|0.00189449|0.07334503|0.09428898|
|1000|0.00264341|0.05124060|0.09005441|
|2000|0.00245474|0.03971787|0.08536789|

1000→2000 relative changes: clean-7.14%, augmented-22.49%, memory-5.20%. Clean validation remains above initialC0; augmented validation keeps improving. This is not convergence or control evidence. The augmented distribution differs from v8; do not directly rank old/new augmented losses.

All three measurements use the identical20 fixed sample identities and augmentation metadata, from10 episode-disjoint validation episodes. This arm has consistency weight0; its memory change cannot be attributed to an additional alignment loss.

Training covered308 eligible train episodes/1987 unique windows, with1940 actual videoFM updates. Train episodes are disjoint from validation. The full2000 sample order exactly matches the historical v8 augmentation-only2000 run; no data-order change accompanied the new augmentation recipe.

Exact next-update parameter/loss restoration differences0; augmentation and all loss/gradient fields repeat exactly. Native inference gives8x7 actions and exactly repeats, routing0..7 four times.

Locked checkpoint SHA256:0f69ef26cb5c33ed3981248acb69a22d255a2c73c74179953be1fbb8f85de64d. Shared path:/path/to/shared/checkpoints/cosmos_visual_alignment/alignment/v9/outputs/full_data2000_attempt0/augmentation_only/seed0/step_02000_locked.pt.

Component-reported active wall:3659.73s, NOT complete Slurm allocation or cohort GPU cost. Final accounting remains pending until the enclosing job ends; smoke699GPU-seconds is already recorded separately.

Second arm initialized independently from originalC0, not this2000 checkpoint or smoke weights. Initial action/reader hash matches; actual second-arm first16 updates exactly reproduce its smoke across all logged losses/gradients/augmentation. The observed first25 actual sample and augmentation records match control. Evidence: evidence/full_second_arm_prefix.json. Existing final CPU completion/source/budget gate6863824 remains pending. No early model selection, extra rollout, or new training was triggered.

CPU partial curves6864142 COMPLETED19seconds/0:0. Snapshot contains2000 control updates and no second-arm updates; three control validation points only. Both generated plots were visually inspected, with no invented second-arm curve. Evidence: evidence/control2000_completion.json.

[Measured validation curve](figures/validation_loss_partial_2000_0.png) · [Actual training curve](figures/training_loss_partial_2000_0.png). Full curve provenance: evidence/control2000_curve_snapshot.json.
