# v9 first-arm 1000-step measured validation

Checked UTC: 2026-11-08T01:23:59.762654+00:00. Main training6863653 remains RUNNING; the second arm has not started. This is not a matched method comparison.

|Metric|0|1000|Change|
|---|---:|---:|---:|
|mean_action_loss|0.00189449|0.00264341|+39.53%|
|mean_augmented_action_loss|0.07334503|0.05124060|-30.14%|
|mean_alignment_loss|0.09428898|0.09005441|-4.49%|

Fixed20 windows /10 episode-disjoint validation episodes; only actual measurements. Augmented-loss distribution differs from v8 and is not directly ranked against the old recipe. This first arm has consistency coefficient0, so observed memory improvement is not evidence for an additional alignment effect.

Clean action validation worsened while augmented action validation improved. Neither predicts closed-loop success by itself. No early checkpoint selection, schedule change, additional training, or rollout is triggered by these values. The prelocked2000 endpoint and80-case development evaluation remain unchanged.

CPU preflight6863905 COMPLETED225seconds/0:0: native policy/renderer bindings exact, report-source adaptations reconstructable, partial final-table inputs rejected. No CUDA initialization or policy execution. Corrected four v8 report labels to v9; original sources/proof archived. All62 frozen training source hashes remain unchanged.

CPU partial-curve summary6863918 COMPLETED11seconds/0:0. The saved snapshot covers1032 committed updates,308 train episodes and1031 unique windows in the first arm; the second arm has0 updates. No smoke updates are pooled. Figures were visually inspected; validation has only two actual measurements and no second-arm measurements. Terminal summary6863842 remains dependent on training, and final-evaluation admission6863824 still waits. No v9 clean/OOD success rate yet.

Goal remains active: no credible result close to retained clean performance has been established.

Actual shared-storage figures: [validation](figures/validation_loss_partial_1032_0.png), [training](figures/training_loss_partial_1032_0.png). Raw points: training_validation_points.csv.
