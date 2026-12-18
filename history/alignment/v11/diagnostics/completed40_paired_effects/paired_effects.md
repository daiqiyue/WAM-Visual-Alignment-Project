# Paired effects with task-level diagnostics

Seed0, ten fixed exposed-development tasks. All clean/OOD cases are retained. No training, simulation, teacher forward or checkpoint selection occurs here.

|Method / control|Group|Method|Control|Gains / losses|Delta (pp)|Task-cluster 95% interval (pp)|
|---|---|---:|---:|---:|---:|---:|
|Theia_augmented / Augmentation_only|clean|9/10|9/10|0 / 0|+0.00|[+0.00, +0.00]|
|Theia_augmented / Augmentation_only|plus|18/30|17/30|1 / 0|+3.33|[+0.00, +10.00]|
|Theia_augmented / Augmentation_only|Light Conditions|9/10|8/10|1 / 0|+10.00|[+0.00, +30.00]|
|Theia_augmented / Augmentation_only|Background Textures|5/10|5/10|0 / 0|+0.00|[+0.00, +0.00]|
|Theia_augmented / Augmentation_only|Sensor Noise|4/10|4/10|0 / 0|+0.00|[+0.00, +0.00]|
|Theia_augmented / Self_consistency|clean|9/10|9/10|0 / 0|+0.00|[+0.00, +0.00]|
|Theia_augmented / Self_consistency|plus|18/30|19/30|1 / 2|-3.33|[-13.33, +6.67]|
|Theia_augmented / Self_consistency|Light Conditions|9/10|9/10|0 / 0|+0.00|[+0.00, +0.00]|
|Theia_augmented / Self_consistency|Background Textures|5/10|6/10|1 / 2|-10.00|[-40.00, +20.00]|
|Theia_augmented / Self_consistency|Sensor Noise|4/10|4/10|0 / 0|+0.00|[+0.00, +0.00]|

These are descriptive resampling intervals for these ten task clusters, not confidence bounds for unseen perturbations, training seeds or the complete benchmark. A positive interval alone cannot establish the goal. Clean retention, absolute OOD success, all task/perturbation effects and independent confirmation still matter.
The three OOD trials from one task are never treated as three independent tasks. Physical starting state and RNG rules were paired; later states naturally diverge.
Theia versus self-consistency also differs in target space, cosine versus memory MSE, projector and training teacher cost. Do not interpret it as a single-loss causal comparison.

## Every paired flip

Theia_augmented versus Augmentation_only:
- plus_case018: task6, Light Conditions, gain.
Theia_augmented versus Self_consistency:
- plus_case010: task3, Background Textures, loss.
- plus_case013: task4, Background Textures, loss.
- plus_case025: task8, Background Textures, gain.
