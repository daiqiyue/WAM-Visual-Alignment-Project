# v14 measured training progress

Captured UTC: 2026-11-09T05:27:36.987338+00:00

| Arm | Logged updates | Unique episodes | Unique windows | Validation steps | CPU full admission |
|---|---:|---:|---:|---|---|
| native_photometric | 142/2000 | 142 | 142 | [0] | pending |
| native_background_aug | 195/2000 | 195 | 195 | [0] | pending |
| native_background_readout | 196/2000 | 196 | 196 | [0] | pending |

All three initial C0 weights and common validation metrics match exactly. The first16 updates replay each actual smoke exactly.
No new closed-loop success rate is available in this training report. Evaluation remains fixed to2000 and the predeclared40 old development cases per arm.

Validation plot: /path/to/shared/assets/cosmos_visual_alignment/figures/v14_native_background_training/training_prefix_20261109/validation_losses.png
Training plot: /path/to/shared/assets/cosmos_visual_alignment/figures/v14_native_background_training/training_prefix_20261109/training_losses.png

Readout error is measured for every arm, but only the third arm applies its gradient. The targets are each model’s moving detached clean readouts.
