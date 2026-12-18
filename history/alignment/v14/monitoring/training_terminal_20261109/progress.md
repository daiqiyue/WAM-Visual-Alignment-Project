# v14 measured training progress

Captured UTC: 2026-11-09T06:38:41.458635+00:00

| Arm | Logged updates | Unique episodes | Unique windows | Validation steps | CPU full admission |
|---|---:|---:|---:|---|---|
| native_photometric | 2000/2000 | 308 | 1987 | [0, 500, 1000, 2000] | True |
| native_background_aug | 2000/2000 | 308 | 1987 | [0, 500, 1000, 2000] | True |
| native_background_readout | 2000/2000 | 308 | 1987 | [0, 500, 1000, 2000] | True |

All three initial C0 weights and common validation metrics match exactly. The first16 updates replay each actual smoke exactly.
No new closed-loop success rate is available in this training report. Evaluation remains fixed to2000 and the predeclared40 old development cases per arm.

Validation plot: /path/to/shared/assets/cosmos_visual_alignment/figures/v14_native_background_training/training_terminal_20261109/validation_losses.png
Training plot: /path/to/shared/assets/cosmos_visual_alignment/figures/v14_native_background_training/training_terminal_20261109/training_losses.png

Readout error is measured for every arm, but only the third arm applies its gradient. The targets are each model’s moving detached clean readouts.

## Every available matched validation point

Lower error is negative in the relative difference column. These are offline diagnostics, not rollout success rates.

| Step | Control | Method | Metric | Control | Method | Relative difference | Tasks with lower error |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | native_photometric | native_background_aug | clean_action_FM | 0.03859835 | 0.03859835 | +0.00% | 0/10 |
| 0 | native_photometric | native_background_aug | photometric_action_FM | 0.125966 | 0.125966 | +0.00% | 0/10 |
| 0 | native_photometric | native_background_aug | background_action_FM | 0.6510975 | 0.6510975 | +0.00% | 0/10 |
| 0 | native_photometric | native_background_aug | clean_video_FM | 0.232586 | 0.232586 | +0.00% | 0/10 |
| 0 | native_photometric | native_background_aug | photometric_readout_relative_MSE | 1.006499 | 1.006499 | +0.00% | 0/10 |
| 0 | native_photometric | native_background_aug | background_readout_relative_MSE | 2.300384 | 2.300384 | +0.00% | 0/10 |
| 0 | native_background_aug | native_background_readout | clean_action_FM | 0.03859835 | 0.03859835 | +0.00% | 0/10 |
| 0 | native_background_aug | native_background_readout | photometric_action_FM | 0.125966 | 0.125966 | +0.00% | 0/10 |
| 0 | native_background_aug | native_background_readout | background_action_FM | 0.6510975 | 0.6510975 | +0.00% | 0/10 |
| 0 | native_background_aug | native_background_readout | clean_video_FM | 0.232586 | 0.232586 | +0.00% | 0/10 |
| 0 | native_background_aug | native_background_readout | photometric_readout_relative_MSE | 1.006499 | 1.006499 | +0.00% | 0/10 |
| 0 | native_background_aug | native_background_readout | background_readout_relative_MSE | 2.300384 | 2.300384 | +0.00% | 0/10 |
| 0 | native_photometric | native_background_readout | clean_action_FM | 0.03859835 | 0.03859835 | +0.00% | 0/10 |
| 0 | native_photometric | native_background_readout | photometric_action_FM | 0.125966 | 0.125966 | +0.00% | 0/10 |
| 0 | native_photometric | native_background_readout | background_action_FM | 0.6510975 | 0.6510975 | +0.00% | 0/10 |
| 0 | native_photometric | native_background_readout | clean_video_FM | 0.232586 | 0.232586 | +0.00% | 0/10 |
| 0 | native_photometric | native_background_readout | photometric_readout_relative_MSE | 1.006499 | 1.006499 | +0.00% | 0/10 |
| 0 | native_photometric | native_background_readout | background_readout_relative_MSE | 2.300384 | 2.300384 | +0.00% | 0/10 |
| 500 | native_photometric | native_background_aug | clean_action_FM | 0.03266468 | 0.03335932 | +2.13% | 3/10 |
| 500 | native_photometric | native_background_aug | photometric_action_FM | 0.09293986 | 0.0938806 | +1.01% | 7/10 |
| 500 | native_photometric | native_background_aug | background_action_FM | 0.5536942 | 0.4039991 | -27.04% | 10/10 |
| 500 | native_photometric | native_background_aug | clean_video_FM | 0.2095267 | 0.2125393 | +1.44% | 0/10 |
| 500 | native_photometric | native_background_aug | photometric_readout_relative_MSE | 0.9773915 | 0.9629422 | -1.48% | 9/10 |
| 500 | native_photometric | native_background_aug | background_readout_relative_MSE | 2.249668 | 2.182081 | -3.00% | 10/10 |
| 500 | native_background_aug | native_background_readout | clean_action_FM | 0.03335932 | 0.03219962 | -3.48% | 5/10 |
| 500 | native_background_aug | native_background_readout | photometric_action_FM | 0.0938806 | 0.08221564 | -12.43% | 9/10 |
| 500 | native_background_aug | native_background_readout | background_action_FM | 0.4039991 | 0.3327395 | -17.64% | 10/10 |
| 500 | native_background_aug | native_background_readout | clean_video_FM | 0.2125393 | 0.2131397 | +0.28% | 4/10 |
| 500 | native_background_aug | native_background_readout | photometric_readout_relative_MSE | 0.9629422 | 0.8115665 | -15.72% | 10/10 |
| 500 | native_background_aug | native_background_readout | background_readout_relative_MSE | 2.182081 | 1.84782 | -15.32% | 10/10 |
| 500 | native_photometric | native_background_readout | clean_action_FM | 0.03266468 | 0.03219962 | -1.42% | 5/10 |
| 500 | native_photometric | native_background_readout | photometric_action_FM | 0.09293986 | 0.08221564 | -11.54% | 9/10 |
| 500 | native_photometric | native_background_readout | background_action_FM | 0.5536942 | 0.3327395 | -39.91% | 10/10 |
| 500 | native_photometric | native_background_readout | clean_video_FM | 0.2095267 | 0.2131397 | +1.72% | 0/10 |
| 500 | native_photometric | native_background_readout | photometric_readout_relative_MSE | 0.9773915 | 0.8115665 | -16.97% | 10/10 |
| 500 | native_photometric | native_background_readout | background_readout_relative_MSE | 2.249668 | 1.84782 | -17.86% | 10/10 |
| 1000 | native_photometric | native_background_aug | clean_action_FM | 0.02858098 | 0.02892153 | +1.19% | 5/10 |
| 1000 | native_photometric | native_background_aug | photometric_action_FM | 0.0683073 | 0.06463019 | -5.38% | 7/10 |
| 1000 | native_photometric | native_background_aug | background_action_FM | 0.4674827 | 0.2787956 | -40.36% | 9/10 |
| 1000 | native_photometric | native_background_aug | clean_video_FM | 0.162736 | 0.1699299 | +4.42% | 0/10 |
| 1000 | native_photometric | native_background_aug | photometric_readout_relative_MSE | 0.9258088 | 0.86887 | -6.15% | 10/10 |
| 1000 | native_photometric | native_background_aug | background_readout_relative_MSE | 2.154059 | 1.950615 | -9.44% | 10/10 |
| 1000 | native_background_aug | native_background_readout | clean_action_FM | 0.02892153 | 0.02998493 | +3.68% | 2/10 |
| 1000 | native_background_aug | native_background_readout | photometric_action_FM | 0.06463019 | 0.05442464 | -15.79% | 8/10 |
| 1000 | native_background_aug | native_background_readout | background_action_FM | 0.2787956 | 0.1747358 | -37.32% | 10/10 |
| 1000 | native_background_aug | native_background_readout | clean_video_FM | 0.1699299 | 0.1712263 | +0.76% | 2/10 |
| 1000 | native_background_aug | native_background_readout | photometric_readout_relative_MSE | 0.86887 | 0.5420995 | -37.61% | 10/10 |
| 1000 | native_background_aug | native_background_readout | background_readout_relative_MSE | 1.950615 | 1.171349 | -39.95% | 10/10 |
| 1000 | native_photometric | native_background_readout | clean_action_FM | 0.02858098 | 0.02998493 | +4.91% | 3/10 |
| 1000 | native_photometric | native_background_readout | photometric_action_FM | 0.0683073 | 0.05442464 | -20.32% | 9/10 |
| 1000 | native_photometric | native_background_readout | background_action_FM | 0.4674827 | 0.1747358 | -62.62% | 10/10 |
| 1000 | native_photometric | native_background_readout | clean_video_FM | 0.162736 | 0.1712263 | +5.22% | 0/10 |
| 1000 | native_photometric | native_background_readout | photometric_readout_relative_MSE | 0.9258088 | 0.5420995 | -41.45% | 10/10 |
| 1000 | native_photometric | native_background_readout | background_readout_relative_MSE | 2.154059 | 1.171349 | -45.62% | 10/10 |
| 2000 | native_photometric | native_background_aug | clean_action_FM | 0.0252145 | 0.02548079 | +1.06% | 4/10 |
| 2000 | native_photometric | native_background_aug | photometric_action_FM | 0.05200027 | 0.04320101 | -16.92% | 8/10 |
| 2000 | native_photometric | native_background_aug | background_action_FM | 0.3493868 | 0.140854 | -59.69% | 10/10 |
| 2000 | native_photometric | native_background_aug | clean_video_FM | 0.1325419 | 0.1346998 | +1.63% | 0/10 |
| 2000 | native_photometric | native_background_aug | photometric_readout_relative_MSE | 0.7954998 | 0.6596741 | -17.07% | 10/10 |
| 2000 | native_photometric | native_background_aug | background_readout_relative_MSE | 1.88675 | 1.413276 | -25.09% | 10/10 |
| 2000 | native_background_aug | native_background_readout | clean_action_FM | 0.02548079 | 0.02968661 | +16.51% | 5/10 |
| 2000 | native_background_aug | native_background_readout | photometric_action_FM | 0.04320101 | 0.04722389 | +9.31% | 5/10 |
| 2000 | native_background_aug | native_background_readout | background_action_FM | 0.140854 | 0.1124686 | -20.15% | 7/10 |
| 2000 | native_background_aug | native_background_readout | clean_video_FM | 0.1346998 | 0.1355613 | +0.64% | 2/10 |
| 2000 | native_background_aug | native_background_readout | photometric_readout_relative_MSE | 0.6596741 | 0.3634332 | -44.91% | 10/10 |
| 2000 | native_background_aug | native_background_readout | background_readout_relative_MSE | 1.413276 | 0.6910872 | -51.10% | 10/10 |
| 2000 | native_photometric | native_background_readout | clean_action_FM | 0.0252145 | 0.02968661 | +17.74% | 3/10 |
| 2000 | native_photometric | native_background_readout | photometric_action_FM | 0.05200027 | 0.04722389 | -9.19% | 6/10 |
| 2000 | native_photometric | native_background_readout | background_action_FM | 0.3493868 | 0.1124686 | -67.81% | 10/10 |
| 2000 | native_photometric | native_background_readout | clean_video_FM | 0.1325419 | 0.1355613 | +2.28% | 1/10 |
| 2000 | native_photometric | native_background_readout | photometric_readout_relative_MSE | 0.7954998 | 0.3634332 | -54.31% | 10/10 |
| 2000 | native_photometric | native_background_readout | background_readout_relative_MSE | 1.88675 | 0.6910872 | -63.37% | 10/10 |
