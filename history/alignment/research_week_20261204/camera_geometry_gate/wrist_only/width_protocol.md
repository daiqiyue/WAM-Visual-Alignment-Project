# Test the wrist representation bottleneck on clean observations

The 32-channel wrist readout missed the fixed clean localization tolerance with both direct-target and distilled training. This experiment tests how much information the random projections remove from the frozen wrist feature. It uses the same original clean LIBERO-10 split, geometry, per-landmark candidate grid, direct training labels, regularization, and solver.

Compare the original 32-channel readout, the 64 channels before the last projection, and the complete 768-channel DINOv2 features. Scale all three by the same first-projection norm. Reproduce the original 32-channel validation predictions on all 70 disjoint episodes. Keep the saved two-view results as the reference on those same episodes. No OOD data enters the fit or admission check. This comparison changes which frozen features the linear readout can use and consequently the number of trainable coefficients.

Advance the smallest widened readout that stays within 0.25 cm of the joint average and within 1 cm excess in every task. A matched clean closed-loop check precedes any camera OOD comparison. All descriptor widths and clean tolerances are fixed before the validation results are read.
