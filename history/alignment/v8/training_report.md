# v8 actual training summary

State: completed. This is not a closed-loop result.

Memory MSE is monitored in both arms; its training weight is0 in augmentation_only and0.1 in memory_consistency.
C0 saw libero_all; post-training uses only the frozen LIBERO10 train split and episode-disjoint validation.

| Model | Committed updates | Latest validation step | Clean validation FM | Augmented validation FM | Memory MSE |
|---|---:|---:|---:|---:|---:|
| augmentation_only | 2000/2000 | 2000 | 0.00322557 | 0.02913445 | 0.11267343 |
| memory_consistency | 2000/2000 | 2000 | 0.00329232 | 0.02914556 | 0.09515002 |

![Validation](figures/validation_loss.png)
![Training](figures/training_loss.png)

Raw points and exact source hashes: training_validation_points.csv. Different noise draws within a window are not independent demonstrations.
