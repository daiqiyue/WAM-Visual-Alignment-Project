# Clean-trained acquisition recognition and direct LIBERO-Plus control

The original and donor policies are two existing clean-trained visual policies. Fixed24, early release and until-end begin using the donor at the clean pregrasp onset. Overdue keeps the original policy until no grasp has been recognized by the clean task deadline (64–80 simulator steps from onset). All deployment decisions use robot observations and instructions.

| Development category | Original | Donor alone | Fixed 24 | Early learned release | Until end | Overdue |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| Light Conditions | 9/10 | 7/10 | 8/10 | 8/10 | 8/10 | 9/10 |
| Background Textures | 4/10 | 5/10 | 5/10 | 4/10 | 5/10 | 3/10 |
| Sensor Noise | 5/10 | 4/10 | 4/10 | 4/10 | 4/10 | 6/10 |
| OOD | 18/30 | 16/30 | 17/30 | 16/30 | 17/30 | 18/30 |

Overdue versus original, 30 paired OOD starts: 1 gained, 1 lost. The descriptive task-resampled 95% interval for the difference is -10.0 to 10.0 percentage points. These are ten tasks and one training seed. The old development data were used to motivate the comparison.

A no-warning case reproduced every executed native motor command. For each other case the entire prefix through the decision point reproduced exactly. The onset of an acquisition warning in simulation also matched the independent CPU replay of the original trajectory.

[Per-case paired outcomes](cases.csv) · [Per-condition verification](verified.json) · [Acquisition and early release](../../acquisition_release/results/findings.md)
