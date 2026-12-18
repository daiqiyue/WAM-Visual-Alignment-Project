# Six-perturbation LIBERO-Plus Long comparison

| Evaluation | Native v184 | Fixed retrieval | Appearance router |
|---|---:|---:|---:|
| Clean | 18/20 | 19/20 | 18/20 |
| Background Textures | 3/20 | 17/20 | 17/20 |
| Camera Viewpoints | 15/20 | 13/20 | 13/20 |
| Light Conditions | 15/20 | 18/20 | 18/20 |
| Objects Layout | 16/20 | 13/20 | 15/20 |
| Robot Initial States | 12/20 | 15/20 | 15/20 |
| Sensor Noise | 12/20 | 17/20 | 17/20 |
| OOD | 73/120 | 93/120 | 95/120 |

OOD against native gained 36 cases and lost 14. The net change was +18.3 points with a descriptive task-cluster interval of [+6.7, +29.2].

OOD against retrieval gained 3 cases and lost 1. The net change was +1.7 points with a descriptive task-cluster interval of [+0.0, +4.2].

The router's clean-to-OOD gap was 10.8 points with a descriptive task-cluster interval of [-15.0, +30.0].

Official LIBERO-Plus Long subset, six perturbation types and clean. Full benchmark coverage is outside this comparison.

[Paired cases](paired_cases.csv) · [Uncertainty and exposure analyses](analysis.json)
