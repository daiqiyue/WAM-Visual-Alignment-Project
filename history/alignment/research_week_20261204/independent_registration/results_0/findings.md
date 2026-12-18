# New official Long case comparison

Official Long subset across six perturbation categories, with cases repeated across orders.

| Condition | Native v184 | Fixed DINOv2 retrieval | Original router | Router with registration |
|---|---:|---:|---:|---:|
| Clean | 20/20 | 16/20 | 19/20 | 19/20 |
| Background Textures | 5/20 | 13/20 | 13/20 | 13/20 |
| Camera Viewpoints | 12/20 | 15/20 | 15/20 | 14/20 |
| Light Conditions | 16/20 | 15/20 | 15/20 | 15/20 |
| Objects Layout | 16/20 | 11/20 | 12/20 | 12/20 |
| Robot Initial States | 15/20 | 15/20 | 15/20 | 15/20 |
| Sensor Noise | 12/20 | 18/20 | 18/20 | 18/20 |
| OOD | 76/120 | 87/120 | 88/120 | 87/120 |

Compared with Native v184, registration gained 28 and lost 17 paired OOD successes. The net difference was +9.2 points with a descriptive task-paired interval from -1.7 to +20.8.

Compared with Fixed DINOv2 retrieval, registration gained 2 and lost 2 paired OOD successes. The net difference was +0.0 points with a descriptive task-paired interval from -3.3 to +3.3.

Compared with Original router, registration gained 1 and lost 2 paired OOD successes. The net difference was -0.8 points with a descriptive task-paired interval from -3.3 to +1.7.

Order 0 scored registered clean 19/20 and OOD 87/120. The clean-to-OOD gap was 22.5 points.

4 physical cases had a recorded variant name. All used new official initializations relative to the audit. On unrecorded variant names, the raw counts were Native v184 74/116, Fixed DINOv2 retrieval 85/116, Original router 86/116, Router with registration 85/116.
