# New official Long case comparison

Official Long subset across six perturbation categories, with cases repeated across orders.

| Condition | Native v184 | Fixed DINOv2 retrieval | Original router | Router with registration |
|---|---:|---:|---:|---:|
| Clean | 57/60 | 48/60 | 56/60 | 56/60 |
| Background Textures | 14/60 | 40/60 | 40/60 | 40/60 |
| Camera Viewpoints | 34/60 | 44/60 | 44/60 | 42/60 |
| Light Conditions | 48/60 | 45/60 | 45/60 | 45/60 |
| Objects Layout | 50/60 | 33/60 | 36/60 | 36/60 |
| Robot Initial States | 44/60 | 45/60 | 45/60 | 45/60 |
| Sensor Noise | 40/60 | 54/60 | 54/60 | 54/60 |
| OOD | 230/360 | 261/360 | 264/360 | 262/360 |

Compared with Native v184, registration gained 83 and lost 51 paired OOD successes. The net difference was +8.9 points with a descriptive task-paired interval from -1.1 to +19.4.

Compared with Fixed DINOv2 retrieval, registration gained 7 and lost 6 paired OOD successes. The net difference was +0.3 points with a descriptive task-paired interval from -2.8 to +3.3.

Compared with Original router, registration gained 4 and lost 6 paired OOD successes. The net difference was -0.6 points with a descriptive task-paired interval from -3.1 to +1.9.

Order 0 scored registered clean 19/20 and OOD 87/120. The clean-to-OOD gap was 22.5 points.

Order 1 scored registered clean 19/20 and OOD 88/120. The clean-to-OOD gap was 21.7 points.

Order 2 scored registered clean 18/20 and OOD 87/120. The clean-to-OOD gap was 17.5 points.

Exact reproduced start signatures across training orders occurred on 140/140 cases. Reported policy conditions remain paired within each case and order.

4 physical cases had a recorded variant name. All used new official initializations relative to the audit. On unrecorded variant names, the raw counts were Native v184 224/348, Fixed DINOv2 retrieval 255/348, Original router 258/348, Router with registration 256/348.
