# Frozen policy comparison on new initialization rows

| Conditions | Native v184 | Frozen DINOv2 retrieval | Appearance router |
|---|---:|---:|---:|
| Clean | 27/30 | 22/30 | 27/30 |
| Light Conditions | 47/60 | 51/60 | 51/60 |
| Background Textures | 15/60 | 45/60 | 45/60 |
| Sensor Noise | 31/60 | 46/60 | 50/60 |
| OOD | 93/180 | 142/180 | 146/180 |

Relative to native v184, OOD gained 65 and lost 12 paired cases. The change was +29.4 points with a descriptive task-cluster interval of [+10.0, +48.9].

Relative to fixed retrieval, OOD gained 4 and lost 0 paired cases. The change was +2.2 points with a descriptive task-cluster interval of [+0.0, +5.0].

The router's own clean-to-OOD gap was 8.9 points.

The 210 cases use three independent initialization rows in 70 fixed environments across ten tasks. The perturbation variants were used during development. Each arm is one frozen training instance.

[Paired cases](paired_cases.csv) · [Per-category and paired statistics](analysis.json)
