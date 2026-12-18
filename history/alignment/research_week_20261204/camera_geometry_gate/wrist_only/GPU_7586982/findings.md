# Clean single-view readout comparison

The wrist-only and external-only readouts fitted the same 308 original clean training demonstrations. The held-out clean comparison uses 70 disjoint episodes. All ten tasks reproduced the existing joint view predictions against the previously saved reference before comparing moving-landmark localization errors. The DINOv2 encoder stayed frozen. [Fit and split proof](verified.json) · [Per-episode predictions and errors](clean_validation.json)

| Scene readout | Mean per-episode 3D moving-landmark error |
|---|---:|
| Existing joint external and wrist | 0.550 cm |
| External only | 0.659 cm |
| Wrist only | 0.836 cm |

Wrist-only increased mean error by 0.286 cm, above the fixed 0.25 cm tolerance. The largest task-level mean increase was 0.496 cm, within its 1 cm tolerance. The clean admission criterion therefore did not pass. There are no clean or Plus closed-loop scores for this candidate. The unchanged wrist image under external camera shifts establishes an invariance of the input, while the clean error measures the accuracy cost of removing the external view from this particular readout. [Predeclared protocol](../protocol.md) · [Joint and single-view coefficients](models.json)

The complete job consumed 305 allocated H100-seconds. [Execution log](../wrist-clean-7586982.log)
