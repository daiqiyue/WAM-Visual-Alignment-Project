# Independent clean phase readout

Each arm used 8,703 labeled frame-role pairs from 308 original training demonstrations. Validation used 1,931 frame-role pairs across 70 unchanged held-out clean demonstrations. The table averages three train seeds after 700 fixed updates.

| Readout | Attainment Brier ↓ | Attainment AP ↑ | Detached Brier ↓ | Detached AP ↑ |
| --- | ---: | ---: | ---: | ---: |
| Pose and task | 0.02747 | 0.96544 | 0.01447 | 0.97251 |
| Visual phase only | 0.01805 | 0.97318 | 0.01090 | 0.98283 |
| Visual with world-space location | 0.01763 | 0.97211 | 0.01097 | 0.98222 |
| Visual with receiver-relative location | 0.01777 | 0.97370 | 0.01132 | 0.98347 |

## Paired Brier contrasts

- visual vs pose gives attained -0.00942 [-0.01401, -0.00496], detached -0.00356 [-0.00611, -0.00120].
- relative location vs world location gives attained +0.00015 [-0.00040, +0.00068], detached +0.00035 [+0.00001, +0.00072].
- relative location vs visual gives attained -0.00027 [-0.00096, +0.00036], detached +0.00041 [-0.00002, +0.00088].

Intervals resample independent held-out episodes within each task and summarize the tested split. The paired estimate averages across three seed-specific losses. The test establishes current phase and location readout behavior on original clean episodes. It provides no additional closed-loop score or evidence of transfer to unseen perturbations.
