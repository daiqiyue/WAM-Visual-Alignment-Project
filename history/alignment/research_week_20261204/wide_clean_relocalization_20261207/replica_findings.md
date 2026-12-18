# Clean negative-sampling replica check

The primary readout remains seed 72613 selected before the exposed prefix measurements. Two additional fits altered only the wide-grid negative-sampling seed, preserving clean training and validation episodes, 3D support, features, controls and selection rules.

| Fit seed | Moved wide head XY error | Moved adaptive XY error | Stationary adaptive XY error | Adaptive out-of-grid validation targets within 3 cm |
| --- | ---: | ---: | ---: | ---: |
| 72613 | 1.426 cm | 3.579 cm | 0.556 cm | 2/6 |
| 72614 | 1.284 cm | 3.611 cm | 0.602 cm | 2/6 |
| 72615 | 1.341 cm | 3.786 cm | 0.653 cm | 2/6 |

All three readout seeds passed the same predefined clean screen. This is a stability check on the clean evidence with fixed data and frozen encoders. The two replica checkpoints did not select or alter the primary model used in the development diagnostic. These fits did not create policy rollouts. [Independent replica check](replicas_verified.json)
