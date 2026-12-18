# Clean-teacher / augmented-student matched development comparison

New valid trials: **40/40**. Reused old controls:80 trials. New paired starts verified:80/80.

| Model | Clean | OOD | Light | Background | Sensor |
|---|---:|---:|---:|---:|---:|
| Augmentation_only | 9/10 (90.0%) | 17/30 (56.7%) | 8/10 (80.0%) | 5/10 (50.0%) | 4/10 (40.0%) |
| Self_consistency | 9/10 (90.0%) | 19/30 (63.3%) | 9/10 (90.0%) | 6/10 (60.0%) | 4/10 (40.0%) |
| Theia_augmented | 9/10 (90.0%) | 18/30 (60.0%) | 9/10 (90.0%) | 5/10 (50.0%) | 4/10 (40.0%) |

Single training seed, fixed2000 endpoint and the same40 exposed development cases. Missing trials stay unavailable; real520-step limits remain policy failures. Partial rates are not a matched full-cohort effect.

![Actual success rates](/path/to/Conv_AI/alignment/v11/evaluation/figures/success_rate_completed40.png)

## All paired flips

Theia_augmented versusAugmentation_only: 40/40 pairs available.
- plus_case018: Light Conditions, gain.
Theia_augmented versusSelf_consistency: 40/40 pairs available.
- plus_case010: Background Textures, loss.
- plus_case013: Background Textures, loss.
- plus_case025: Background Textures, gain.

All initial simulator arrays and first observation/proprio/instruction hashes are compared exactly. Each trial checks counter/cache/RNG and every action chunk. Subsequent states naturally diverge. First-chunk action RMS is in controller command units, not a direct task-quality or physical-distance metric.
All three use the exact existing v8 augmentation, half-clean/half-augmented action FM and original clean video FM, independent C0 initialization and fixed2000 budget. Relative to augmentation-only, the new arm adds frozen clean Theia targets/projector/cosine supervision at augmented action-reading H17. Self-consistency differs in teacher/target space, projector, loss and teacher cost; it is not a pure single-loss causal comparison. C0 sawlibero_all; posttraining usesLIBERO-10 only.
Theia is not loaded/forwarded online, and its auxiliary projector is removed after restoring the checkpoint. No new visual teacher or original action-head replacement is introduced.
No formal heldout trials or human semantic failure reviews were performed. Small exposed-development counts cannot establish universal robustness or significance. The historical v3 results are unchanged.

All40 new valid trials are present. The comparison requires reviewing both gains and losses and retained clean performance; it is not evidence by itself that OOD is close to clean or that the global goal is achieved.
