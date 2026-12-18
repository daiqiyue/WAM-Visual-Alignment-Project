# Theia-H17 matched development comparison

New valid trials: **40/40**. Reused old controls:80 trials. New paired starts verified:80/80.

| Model | Clean | OOD | Light | Background | Sensor |
|---|---:|---:|---:|---:|---:|
| no_alignment | 10/10 (100.0%) | 15/30 (50.0%) | 8/10 (80.0%) | 4/10 (40.0%) | 3/10 (30.0%) |
| Theia_H8 | 9/10 (90.0%) | 16/30 (53.3%) | 8/10 (80.0%) | 4/10 (40.0%) | 4/10 (40.0%) |
| Theia_H17 | 10/10 (100.0%) | 16/30 (53.3%) | 8/10 (80.0%) | 4/10 (40.0%) | 4/10 (40.0%) |

Single training seed, fixed2000 endpoint and the same40 exposed development cases. Missing trials stay unavailable; real520-step limits remain policy failures. Partial rates are not a matched full-cohort effect.

## All paired flips

Theia_H17 versusno_alignment: 40/40 pairs available.
- plus_case005: Sensor Noise, gain.
Theia_H17 versusTheia_H8: 40/40 pairs available.
- clean_case009: Clean, gain.

All initial simulator arrays and first observation/proprio/instruction hashes are compared exactly. Each trial checks counter/cache/RNG and every action chunk. Subsequent states naturally diverge. First-chunk action RMS is in controller command units, not a direct task-quality or physical-distance metric.
Teacher source layer is the one changed factor relative to v7 Theia-H8; the no-alignment control also lacks the auxiliary teacher/projector objective. C0 sawlibero_all; posttraining usesLIBERO-10 only.
Theia is not loaded/forwarded online, and its auxiliary projector is removed after restoring the checkpoint. No new visual teacher or original action-head replacement is introduced.
No formal heldout trials or human semantic failure reviews were performed. Small exposed-development counts cannot establish universal robustness or significance. The historical v3 results are unchanged.

All40 new valid trials are present. The comparison requires reviewing both gains and losses and retained clean performance; it is not evidence by itself that OOD is close to clean or that the global goal is achieved.
