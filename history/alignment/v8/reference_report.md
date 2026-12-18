# v8 comparison with preserved v7 no-augmentation reference

State: completed. Reuses40 old trials, performs0 new trials.

| Model | Clean | OOD | Lighting | Background | Sensor noise |
|---|---:|---:|---:|---:|---:|
| warm_baseline | 10/10 (100.0%) | 15/30 (50.0%) | 8/10 (80.0%) | 4/10 (40.0%) | 3/10 (30.0%) |
| augmentation_only | 9/10 (90.0%) | 17/30 (56.7%) | 8/10 (80.0%) | 5/10 (50.0%) | 4/10 (40.0%) |
| memory_consistency | 9/10 (90.0%) | 19/30 (63.3%) | 9/10 (90.0%) | 6/10 (60.0%) | 4/10 (40.0%) |

Paired first physical state/observation: 80/80. Later states may diverge.
Training: same C0 action/readout initialization, seed0 and2000 updates. V8 adds paired photometric/noise action training and consumes more compute.
Primary consistency effect is v8 memory_consistency versus v8 augmentation_only. Cross-stage changes cannot all be called an alignment-loss effect.
A single-seed exposed development subset cannot establish broad robustness. All cases, both gains and losses, are retained.
