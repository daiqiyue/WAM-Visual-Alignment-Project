# Fresh multi-layer head: measured learning progress

2026-11-20T01:06:21.927758+00:00

Frozen-C0 readout baseline, not an alignment method. Actual full-C0 GPU16-update/FP32AdamW/RNG/next-update proof passed; fixed20k fitting is completed and independently verified.

| Total optimizer updates | Full142 action FM | Validation episodes |
|---:|---:|---:|
| 0 | 1.134600842 | 71 |
| 1000 | 0.125792573 | 71 |
| 2500 | 0.085645755 | 71 |
| 5000 | 0.077870550 | 71 |
| 10000 | 0.065345683 | 71 |
| 15000 | 0.070086516 | 71 |
| 20000 | 0.070303865 | 71 |

Only actual measured points are listed; no interpolation or convergence claim. The decline from random initialization shows validation-target learning, not clean/OOD control improvement. The value remains much higher than the native-policy historical reference, but architecture/freeze/batch/exposure/LR differ, so this is not a single-loss causal comparison.

Current update-log snapshot (2026-11-20T01:15:56.657617+00:00): 6355 retained head updates; last100 action FM mean 0.060907609. The first5000updates actually used all5000cache windows/all308episodes, with160000window exposures and640000action-noise evaluations. Repeated noise/windows are not independent demonstrations. Validation stays142windows/71separateepisodes; no Plus images or augmentation enter training.

The checkpoint is fixedfinal20000. Clean/OOD outcomes are unavailable; no checkpoint is selected from rollout scores. Actual queued evaluation is capacityCPU7181586 → cleanGPU7181587 → summaryCPU7181588, gated on actualfinal20k/independentCPU and main-completion capacity. OOD is not submitted. Actual AGRA/S-VAM integration remains open.

[Measured validation CSV](validation_measured.csv) · [Actual GPU16 proof](GPU16_completed_review.json) · [Status](STATUS.md)

At step5000 the full validation actionFM is9.078% lower than step2500. This is continued target improvement, not proof of adequate training or control benefit. Source inspection confirms both loss and sampling use the current FP32 master weights via the same functional-call dispatch, rather than stale template weights. Actual final-model GPU deployment/physical-action checks are still pending.

Actual10k full142 actionFM=0.065345683, 16.084% below5k. Matched episode means improve in53/71, worsen in18/71; task means improve in7/10, worsen in3/10. These are validation-loss comparisons on the same measured windows/noise rules, not simulator success or general robustness. See validation_pairing_5000_10000.json and per-task/per-episode CSV. Keep the fixed20k budget and final-only choice; convergence and control remain unproven.

Final20k training completed and GPU/independentCPU verified (2026-11-20T01:54:35.394855+00:00). Validation15k=0.070086516,20k=0.070303865, both above10k=0.065345683. The late curve does not support continued monotonic validation improvement. Last1000training updates meanFM=0.024181765; training/evaluation modes and sampling differ, so their gap alone is not a causal overfitting diagnosis. Do not automatically add steps. Keep the lockedfinal20k and obtain actualclean before deciding another training experiment. No newclean/OODresult yet.

Allocated GPU time5079seconds=1.410833H100hours includes staging, feature extraction, head fitting, validation and saving; it is not pure optimizer time. CPU final verification96seconds. Separate exact cache/fitting stage wall times are unavailable in these logs. Checkpoint71,197,715bytes, FP32parameters/AdamW/RNG and physical actions exact; data5000unique windows/all308trainepisodes,640000windowexposures/2560000action-noise evaluations. Those are not independent demonstrations.

[Actual completed learning-curve PNG](/path/to/shared/assets/cosmos_visual_alignment/v112_fresh_head_evaluation/learning_figures/CPU_7183024/action_loss.png) · [PDF](/path/to/shared/assets/cosmos_visual_alignment/v112_fresh_head_evaluation/learning_figures/CPU_7183024/action_loss.pdf). CPU7183024 COMPLETED0:0/16seconds; generated from all20krawlosses and7actualvalidationpoints, AI visually inspected. New258048bytes are charged inside the already admitted evaluation asset cap, not a new unreserved Shared namespace.

2026-11-20 UTC CPU late-validation analysis completed on all predeclared checkpoints/groups: 10k→20k improves81/142windows,35/71episodes,3/10tasks; worsens61/142windows,36/71episodes,7/10tasks. MeanFM rises7.59% while medianwindowdelta isnegative; larger regression magnitudes raise the mean. This is uneven validation progress, not a causal overfitting diagnosis or control score. Final20k deployment selection unchanged, no extra steps. [All paired measurements and report](learning_review/late_validation/findings.md).

2026-11-20: Actual final20k cleanGPU7183545 and independentCPU7181588 completed18/20(90%). This resolves the earlier missingclean evidence; it does not prove OODgain or alignmentintegration. Two valid520stepfailures retained, no model swap or extra steps. [Completed clean report](../v112_fresh_head_evaluation/clean_findings.md). PrelockedOOD120submitted7184129 but waits freshcapacityafter mainCPU, not run.
