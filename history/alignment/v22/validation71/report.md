# v22 固定142窗口离线验证

Fixed142 held-out post-training windows/71episodes. Keep separate from20-window curves; moving teacher vs fixedC0 diagnostic distinguished. No offline-to-control claim, checkpoint selection or future teacher at execution. C0 had libero_all pretraining.

| Metric | vs background augmentation | vs uniform Memory |
|---|---:|---:|
| mean_action_loss | -2.497% | -0.275% |
| mean_photometric_action_loss | -4.975% | -0.224% |
| mean_official_optical_action_loss | -2.560% | +0.076% |
| mean_background_action_loss | -5.239% | +0.006% |
| mean_video_loss | +0.160% | +0.025% |
| mean_alignment_loss | -32.924% | +4.410% |
| mean_fixed_C0_clean_memory_error | +227.807% | -9.201% |
| mean_fixed_C0_photometric_memory_error | +11.828% | -3.516% |
| mean_fixed_C0_official_optical_memory_error | +5.508% | -2.617% |
| mean_fixed_C0_background_memory_error | -11.822% | -1.912% |

实际分配GPU 464 秒；旧两个endpoint不重计。全部原20窗口的原有scalar完全一致后才接纳新142结果。
