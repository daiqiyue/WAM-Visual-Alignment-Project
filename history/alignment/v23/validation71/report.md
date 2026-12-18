# v23 固定142窗口离线验证

Fixed142 held-out post-training windows/71episodes. Keep separate from20-window curves; moving teacher vs fixedC0 diagnostic distinguished. No offline-to-control claim, checkpoint selection or future teacher at execution. C0 had libero_all pretraining.

| Metric | vs background augmentation | vs uniform Memory |
|---|---:|---:|
| mean_action_loss | -1.821% | +0.417% |
| mean_photometric_action_loss | -4.006% | +0.793% |
| mean_official_optical_action_loss | -2.443% | +0.197% |
| mean_background_action_loss | -3.949% | +1.367% |
| mean_video_loss | +0.100% | -0.034% |
| mean_alignment_loss | -28.924% | +10.635% |
| mean_fixed_C0_clean_memory_error | +195.059% | -18.272% |
| mean_fixed_C0_photometric_memory_error | +10.033% | -5.066% |
| mean_fixed_C0_official_optical_memory_error | +3.546% | -4.428% |
| mean_fixed_C0_background_memory_error | -10.354% | -0.279% |

实际分配GPU 354 秒；旧两个endpoint不重计。全部原20窗口的原有scalar完全一致后才接纳新142结果。
