# Transfer of clean-trained contact scores

All 59 first empty-grasp alarms passed the recorded RGB reset, action prefix, aperture and simulator contact checks. This cohort contains 57 exposed perturbation cases and two exposed clean cases. There were 43 held objects and 16 empty grippers at the alarms. The three readouts were frozen before replay. Their original fit used only the original clean LIBERO-10 split.

| Frozen readout at threshold 0.5 | Correct held | Correct unheld | Balanced accuracy |
| --- | ---: | ---: | ---: |
| Proprioceptive and action history | 18/43 | 9/16 | 49.1% |
| Two-view DINOv2 and history | 24/43 | 12/16 | 65.4% |
| Permuted-image training control | 23/43 | 6/16 | 45.5% |

Against proprioceptive history, aligned DINOv2 corrected 11 held and four unheld decisions, and lost five held and one unheld decisions. The image-permutation comparison suggests that correctly paired visual features inform the contact readout. A controller that switches on every DINOv2 unheld prediction would still switch during 19 real grasps. These are observation-level results from an alarm-selected development cohort.

## Clean-only conservative thresholds

One global threshold for each frozen head was set from its original clean training episode minima. The thresholds did not use development scores or validation labels for calibration. At these thresholds, the two-view model retained 12/16 empty detections while wrongly flagging 17 of 43 held objects. The proprioceptive comparison flagged 14 held and nine empty. The permuted-image control flagged 15 held and two empty. In the separate clean validation set, the three heads flagged one, two and one held episodes out of 70. None passed the precommitted four-error ceiling for held cases under perturbation. No learned readout was promoted to closed-loop deployment.

A separate diagnostic executed the original fallback at all 16 physically verified empty alarms. The original controller and the immediate fallback each completed 3/16 tasks, with zero changes in paired outcomes. This measures the opportunity of that action at the fixed alarms using privileged case selection. It provides no visual-policy score. [Completed paired diagnostic](verified_empty_return/verified.json)

[Frozen 59-case scores](contact_transfer_verified.json) · [Calibration rule](contact_guard_calibration.md) · [Admission receipt](contact_guard_calibration_verified.json) · [Action diagnostic](verified_empty_return.md)
