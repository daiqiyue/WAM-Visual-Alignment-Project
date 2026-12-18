# Clean support for action-time receiver supervision

This is an offline label audit of the two original clean porcelain-mug placement tasks, using the already frozen, independently registered train and validation windows. The sample has 46 independent training episodes and nine independent validation episodes in total. A lead includes only the subset with an eligible same-time label. The held-out labels are used for measurement. The nominal plate pose, desired relative position and empirical per-task error radius come exclusively from existing original training demonstrations. The radius is a demonstrated opening error reference, not the LIBERO success predicate or a fitted reachability limit.

| Commands before opening | Training outside the reference band | Clean validation outside the band | Validation cases reclassified by using the task-prior plate position | Mean validation plate-prior error |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 25/46 | 7/8 | 1/8 | 2.03 cm |
| 8 | 6/41 | 4/8 | 2/8 | 2.09 cm |
| 0 | 4/42 | 1/8 | 5/8 | 1.96 cm |

The five extra flags at opening from the nominal plate reference all describe already-within-band frames as outside. At that time no registered clean validation example requires more than 3 cm of horizontal movement toward the training-relative target. At lead 16 three of eight validation examples require more than 3 cm and seven are outside their task's training opening band. This establishes natural pre-release geometric variation and a risk of unnecessary correction if the destination estimate uses only a task mean. It does not establish that the action controller can rescue a placement, or that an encoder can estimate the live plate location under perturbation.

An independently completed early-versus-late receiver readout supports retaining the early receiver estimate when the closing mug occludes the plate. On its nine clean plate episodes, early-image DINOv2 had 0.965 cm mean 3D receiver error and the late center and boundary readouts had 1.262 and 1.217 cm. Rays to the plate-center neighborhood were much more occluded before opening. This motivates supervising the cup and receiver at their informative times. The plate error results are 3D and use their own registered frames. They are not compared numerically to the 2D band distances above. [Previous receiver report](../../release_orientation/findings.md)

No model was refit, and no protected data or Plus examples were used as training or calibration. [Per-window calculations](clean_support.json) · [Physical deadline comparison](protocol.md)

## Calibrating how far the mug moves within an existing action chunk

The original clean trajectory library contains synchronized Cartesian commands and wrist poses. I joined it to verified held-mug snapshots at leads 16, 8 and 0. The maximum mismatch between the demonstrated and registered wrist positions was 0.037 cm. I kept intervals with a closed command throughout, leaving the full task out when fitting a scalar response to the sum of horizontal commands over an eight-step interval. The two fits see 20 and 21 clean episodes respectively. The evaluated task contributes 20 or 21 distinct episodes at horizon 8, with equal weight per episode.

| Held-out task | Error assuming no motion | Error using the nominal 5 cm per command unit | Error with clean motion calibration | Error using the measured wrist displacement |
| --- | ---: | ---: | ---: | ---: |
| Cup and second mug | 1.175 cm | 3.779 cm | **0.751 cm** | 0.404 cm |
| Cup and pudding | 0.795 cm | 4.189 cm | **0.641 cm** | 0.404 cm |

The calibrated effective response is 0.71–1.10 cm per summed command unit across the two training folds. At horizon 16, the same coefficients give 1.141 and 1.193 cm errors. This provides a clean regression check for motion scale, not an upper bound on motion under corrective commands. It uses demonstrated commands and their observed outcomes. Actual response to an added residual and remaining safe clearance must be validated separately in closed loop. [Calibrator and episode-level support](clean_motion.py) · [Per-window motion and held-task results](clean_motion.json)

## Support for supervising short action budgets

An action-budget label that asks whether displacement fits within the full available time saturates on these clean data. All 41 lead-8 and all 46 lead-16 training windows meet the calibrated threshold once the full permitted allowance is included. The same unaltered lead-16 frames give 14/46 outside the threshold if only two commands are allowed, and 8/46 if four are allowed. Across all leads, 25/46 original training episodes and 7/9 original validation episodes have at least one sign change under a shorter allowable budget. These hypothetical allowances reuse the recorded labels and observations. They do not add physical trajectories, change environmental appearance or measure actual recovery.

The proposed classifier uses a sigmoid of the signed margin and a binary target from the clean coordinates. Directly regressing the difference between true and predicted signed margins would subtract the same command-review budget twice and reduce to a distance loss. A distance-only comparison is therefore essential. The current data verify support for the shorter-horizon labels. No visual estimator has been trained on them. [Full-window label support](deadline_label_support.json) · [Shorter-horizon counts and unique episode support](short_budget_support.json)
