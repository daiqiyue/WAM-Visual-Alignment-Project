# Selection before committing to a clean demonstration

The previous direct-development result was 23/30 on the exposed lighting, background and sensor cases and 8/10 clean. This round studies clean retrieval with the same scene estimator and control. It does not use the previous OOD outcomes for fitting or selecting coefficients.

| Clean donor selection | Whole task | Changed donor vs original | Gains / losses vs original | New simulations |
|---|---:|---:|---:|---:|
| Original geometry | 53/70 | 0 | 0 / 0 | 10 baseline rechecks |
| Start-hand penalty | 55/70 | 24 | 5 / 3 | 24 |
| Grasp-time penalty | 53/70 | 1 | 0 / 0 | 1 |
| Start-hand penalty with calibrated variance | 55/70 | 24 | 5 / 3 | 0 |
| Grasp-time penalty with calibrated variance | 53/70 | 1 | 0 / 0 | 0 |

The existing warp predicts a mean planar mismatch of just 0.53 mm at grasp for the original chosen demonstrator, and 0.51 mm for the grasp-time variant. This is a geometry score and leaves realized control error unmeasured. The original warp already emphasizes the object anchor when the hand is close. Adding the estimated covariance changed none of the 140 matched choices relative to their corresponding point variants. Both grasp-time variants stayed below the locked clean promotion threshold.

All 70 starts were checked against seven frozen simulator/controller hashes. One baseline per task was physically rerun and matched the original full action hash and success. The actual 35 new clean simulation trajectories came from the baseline rechecks and new selected donors. Identical choices reused their verified trajectory. A first CPU launch failed before scoring because an XYZ displacement reached an XY cost; correcting the slice restored the declared scoring formula. The failed attempt and original source are retained.

[Point-estimate clean replays](CPU_7573480/paired_cases.csv) · [Variance control replays](risk_CPU_7573481/paired_cases.csv) · [Initial failure log](CPU_7573396/part-0.log)

## Clean posterior behavior and room for better retrieval

Calibration used 918 moving landmarks in 308 original training episodes, with complete episodes assigned to folds. The fitted variance scale is 0.218. On 208 movable landmarks in 70 validation starts, empirical XY RMSE was 0.662 cm and the predicted RMS radius 0.763 cm. Empirical errors from lowest to highest predicted-uncertainty quartile were 0.518, 0.606, 0.608 and 0.864 cm. This is a descriptive clean localization result. The landmarks within an episode are correlated.

The 157 distinct labeled physical transfers in the prior and point-estimate experiments include a successful alternative donor for 10 of the 17 original failures. The resulting retrospective 63/70 ceiling assumes knowing outcomes and has no deployable success rate. For seven starts, all donors actually tested failed. Either better donor selection or changes to how selected trajectories are executed could still matter.

[Clean variance calibration](uncertainty_7573438/verified.json) · [Independent error quartiles](uncertainty_readback.json) · [Retrospective ceiling before the scene-relation test](ceiling_before_relation.json)

## Relative object and destination layout

The matched source-only rule emphasized the same picked object without using its destination. It achieved 54/70 clean completions. The task-relation rule achieved 56/70. Compared with geometry, the relation rule recovered five failures and lost two successes. The matched source-only alternative recovered six and lost five. The two rules chose different donors on 27/70 starts. Their table reuses exact old selections and adds 34 actual new clean simulations. The report phase of job 7573566 used the system Python, which lacked h5py. All 140 paired records survived, and re-running only the summary with the project model environment verified the complete dataset.

Among the expanded set of 184 distinct clean transfers, the best observed donor per case could complete 64/70. This mechanism diagnostic assumes hindsight and uses no new OOD cases. The frozen relation rule passed the predeclared clean criterion. The registered direct development jobs compare both rules with matched original controls.

[Clean relation outcomes](relation_CPU_7573566/paired_cases.csv) · [Clean qualification](relation_CPU_7573566/verified.json) · [Hindsight ceiling after relation test](ceiling_combined.json) · [Direct protocol](direct_protocol.md)

## Direct LIBERO-Plus development control

| Condition | Clean | Lighting | Background | Sensor | All OOD |
|---|---:|---:|---:|---:|---:|
| Native v184 | 10/10 | 9/10 | 4/10 | 5/10 | 18/30 |
| Original scene geometry | 8/10 | 9/10 | 8/10 | 6/10 | 23/30 |
| Source-only distance | 7/10 | 8/10 | 7/10 | 6/10 | 21/30 |
| Object-to-destination distance | 6/10 | 7/10 | 8/10 | 6/10 | 21/30 |

The object-to-destination rule gained two and lost four OOD cases relative to original scene geometry. The descriptive task-bootstrap interval for the OOD difference was −30.0 to +10.0 percentage points. Relative to the matched source-only rule there were three gains and three losses. The result is from one locked exposed physical initialization per task and category. The clean differences on simulator benchmark starts and the 70 demonstration starts go in opposite directions. Different initializations and termination budgets limit the explanatory value of the clean demonstration screen.

Exactly 37 distinct new rollout action streams were executed. The remaining policy-case outcomes use identical historical simulator trajectories or the same newly executed transfer when both rules chose the same donor. The first background attempt reproduced the initial physical state and proprioception but failed both camera hash guards before sending an action. Its replacement reproduced the guarded starts and completed all eight new background transfers. Old initial states, outcome files, and protected cases were retained.

[Direct paired results](direct_results/paired_cases.csv) · [Counts and descriptive task intervals](direct_results/verified.json) · [Background start verification and recovery](background_renderer_recovery.json)

## Physical readback of the two clean losses

All four paired action streams replayed with the exact same initial state and terminal outcome. Both new failures reached sustained bilateral grip and moved the eventual failed goal object by at least 2 cm. In task 0 the soup reached the basket, but the tomato sauce never did. In task 6 the pudding reached the specified region, but the porcelain mug never met the plate predicate. The data locates these two lost clean outcomes after grasp acquisition. It does not isolate which pose or motion difference caused failure.

The final direct recommendation retains the original scene geometry control. The role score and its source-only control both completed 21/30 OOD cases, compared with 23/30 for original scene geometry. Resource use for the full round was 1,947 allocated H100 seconds (0.541 hours), including 209 seconds for the unscored background first-frame rejection.

[Every goal's contact and completion steps](disagreements_7573959/all_goal_stages.json) · [Independent replay verification](disagreements_7573959/verified.json) · [Slurm allocations](allocation.psv)

In the two failed transfers, the last simultaneous finger contact while commanded closed was 34 steps before opening for the tomato sauce and 8 for the porcelain mug. Both successful original transfers retained bilateral contact through the step immediately preceding opening. This narrows the observed failures to maintaining contact and placing after initial acquisition. The point snapshots alone cannot distinguish a slip, rotation within the fingers, or a policy motion that pushed the object out.

[Object movement and contact around release](disagreements_7573959/release_comparison.json)

Shared assets were verified after copy. The final archive contains 77 new files and the entire shared directory measured 398,835,489,792 bytes.

[Shared archive receipt](../grasp_retrieval_shared_receipt.json)
