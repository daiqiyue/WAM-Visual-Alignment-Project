# Do more accurate object locations improve robot control?

**A paired test of continuous coordinates in demonstration transfer**  
Research draft · 15 December 2026 · Six LIBERO tasks

## Abstract

When two localization systems disagree, choosing one estimate at a time can discard useful information. We evaluate a different interface. A frozen visual representation produces continuous horizontal coordinates that directly adjust a demonstrated wrist trajectory. We hold the initial state, selected motion, vertical coordinates, feedback law and gripper schedule fixed between estimators.

Across 768 new simulated starts we compare an existing regularized location head, a direct kernel regressor and a residual estimator trained only on clean demonstrations. Over three previously studied appearance changes, the residual method reduces mean planar squared error from 162.95 to 102.60 mm². It improves completion on these edits. The paired change is **+8.90 [+7.68, +10.13] percentage points** relative to the regularized head, with 592 gains and 182 losses. The comparison with direct regression favors the full readout.

[[PRIMARY]]

Each point compares three estimators on a shared motion. The 18,432 executions reuse 768 physical starts. Intervals resample those starts within tasks. These are custom development resets using known appearance settings. This study addresses a fixed demonstration controller and makes no claim about new task families or a full benchmark.

---

# 1. Separate a better estimate from a better choice

## Why revisit the interface?

Suppose each of three objects has two candidate positions. A selector can offer at most eight layouts. An estimate halfway between two plausible positions may be closer to the actual object than either option. The same restriction arises when adapting a wrist trajectory. Moreover, reaching a wrist target more accurately may still be insufficient to secure a grasp or complete both placements.

An earlier local study measured every layout of two frozen heads on 168 combinations of image, visual fit and reference motion from 42 demonstrations. A continuous estimate had lower planned wrist error than all available layouts on 128 of these trials. Selecting a coordinate from the old heads separately at each site completed 131 trials against 133 for a fixed baseline. That rule failed its evaluation criterion. We keep this result separate. The earlier study used privileged motion selection and heights. It motivated a new experiment in which continuous coordinates reach the controller directly.

## Related work and the question tested here

[DINOBot](https://arxiv.org/abs/2402.13181) uses visual transformer features for demonstration retrieval and spatial alignment. [Vitiello and colleagues](https://proceedings.mlr.press/v229/vitiello23a.html) studied the interaction between pose estimation and trajectory transfer for one-shot imitation. [K-VIL](https://arxiv.org/abs/2209.03277) uses keypoints to represent geometric task constraints. These works establish a strong precedent for using geometric estimates to transfer actions. We make no priority claim for that idea.

Our comparison conditions on the same retrieval decision, including on images where retrieval is wrong. We measure how much a supervised continuous readout changes the robot’s actions, whether this change helps both placements and whether a simpler continuous regressor achieves similar results. This design isolates replacing the XY readout within one system. It cannot identify a single loss term as the cause of a difference.

## Three comparisons, one primary endpoint

1. **Continuous vs Equal.** Does direct use of the residual estimator improve completion under the three edits?
2. **Continuous vs Kernel.** Is there evidence of added value beyond simple regression?
3. **Relative to clean.** Is the change under the edits larger than the change on the unmodified cameras?

We fixed these comparisons and the new reset seeds before rendering. All previous pilot and development findings were known. No parameter changed after the protocol was fixed.

---

# 2. From two images to one executed motion

## Visual supervision

The training data consist of 186 clean LIBERO-10 demonstrations across six tasks. Two complementary fits exchange the visual training half and motion library within each task. We reuse the same partitions and a held-out set of 42 demonstrations. Each out-of-fold location prediction excludes the training query itself. The residual model combines those out-of-fold predictions and clean coordinate labels for training. Both fits share the training set and do not provide independent training seeds.

The initial external and wrist cameras each produce a 128 × 128 RGB image. Frozen [DINOv2](https://arxiv.org/abs/2304.07193) features are projected to a 14 × 14 grid with 32 channels per camera. Each movable landmark has 81 fixed candidate locations at 1 cm spacing. Camera geometry maps those points to the feature grids. The same grid serves all three readouts.

**Equal.** A linear score plus a learned prior defines a distribution on the lattice. Its mean supplies a position. Training also penalizes coordinate error and sensitivity to grid perturbations equally across movable landmarks.

**Kernel.** Concatenate bilinear descriptors from both views at all 81 positions. Regress landmark XY directly using a centered linear kernel. Ridge strength equals one tenth of the mean centered training self-similarity. There are 40 landmark regressions over the two fits and six tasks.

**Continuous.** Take the midpoint of Equal and the original discrete-target head. Predict the vector from that midpoint to the true position with a shared seven-coefficient regression. Inputs encode the kernel estimate, prior, average mode, skew, head disagreement, projection of the prior direction onto the normalized covariance and variance-weighted disagreement. Divide millimetres by five and clip components to ±4. Use a ridge penalty of 0.05 and average squared two-dimensional error over landmarks within site, sites, demonstrations and tasks. At inference the residual shifts the midpoint directly. There is no binary source decision or outcome predictor.

## Transfer rule

For each fit and image condition, the original head picks six nearest training motions in wrist-relative geometry. The motion with the highest smoothed training success frequency supplies the common reference. At each demonstrated wrist position, an anchor at distance d metres receives weight proportional to (0.01² + d²)⁻³ᐟ², normalized jointly with the start wrist. The weighted shift translates the demonstrated target. Every eight commands a feedback correction uses the measured wrist pose. All estimators retain Equal heights and fixed landmarks. Feedback can diverge after the first action.

---

# 3. A paired simulation experiment

Within the six [LIBERO](https://arxiv.org/abs/2306.03310) tasks each start has two placement goals. Task 6 additionally requires a powered stove. The six templates per visual family use previously exposed [LIBERO-Plus](https://arxiv.org/abs/2510.13626) settings. Light and texture are applied to render replicas with the same physical state. Sensor noise affects the external image. These are project-generated starts with a restricted subset of visual perturbations. The original task logic and object dynamics remain fixed.

We evaluate 128 new starts per task, two visual fits and four appearances. Each of the resulting 6,144 inputs defines a triplet. We rerun from a cold initial state for each method, stop at success, termination or the original demonstration horizon capped at 520 commands, and count every valid failure. The 18 reverse-order technical repeats are outside all denominators.

## Completion counts

| Appearance | Equal | Kernel | Continuous | Gains / losses | Paired change, pp |
|---|---:|---:|---:|---:|---:|
| Clean | 1,283 | 1,332 | 1,388 | 151 / 46 | +6.84 [+5.08, +8.66] |
| Lighting | 1,260 | 1,358 | 1,414 | 185 / 31 | +10.03 [+8.27, +11.85] |
| Texture | 1,022 | 1,102 | 1,142 | 206 / 86 | +7.81 [+5.73, +9.90] |
| Sensor | 1,099 | 1,179 | 1,235 | 201 / 65 | +8.85 [+6.71, +11.00] |
| All edits | 3,381 | 3,639 | 3,791 | 592 / 182 | +8.90 [+7.68, +10.13] |

Each appearance has 1,536 trials per arm. Edited views pool 4,608. Positive differences favor Continuous over Equal. A physical start contributes six edited contrasts and two clean contrasts. The reported edited rates are **73.4% Equal, 79.0% Kernel and 82.3% Continuous**.

## What changes at the start level?

After averaging the six edited decisions per start, Continuous improves 334 starts, worsens 84 and ties 350 relative to Equal. The clean contrast is +6.84 [+5.08, +8.66] points. The difference between edited and clean contrasts is **+2.06 [+0.20, +3.91] points**. Both planned lower bounds are positive. The gain is larger on edited images than on clean images within this panel.

## Uncertainty and scope

Each of 20,000 paired bootstrap replicates resamples 128 starts within each task, preserving all fits, appearances and methods at once. We use PCG64 seed 15122673 and two-sided percentile intervals. The primary analysis weights tasks equally. Secondary intervals are descriptive and unadjusted. The estimates condition on six tasks, their motion libraries, the fitted models and the fixed visual settings.
---

# 4. Does the accuracy gain survive visual changes?

[[GEO]]

| Condition | E location | K location | C location | E path | K path | C path |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 81.93 | 59.93 | 48.27 | 57.15 | 42.50 | 34.03 |
| Lighting | 94.43 | 75.76 | 58.57 | 66.58 | 53.18 | 41.27 |
| Texture | 192.33 | 126.41 | 114.72 | 137.31 | 86.70 | 80.50 |
| Sensor | 202.09 | 150.96 | 134.52 | 130.79 | 106.08 | 89.12 |
| All edits | 162.95 | 117.71 | 102.60 | 111.56 | 81.99 | 70.30 |

The table uses squared distances in mm². E, K and C denote Equal, Kernel and Continuous. Location is the mean squared planar error, averaging landmarks within physical sites. Path is the mean squared deviation of scheduled planar wrist targets from the registration that uses true XY. Every arm uses the same demonstration per input. The calculation covers the scheduled horizon, independent of early success. Ground truth enters this evaluation after the predicted coordinates were frozen.

On edited images the change against Equal is -60.35 [-63.88, -56.93] mm² for location and -41.26 [-43.83, -38.75] mm² for path. Against Kernel the location difference is -15.11 [-17.58, -12.11] mm². On clean views the corresponding mean distances to the object sites are 6.96 mm for Equal and 5.00 mm for Continuous. The development sample includes all starts, even resets with large errors.

## Limits of discrete assignment

For each input we computed the planned errors for all 8 or 16 ways of choosing Original or Equal at each site. A shared stove has a single switch. Continuous has lower planned error than every such combination on 3139/4,608 edited inputs. Within those inputs we observe 493 gains and 89 losses against Equal. The candidates define a geometric reference only. No simulated performance was assigned to unexecuted combinations.

---

# 5. Which tasks account for the difference?

[[TASKS]]

| ID | Objects | Equal | Kernel | Continuous | C − E, pp |
|---|---|---:|---:|---:|---:|
| T0 | Two mugs | 469 | 640 | 595 | +16.41 |
| T1 | Mug and pudding | 489 | 508 | 555 | +8.59 |
| T4 | Soup and cheese | 716 | 681 | 738 | +2.86 |
| T5 | Soup and sauce | 482 | 475 | 563 | +10.55 |
| T6 | Two moka pots | 627 | 681 | 670 | +5.60 |
| T7 | Cheese and butter | 598 | 654 | 670 | +9.38 |

Each task includes 128 starts, two visual fits and three edits. Continuous beats Equal in 6 tasks and falls behind in 0. A task-level comparison is descriptive. There are only six independent task categories and a single fixed template per task and edit.

## Sensitivity to visual fit and task composition

| Edited comparison | Paired change, pp | Fit 0 | Fit 1 | Leave-one-task-out range |
|---|---:|---:|---:|---:|
| Continuous vs Equal | +8.90 [+7.68, +10.13] | +9.42 | +8.38 | [+7.40, +10.10] |
| Continuous vs Kernel | +3.30 [+2.15, +4.47] | +3.78 | +2.82 | [+1.67, +5.13] |
| Kernel vs Equal | +5.60 [+4.25, +6.92] | +5.64 | +5.56 | [+2.27, +7.63] |

For the primary contrast, equally resampling six tasks from the observed task means gives a central 95% range of [+5.69, +12.33] points. We enumerate all 46,656 ordered draws. This sensitivity analysis changes the unit of analysis. It does not add new tasks or quantify variation across training seeds.

---

# 6. Clean retention and new recoveries

A method can increase edited success by preserving tasks that used to break, by recovering clean failures or by starting from stronger clean performance. For a clean indicator C and the edited outcome Y, the following equality holds per matched trial.

<div class="eq">Y = C + (1 − C) Y − C (1 − Y)</div>

| Method | Clean × 3 | Breaks | Recoveries | Edited success | All four / 1,536 |
|---|---:|---:|---:|---:|---:|
| Equal | 3,849 | 693 | 225 | 3,381 | 763 |
| Kernel | 3,996 | 559 | 202 | 3,639 | 917 |
| Continuous | 4,164 | 568 | 195 | 3,791 | 937 |

The clean indicator is reused once per edit for the accounting identity. The rightmost column counts a start and visual fit only when **all four appearances** succeed. A single start still contributes two correlated visual fits. Requiring all appearances under both visual fits gives 244 starts for Equal and 327 for Continuous among 768.

## Compare like clean outcomes

| Clean outcome | Paired edits | Only Continuous succeeds | Only Equal succeeds | Net |
|---|---:|---:|---:|---:|
| Both succeed | 3,711 | 356 | 123 | +233 |
| Neither succeeds | 306 | 58 | 17 | +41 |
| Continuous only | 453 | 154 | 23 | +131 |
| Equal only | 138 | 24 | 19 | +5 |

A second breakdown compares whether the retrieval module selected the same training motion under clean and edited images. The reference under the edit is always shared across the three methods. With an unchanged reference, Continuous gains 461 and loses 162 among 3,928 pairs. With a changed reference, it gains 131 and loses 20 among 680 pairs. Scene difficulty and donor changes can covary. These strata cannot identify the effect of forcing a particular donor.

## Distance to a clean plan

Keeping the clean demonstration fixed in an offline geometry calculation gives mean RMS plan drift under edited estimates of 5.73 mm for Equal, 5.21 mm for Kernel and 5.44 mm for Continuous. This measures consistency with the same estimator’s clean position estimate. A consistently biased estimator can have small drift.

---

# 7. Geometry and realized behavior

## The observed commands

We recalculate every issued seven-dimensional command from the initial reference, predicted positions, measured feedback poses and the controller’s clipping and gripper rules. Over edited trials the median first-packet arm RMS difference for Continuous vs Equal is 0.000022 in normalized action units. On 2962/4,608 pairs the wrist positions differ by at least 1 cm at some shared packet time. The comparison ends when either run stops. Two trajectories share an initial state and may diverge immediately thereafter.

Of 774 edited pairs with different outcomes, 167 favor the method with the **larger** planned error. For the group where Continuous lowers planned squared error there are 3,359 inputs, 519 gains and 94 losses. In the rest there are 1,249 inputs, 73 gains and 88 losses. Comparisons within these groups are descriptive. The groups depend on the predictions and true coordinates.

[[EXAMPLE]]

The top row is start 1201521000, fit 0, texture, motion 121. The bottom row is start 1201521001, fit 1, sensor, motion 105. We show the first edited gain and loss ordered by seed, visual fit and view within the respective directions. Both are included regardless of distance, timing or visual quality. The local interactive viewer covers every triplet.

## Failure attribution

The outcome predicate is read directly from the simulator. A failure can have one satisfied placement, two unsatisfied placements or, in the stove task, incomplete activation. We retain every failed predicate string and stop reason in the private record. Terminal predicates and wrist traces do not establish when a grasp failed, which object was contacted or whether a collision occurred.

---

# 8. How much does each component establish?

## Primary result

Continuous vs Equal on edited inputs gives +8.90 [+7.68, +10.13] points. Relative to direct regression the paired contrast is +3.30 [+2.15, +4.47] points. The comparison with direct regression favors the full readout. The direct regressor vs Equal gives +5.60 [+4.25, +6.92] points. The two continuous estimators also differ in their training signal, their use of priors and whether they use both discrete readouts. A comparison of complete systems cannot establish a separate causal effect of a specific vector feature.

## A panel shift worth reporting

Under Equal, mean squared location error over edits was 328.14 mm² on the old development set and 162.95 mm² on these starts. The corresponding per-start medians are 114.45 and 115.94 mm². The largest old start, 1201428026 on task 7, contributes 46.3% of the old error sum. Its most displaced landmark lies 587.16 mm from that landmark’s training median in XY. The largest absolute height deviation in that scene is 443.20 mm. The records do not explain the cause of the extreme reset.

The two panels differ in physical starts and cannot serve as treatment and control. We retain the extreme case in its original panel. The present comparisons pair estimators on identical starts. Reporting both the mean distance and the mean squared distance exposes the influence of large errors.

## Boundaries

This study changes only the movable planar coordinates supplied to a reference controller. It leaves the image-based retrieval step fixed across arms on a given view. No text, object category, camera pose or physical perturbation was added. We did not train Cosmos, evaluate the full LIBERO-Plus benchmark or use the reserved 306 cases. The protocol uses known settings at new starts with two complementary training partitions.

## Conclusion

The measured effect on the supplied coordinates is distinct from the observed effect on completion. Both planned lower bounds are positive. The gain is larger on edited images than on clean images within this panel. Any claim about a different learned action policy, real-world tasks, unseen templates or general robustness would require a new controlled test. No such claim follows from a lower geometric error alone.

---

# Appendix. An auditable path from images to actions

**Design.** Physical reset seeds are 1201521000 + 1000 × task + j, with j from 0 to 127. Six clean development image sets and the previously exposed lighting, background and sensor templates are held fixed. Initial poses are generated in the original simulator. Both cameras are rerendered in replicas with matching geometry. The sensor edit leaves the wrist image unchanged. The replicas do not control the robot. No external upload or training-time edit was used.

**Separation.** The prior supervision and scalar action calibration are frozen. The latter is unused here. Clean training labels fit the location predictors. The selector uses the original discrete head and its training library. Query truth is separate from controller inputs. The controller receives the chosen motion, initial state for reset and predicted coordinates. No evaluation outcome determines an arm, motion, reset or training update. No overhead from a second teacher is hidden in the inference path. The visual backbone is frozen and shared.

**Reconstruction.** The earlier positions and reference choices were reproduced exactly on 48 historical inputs. For this panel, a second implementation projected both camera grids, recomputed the kernel and residual readouts, and reconstructed all 6,144 nearest-six menus and selected references. Its largest coordinate discrepancy was 7.77e-16 m. An independent registration calculation verified every stored shift and every planned trajectory difference. Both opening images and the reset are held fixed across the three decisions for a given input.

**Physical replay checks.** The six initial-state signatures cover simulated physical state, control, solver warm start, controller orientation and position targets, and the gripper command. Every arm checks its initial pose. Replaying the 18 technical trials in reverse order reproduced command and terminal digests, goal predicates and horizon. The first runs appear once in the sample. These checks address order effects within these runs and do not imply deterministic behavior on other machines.

**Score reconstruction.** 4,990,614 executed steps and 630,586 feedback packets were verified. The maximum absolute reconstructed action discrepancy was 0.00e+00. A second analysis reads the raw predicate and command records and resamples the paired starts by direct indexing. All 18 contrasts, including the edited-minus-clean contrasts, reconcile with the weighted computation within 1.11e-16. The accompanying private bundle contains the numerical records, failed job evidence, reproduction code and checksums.
