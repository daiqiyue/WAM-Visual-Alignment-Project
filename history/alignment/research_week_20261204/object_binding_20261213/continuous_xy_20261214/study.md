# When does object localization improve robot control?

**A paired test of continuous coordinates in demonstration transfer**  
Research draft · 15 December 2026 · Six LIBERO tasks

## Abstract

When two localization systems disagree, choosing one estimate at a time can discard useful information. We evaluate a different interface. A frozen visual representation produces continuous horizontal coordinates that directly adjust a demonstrated wrist trajectory. We hold the initial state, selected motion, vertical coordinates, feedback law and gripper schedule fixed between estimators.

Across 768 new simulated starts we compare an existing regularized location head, a direct kernel regressor and a residual estimator trained only on clean demonstrations. Over three previously studied appearance changes, the residual method reduces mean planar squared error from 162.95 to 102.60 mm². It improves completion on these edits. The paired change is **+8.90 [+7.68, +10.13] percentage points** relative to the regularized head, with 592 gains and 182 losses. Against a direct regressor the gain is +3.30 points on edited images and +3.65 on clean images. In a subsequent control, restricting the predictions to blends of three estimates costs 1.82 points [0.98, 2.67] under edits. An extra benefit specific to perturbations remains unresolved.

[[PRIMARY]]

The 18,432 primary executions reuse 768 physical starts. Two subsequent controls add 12,288 executions on those starts. Intervals resample those starts within tasks. These are custom development resets using known appearance settings. This study addresses a fixed demonstration controller and makes no claim about new task families or a full benchmark.

---

# 1. Separate a better estimate from a better choice

## Why revisit the interface?

Suppose each of three objects has two candidate positions. A selector can offer at most eight layouts. An estimate halfway between two plausible positions may be closer to the actual object than either option. The same restriction arises when adapting a wrist trajectory. Moreover, reaching a wrist target more accurately may still be insufficient to secure a grasp or complete both placements.

An earlier local study measured every layout of two frozen heads on 168 combinations of image, visual fit and reference motion from 42 demonstrations. A continuous estimate had lower planned wrist error than all available layouts on 128 of these trials. Selecting a coordinate from the old heads separately at each site completed 131 trials against 133 for a fixed baseline. That rule failed its evaluation criterion. We keep this result separate. The earlier study used privileged motion selection and heights. It motivated a new experiment in which continuous coordinates reach the controller directly.

## Related work and the question tested here

[DINOBot](https://arxiv.org/abs/2402.13181) uses visual transformer features for demonstration retrieval and spatial alignment. [Vitiello and colleagues](https://proceedings.mlr.press/v229/vitiello23a.html) studied the interaction between pose estimation and trajectory transfer for one-shot imitation. [K-VIL](https://arxiv.org/abs/2209.03277) uses keypoints to represent geometric task constraints. These studies establish a precedent for using geometric estimates to transfer actions. We make no priority claim for that idea.

Our comparison conditions on the same retrieval decision, including on images where retrieval is wrong. We measure how much a supervised continuous readout changes the robot’s actions, whether this change helps both placements and whether a simpler continuous regressor achieves similar results. This design isolates replacing the XY readout within one system. It cannot identify a single loss term as the cause of a difference.

## Three comparisons, one primary endpoint

1. **Continuous vs Equal.** Does direct use of the residual estimator improve completion under the three edits?
2. **Continuous vs Kernel.** Is there evidence of added value beyond simple regression?
3. **Relative to clean.** Is the change under the edits larger than the change on the unmodified cameras?

We fixed these comparisons and the new reset seeds before rendering. All previous pilot and development findings were known. No parameter changed after the protocol was fixed.

---

# 2. From two images to one executed motion

## Visual supervision

The training data consist of 186 clean LIBERO-10 demonstrations across six tasks. Two complementary fits exchange the visual training half and motion library within each task. A separate 42-demonstration set informed earlier diagnostics. It is excluded from all fits. Each out-of-fold location prediction excludes the training query itself. The residual model combines those out-of-fold predictions and clean coordinate labels for training. Both fits share the training set and do not provide independent training seeds.

The initial external and wrist cameras each produce a 128 × 128 RGB image. Frozen [DINOv2](https://arxiv.org/abs/2304.07193) features are projected to a 14 × 14 grid with 32 channels per camera. Each movable landmark has 81 fixed candidate locations at 1 cm spacing. Camera geometry maps those points to the feature grids. The same grid serves all three readouts.

**Equal.** A linear score plus a learned prior defines a distribution on the lattice. Its mean supplies a position. Training also penalizes coordinate error and sensitivity to grid perturbations equally across movable landmarks.

**Kernel.** Concatenate bilinear descriptors from both views at all 81 positions. Regress landmark XY directly using a centered linear kernel. Ridge strength equals one tenth of the mean centered training self-similarity. There are 40 landmark regressions over the two fits and six tasks.

**Continuous.** Take the midpoint of Equal and the original discrete-target head. Predict the vector from that midpoint to the true position with a shared seven-coefficient regression. Inputs encode the kernel estimate, prior, average mode, skew, head disagreement, projection of the prior direction onto the normalized covariance and variance-weighted disagreement. Divide millimetres by five and clip components to ±4. Use a ridge penalty of 0.05 and average squared two-dimensional error over landmarks within site, sites, demonstrations and tasks. At inference the residual shifts the midpoint directly. There is no binary source decision or outcome predictor.

## Transfer rule

For each fit and image condition, the original head picks six nearest training motions in wrist-relative geometry. The motion with the highest smoothed training success frequency supplies the common reference. At each demonstrated wrist position, an anchor at distance d metres receives weight proportional to (0.01² + d²)⁻³ᐟ², normalized jointly with the start wrist. The weighted shift translates the demonstrated target. Every eight commands a feedback correction uses the measured wrist pose. All estimators retain Equal heights and fixed landmarks. Feedback can diverge after the first action.

---

# 3. A paired simulation experiment

Within the six [LIBERO](https://arxiv.org/abs/2306.03310) tasks each start has two placement goals. Task 6 additionally requires a powered stove. The six task-specific templates per visual family use previously exposed [LIBERO-Plus](https://arxiv.org/abs/2510.13626) settings. Light and texture are applied to render replicas with the same physical state. Sensor noise affects the external image. These are project-generated starts with a restricted subset of visual perturbations. The original task logic and object dynamics remain fixed.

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

After averaging the six edited decisions per start, Continuous improves 334 starts, worsens 84 and ties 350 relative to Equal. The clean contrast is +6.84 [+5.08, +8.66] points. The difference between edited and clean contrasts is **+2.06 [+0.20, +3.91] points**. This meets the prespecified condition for an extra benefit over Equal on this panel. The edited-minus-clean contrast against Equal is +4.08 in fit 0 and +0.04 in fit 1. Resampling task means gives [−1.52, +5.90] points.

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

Each task includes 128 starts, two visual fits and three edits. Continuous beats Equal on all six tasks. A task-level comparison is descriptive. There are only six task categories and a single fixed template per task and edit.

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

The top row is start 1201521000, fit 0, texture, motion 121. The bottom row is start 1201521001, fit 1, sensor, motion 105. We show the first edited gain and loss ordered by seed, visual fit and view within the respective directions. Both are included regardless of distance, timing or visual quality. The local viewer covers all five conditions per input, including the two exploratory arms.

## Failure attribution

The outcome predicate is read directly from the simulator. A failure can have one satisfied placement, two unsatisfied placements or, in the stove task, incomplete activation. We retain every failed predicate string and stop reason in the private record. Terminal predicates and wrist traces do not establish when a grasp failed, which object was contacted or whether a collision occurred.

---

# 8. How much does each component establish?

## Primary result

Continuous vs Equal on edited inputs gives +8.90 [+7.68, +10.13] points. Relative to direct regression the paired contrast is +3.30 [+2.15, +4.47] points. Across the 768 starts the full readout improves 210, worsens 142 and ties 416 relative to Kernel. It wins on four tasks, with losses of 45 completions on T0 and 11 on T6. The direct regressor vs Equal gives +5.60 [+4.25, +6.92] points. The two continuous estimators also differ in their training signal, their use of priors and whether they use both discrete readouts. A comparison of complete systems cannot establish a separate causal effect of a specific vector feature.

## A panel shift worth reporting

Under Equal, mean squared location error over edits was 328.14 mm² on the old development set and 162.95 mm² on these starts. The corresponding per-start medians are 114.45 and 115.94 mm². The largest old start, 1201428026 on task 7, contributes 46.3% of the old error sum. Its most displaced landmark lies 587.16 mm from that landmark’s training median in XY. The largest absolute height deviation in that scene is 443.20 mm. The records do not explain the cause of the extreme reset.

The two panels differ in physical starts and cannot serve as treatment and control. We retain the extreme case in its original panel. The present comparisons pair estimators on identical starts. Reporting both the mean distance and the mean squared distance exposes the influence of large errors.

## Boundaries

This study changes only the movable planar coordinates supplied to a reference controller. It leaves the image-based retrieval step fixed across arms on a given view. No text, object category, camera pose or physical perturbation was added. We did not train Cosmos, evaluate the full LIBERO-Plus benchmark or use the reserved 306 cases. The protocol uses known settings at new starts with two complementary training partitions.

## Interpreting the primary comparison

Relative to Kernel the residual readout gained 56 clean completions, 56 under light, 40 under texture and 56 under sensor edits. Its edited-minus-clean contrast is −0.35 [−2.13, +1.43] points. The lower and upper bounds allow either sign. Any claim about a different learned action policy, real-world tasks, unseen templates or general robustness would require a new controlled test. No such claim follows from a lower geometric error alone.

---

# 9. Can mixtures explain the geometric gains?

This analysis was designed after inspecting primary results. A stronger alternative to switching between heads is a convex combination for each physical site. The three candidates are Original, Equal and Kernel. A single triplet of nonnegative weights summing to one applies to both landmarks of the stove. We keep the demonstration and vertical coordinates fixed.

## A feasible control and a diagnostic bound

Let W denote the demonstrated trajectory’s normalized anchor weights sampled every eight commands. The starting wrist and fixed landmarks contribute an offset b. For site s and predictor j, write Vₛⱼ for its contribution to the scheduled planar wrist targets. All blends lie in the convex set

<div class="eq">H = { b + ∑ₛ∑ⱼ αₛⱼ Vₛⱼ  |  αₛⱼ ≥ 0,  ∑ⱼ αₛⱼ = 1 for each s }.</div>

Let C be the Continuous plan and Y the plan using true XY. We measure distances using the RMS norm over scheduled XY targets, up to the common reference horizon. **Projected** chooses the feasible plan P closest to C. It uses the same fitted residuals as Continuous and receives no query labels. We saved every projected layout before opening labels for the following bound.

We next project Y onto H to obtain the best possible geometric blend Q with hindsight. Only P is executable from images. Q has no success score. For either target we check the minimum squared distance with a lower bound from linearizing the convex objective over every site simplex. The largest optimization gap was below 10⁻⁸ mm².

## What can a blend match?

| Appearance | Inputs | Continuous | Projected | Oracle blend | C beats every blend |
|---|---:|---:|---:|---:|---:|
| Clean | 1,536 | 34.03 | 37.61 | 28.37 | 599 (39.0%) |
| Light | 1,536 | 41.27 | 46.21 | 33.79 | 562 (36.6%) |
| Texture | 1,536 | 80.50 | 83.69 | 49.48 | 232 (15.1%) |
| Sensor | 1,536 | 89.12 | 91.22 | 54.89 | 231 (15.0%) |
| All edits | 4,608 | 70.30 | 73.71 | 46.05 | 1,025 (22.2%) |

Errors are in mm². On edited inputs, Continuous improves on Projected by 3.41 [2.92, 3.89] mm². It beats all feasible blends on 22.2% [20.9%, 23.7%] of inputs. The earlier 68.1% comparison allowed only discrete choices from two sources. Both the allowable weights and the presence of Kernel change here.

---

# 10. Two additional closed-loop controls

Both follow-ups were defined after the main results. Each used all 6,144 matched inputs, with six duplicate checks outside the denominator. The 768 physical starts and known visual configurations are shared across studies.

**Leave-out** tests access to labels from the target task during calibration. We reproduced the seven archived coefficients using only the other five tasks for each target, with 146 to 162 distinct clean demonstrations. The task-specific localization models, priors and motion library remain available. This measures transfer of the calibrator alone.

**Projected** uses the frozen per-site mixtures from Section 9. We executed each projected layout with the same initial-state checks, packet feedback, action limits and goal predicates as the main intervention. This tests one constrained projection. A different blend could perform better on completion.

| Appearance | Trials per arm | Equal | Kernel | Continuous | Leave-out | Projected |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 1,536 | 1,283 | 1,332 | 1,388 | 1,375 | 1,355 |
| Light | 1,536 | 1,260 | 1,358 | 1,414 | 1,417 | 1,371 |
| Texture | 1,536 | 1,022 | 1,102 | 1,142 | 1,142 | 1,117 |
| Sensor | 1,536 | 1,099 | 1,179 | 1,235 | 1,258 | 1,219 |
| All edits | 4,608 | 3,381 | 3,639 | 3,791 | 3,817 | 3,707 |

[[SUPPLEMENT]]

## Does calibration depend on task-specific labels?

Leave-out achieved 3,817/4,608 under edits against Kernel’s 3,639. Removing the task’s calibration labels preserved a positive average advantage in this test. Four tasks improved against Kernel. T0 lost 52 successes and T6 lost 7. Against pooled Continuous the difference was +0.56 [−0.04, +1.17] points. This comparison does not establish equivalence or select a new checkpoint.

---

# 11. Where does the gain reach the controller?

| Comparison | Edited wins / losses | Edited change, pp | Edited minus clean, pp |
|---|---:|---:|---:|
| Continuous − Equal | 592 / 182 | +8.90 [+7.68, +10.13] | +2.06 [+0.20, +3.91] |
| Continuous − Kernel | 378 / 226 | +3.30 [+2.15, +4.47] | -0.35 [-2.13, +1.43] |
| Leave-out − Kernel | 384 / 206 | +3.86 [+2.73, +4.99] | +1.06 [-0.80, +2.95] |
| Leave-out − Continuous | 113 / 87 | +0.56 [-0.04, +1.17] | +1.41 [+0.22, +2.58] |
| Continuous − Projected | 221 / 137 | +1.82 [+0.98, +2.67] | -0.33 [-1.89, +1.24] |
| Projected − Kernel | 270 / 202 | +1.48 [+0.52, +2.43] | -0.02 [-1.52, +1.48] |

The first method is the reference for wins. Differences are first minus second. Every interval uses the original within-task resampling of physical starts. Reuse of the panel and multiple comparisons make the supplementary contrasts exploratory.

## What happens when we restrict the continuous correction?

On edited inputs, Continuous succeeded on 3,791 and Projected on 3,707. The paired change is **+1.82 [+0.98, +2.67] points**. The same contrast on clean images is +2.15 [+0.78, +3.52] points. This comparison tests one executable projection. We have no upper bound on the success of other blend policies.

Grouping by whether Continuous beat every blend on true scheduled path error gives the following paired counts for Continuous vs Projected.

- Better than all blends — 1,025 inputs, 76 wins and 29 losses, net +47.
- Remaining cases — 3,583 inputs, 145 wins and 108 losses, net +37.

This split uses ground truth after locking the predictions. The groups can differ in scene difficulty and action sensitivity. The subgroup counts cannot establish causal mediation or define a deployable switch.

## Separating stronger clean control from robustness

Relative to Equal, Kernel gains 258 completions on edits and 49 on clean. Continuous adds 152 on edits and 56 on clean relative to Kernel. Counting clean three times for the three edits gives 258 − 3 × 49 = 111 and 152 − 3 × 56 = −16. The sum is 95 additional successes beyond the clean gap on 4,608 paired edits. This accounting identity does not isolate the causal contribution of any feature.

## What the evidence supports

The residual estimator increased average completion over both primary baselines on this six-task panel. Its clean advantage explains much of the gain under visual changes. Neither a smaller XY error nor a smaller wrist error alone establishes control robustness. A test of generalization would need new, previously unseen visual configurations and frozen choices.

---

# Appendix A. When can no convex blend match the plan?

A prediction outside a set of blends need not be more accurate. We use three tests of the stronger claim that the predicted path is closer to the true registration than **every** feasible blend. Each test uses the same scheduled horizon as Section 9. These are diagnostic applications of standard convex geometry.

## Two sufficient conditions

Stack both horizontal coordinates of the scheduled targets, in millimetres, and divide by the square root of the number of targets. Euclidean length is then RMS path distance. Subtracting the same baseline trajectory from every vector leaves distances unchanged. Let C be the prediction, Y the true registration and P the closest point to C in the convex set H. Write d = ‖C − P‖ and e = ‖C − Y‖.

**Radius.** For every blend A, the triangle inequality gives ‖Y − A‖ ≥ d − e. Hence 2e < d suffices. With Y halfway from C to P, the two errors tie, so a larger radius cannot be justified from d alone.

**Direction.** For positive d, take the unit vector n = (C − P) / d. Compute the maximum projection of any feasible path by choosing a vertex for each site separately.

<div class="eq">h = n · b + ∑ₛ maxⱼ (n · Vₛⱼ) &nbsp; &nbsp; m = max(0, n · Y − h)</div>

For every A in H, ‖Y − A‖ ≥ n · (Y − A) ≥ n · Y − h. Thus e < m suffices. For an exact projection h = n · P, so m ≥ d − e. The directional test also works for an approximate normal by recomputing the support h.

## A tighter check using the actual labels

For a feasible approximation Q to the projection of Y, let f(A) = ‖A − Y‖². The tangent plane bounds the minimum from below by f(Q) − max over A in H of 2(Q − Y) · (Q − A). We compute that maximum site by site in uncompressed coordinates. We count a win only if this lower bound exceeds e² by more than 10⁻⁸ mm². The radius test uses a lower bound on d and a 10⁻⁷ mm safety margin.

| Appearance | Inputs | Radius | Direction | Full lower bound |
|---|---:|---:|---:|---:|
| Clean | 1,536 | 4 | 218 | 599 |
| Light | 1,536 | 5 | 180 | 562 |
| Texture | 1,536 | 0 | 44 | 232 |
| Sensor | 1,536 | 0 | 58 | 231 |
| All edits | 4,608 | 5 | 282 | 1,025 |

Columns count qualifying paths and overlap. On edited inputs, 1,025 paths beat all blends by the full check, including 282 certified by the directional test. Y is available only for analysis. These tests cannot decide which action to take or establish an upper bound on success.

---

# Appendix B. An auditable path from images to actions

**Design.** Physical reset seeds are 1201521000 + 1000 × task + j, with j from 0 to 127. Six clean development image sets and the previously exposed lighting, background and sensor templates are held fixed. Initial poses are generated in the original simulator. Both cameras are rerendered in replicas with matching geometry. The sensor edit leaves the wrist image unchanged. The replicas do not control the robot. No external upload or training-time edit was used.

**Separation.** The prior supervision and scalar action calibration are frozen. The latter is unused here. Clean training labels fit the location predictors. The selector uses the original discrete head and its training library. Query truth is separate from controller inputs. The controller receives the chosen motion, initial state for reset and predicted coordinates. The main arms were fixed before scoring. Subsequent controls use all inputs and preserve the fixed motions, images and states. No overhead from a second teacher is hidden in the inference path. The visual backbone is frozen and shared.

**Reconstruction.** The earlier positions and reference choices were reproduced exactly on 48 historical inputs. For this panel, a second implementation projected both camera grids, recomputed the kernel and residual readouts, and reconstructed all 6,144 nearest-six menus and selected references. Its largest coordinate discrepancy was 7.77e-16 m. An independent registration calculation verified every stored shift and every planned trajectory difference. Both opening images and the reset are held fixed across the three decisions for a given input.

**Physical replay checks.** The six initial-state signatures cover simulated physical state, control, solver warm start, controller orientation and position targets, and the gripper command. Every arm checks its initial pose. Replaying the 18 technical trials in reverse order reproduced command and terminal digests, goal predicates and horizon. The first runs appear once in the sample. These checks address order effects within these runs and do not imply deterministic behavior on other machines.

**Score reconstruction.** 4,990,614 executed steps and 630,586 feedback packets were verified. The maximum absolute reconstructed action discrepancy was 0.00e+00. A second analysis reads the raw predicate and command records and resamples the paired starts by direct indexing. All 18 contrasts, including the edited-minus-clean contrasts, reconcile with the weighted computation within 1.11e-16. The accompanying private bundle contains the numerical records, failed job evidence, reproduction code and checksums.

**Supplementary controls.** Independent reconstruction covered 3,321,919 new commands across 419,640 feedback packets. Maximum absolute command difference was 0.00e+00. Each of the 12 supplementary duplicate trials matched its original simulation. The five-condition records retain failures and are indexed by the original seed, visual fit, view and motion identifier.
