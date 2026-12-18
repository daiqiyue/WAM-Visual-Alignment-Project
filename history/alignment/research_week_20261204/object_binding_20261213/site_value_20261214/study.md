# Which location estimate should the robot use?

**A controlled study of object localization, motion registration and task completion**  
Private research draft · 14 December 2026

## Abstract

A robot estimates object positions from two images and adapts a stored demonstration to the new layout. If two estimates disagree, should it use the one that brings the intended wrist path closer to the path under perfect localization? We study this question using all combinations of two frozen estimators on six two-placement tasks. We train on 186 clean demonstrations and evaluate 168 motion trials from 42 separate demonstrations.

A continuous predictor reduces squared horizontal location error from 56.56 to 30.66 mm². Its proposed choices between the old estimates reduce planned wrist error, but complete **131 trials against 133** for a fixed estimator. Even choosing the smallest actual geometric error among the available layouts completes only 130. Two different limitations appear. The discrete choices discard much of the localization gain. Within the available choices, small geometric errors can still accompany task failures.

[[PRIMARY]]

## Scope of evidence

The controller follows a reference motion with wrist feedback. These results address this controller in simulation. The validation demonstrations and development conditions have been examined before. No new simulation or held-out test was run. The primary prediction criterion failed. A separate analysis of complete layouts suggests a testable routing hypothesis, with uncertain gains against the stronger fixed baseline.

---

# 1. An intervention on estimated locations

## Task and image interface

Each task from [LIBERO](https://arxiv.org/abs/2306.03310) requires two placements. Training and validation are split by demonstration. The two halves of each task’s training set exchange roles as visual fit and motion library. Each training query is evaluated with the fit that excludes it. Both fits are evaluated on validation. No validation image, pose target or outcome enters training.

| Task | Items and destination | Train | Validation |
|---|---|---:|---:|
| T0 | Two mugs and two plates | 31 | 7 |
| T1 | Mug, pudding and one movable plate | 29 | 7 |
| T4 | Soup and cheese into a basket | 35 | 8 |
| T5 | Soup and sauce into a basket | 27 | 6 |
| T6 | Two moka pots and stove activation | 24 | 5 |
| T7 | Cheese and butter into a basket | 40 | 9 |

The record contains initial external and wrist views. A frozen [DINOv2](https://arxiv.org/abs/2304.07193) grid supplies descriptors at the projected positions of a 9 × 9 lattice with 1 cm spacing. A learned filter and prior give a distribution over positions. **Original** fits discrete targets. **Equal** adds horizontal coordinate and feature sensitivity penalties. Both use the distribution mean. The reference controller transfers a clean training motion by translating its wrist targets using weights determined by its distance to the original landmarks.

## What is held fixed?

On each controlled trial, a bit switches an entire physical site from Equal to Original. Pickups and movable destinations receive separate bits. The two coordinates of the stove share one bit. There are eight assignments per trial, or sixteen for T0. Success requires both placements and, on T6, a powered stove. The motion ends on success, termination, or at most 520 commands. Every eight steps the controller corrects against its observed wrist pose.

Two training motions are reused per query and visual fit. The controlled study used true layout information to choose the motions and held heights at truth. This isolates XY assignment but makes absolute success unsuitable as a deployment estimate. The development panel uses image-selected references and estimated heights. The studies have different inputs.

## Relation to visual imitation

[K-VIL](https://arxiv.org/abs/2209.03277) studies geometric task constraints in visual imitation. Here the motion-transfer rule is fixed. We ask how well a location-derived score predicts a change in the success of a **specific motion**. We do not evaluate a learned end-to-end action head in this experiment.

---

# 2. From a displacement to a value estimate

## Training without a query label at inference

For each localization half we train a third XY estimator, using centered descriptors from both views at all 81 lattice positions. The linear kernel ridge penalty is 0.1 times mean training self-similarity. This gives 40 regressions across tasks, landmarks and folds. At each landmark, a shared seven-coefficient ridge model estimates the residual from the midpoint of Equal and Original. Its vector features are the third estimate, prior and average mode relative to that midpoint, average skew, disagreement, a normalized covariance projection of the prior direction, and disagreement scaled by the log variance ratio.

We clip each component after division by 5 mm to ±4. The penalty is 0.05 under a task, episode and site average of squared two-dimensional errors. We average landmarks within a site. Fixed landmarks stay unchanged. The motion reference always comes from training. The query inputs include no future view, realized trajectory or alternative outcome.

## A geometric prediction with a known target

For site i, let xᵢ be +1 for Original and −1 for Equal. Dᵢ is the change of every scheduled planar wrist target when only i switches. The weights on a demonstrated anchor at horizontal distance d metres are proportional to (0.01² + d²)⁻³ᐟ², normalized jointly with the starting wrist. R is the predicted wrist displacement from the midpoint layout towards the true layout. For K scheduled commands the geometric score is

<div class="eq">G(x) = −‖R − Σᵢ xᵢ Dᵢ / 2‖² / K &nbsp;&nbsp;&nbsp;&nbsp; zᵢ = ⟨Dᵢ, R⟩ / K.</div>

Uniform averaging of G(x) xᵢ removes its constant and pair terms, leaving zᵢ exactly. The desired task coefficient is instead aᵢ = mean of Y(x) xᵢ, half the average paired change in binary completion. Replacing geometry with success is an empirical hypothesis. The path is a sequence of intended positions, independent of early stopping and feedback. It does not measure achieved wrist positions.

## Fixed calibration

On the 372 training trials, we calibrate a nonnegative slope on zᵢ divided by 25 mm² and clipped to ±4. The residual regressor excludes the task being scored for slope fitting, then refits on all training tasks. The predicted coefficient is clipped to ±0.5. Each method maximizes the sum of signed predictions, resolving ties toward fewer switches and then lower integer index. A size-only slope can have either sign. All choices remain fixed on validation.

---

# 3. The primary prediction test fails

We measure the sum over sites of squared errors in the predicted coefficients. This is also the mean squared error between the two additive functions under uniform masks. The zero predictor treats all assignments as equivalent. Main is the earlier 39-coefficient action predictor. Every validation outcome, including constant tables, is retained.

| Predictor | Component loss ↓ | Success / 168 | Gains / losses vs Equal |
|---|---:|---:|---:|
| Zero, ties to Equal | 0.017063 | 133 | 0 / 0 |
| Earlier Main | 0.017330 | 131 | 2 / 4 |
| Disagreement size | 0.017080 | 128 | 4 / 9 |
| XY without wrist propagation | 0.017148 | 132 | 1 / 2 |
| Wrist without third estimate | 0.017063 | 133 | 0 / 0 |
| Third estimate alone through wrist | 0.017190 | 134 | 4 / 3 |
| **Wrist with residual model** | **0.017123** | **131** | **1 / 3** |
| True residual through wrist, diagnostic | 0.017157 | 130 | 1 / 4 |

**Decision rule.** The fixed primary model had to beat Main on point loss and have a strictly negative upper 95% endpoint against zero. A simulation campaign additionally required a positive lower endpoint on success relative to Equal. The loss difference was −0.000208 [−0.000535, +0.000106] against Main and **+0.000060 [−0.000045, +0.000196]** against zero. The success difference was −1.29 [−3.17, 0.00] percentage points against Equal. No campaign was launched.

Only 20 of 168 trials have any nonzero first-order success coefficient. The fitted slope is 0.03118. Removing the third estimate produces a zero slope on training. The primary prediction’s mean inner product with the target on validation is negative. Multiplying this fixed prediction vector by any positive constant cannot improve its measured squared loss over zero on these data. This statement is limited to scalar rescaling of the final predictions.

## Uncertainty

Trials share images and reference libraries. We average within a demonstration and then equally over tasks. Raw counts therefore need not match task-weighted differences. We use 20,000 paired PCG64 bootstrap draws within tasks, resampling all observations of a demonstration together. The intervals condition on these tasks and fitted models. They do not adjust for repeated study of the development data.

---

# 4. Geometry improves before control does

## A restriction imposed by the action interface

For every motion, we enumerated the planned target error under all allowed assignments. The continuous estimate reduces path error from 38.33 to 20.84 mm² against Equal. Even the assignment with the lowest true path error averages 35.79 mm². The continuous estimate beats that minimum in 128/168 trials, a task-weighted 76.5% [67.7, 85.0]. This is a statement about the coordinates the controller could receive. Executions of the continuous estimate are unavailable.

The per-site rule changes 110 assignments. It lowers planned error in 74 and raises it in 36. Mean error falls by 1.42 mm² [0.31, 2.70]. Exactly minimizing the estimated geometric objective changes three further choices relative to the additive approximation, reaching 132/168. Minimizing true geometric error produces 130/168. Knowing which available layout most closely matches the intended path does not guarantee a higher completion rate.

## The same switch under two motions

[[MOTION]]

Moving from 000 to 011 reduces planned error from 56.50 to 32.17 mm² for demo 143, but changes success to failure. For demo 306 it reduces error from 48.40 to 29.44 mm² and rescues the task. The query image, sites, visual fit and initial pose match. This is the sole matched pair with a strict preference reversal among 84 pairs. Terminal labels alone cannot locate the physical cause.

The two motions share a successful assignment, 111. Across all 84 pairs, picking the best common assignment with hindsight sacrifices zero completions relative to allowing separate choices for each motion. This leaves little evidence here that motion-specific switching is necessary. The witness illustrates a possibility and its frequency limits the claim.

---

# 5. Which effects do existing trials identify?

## A separate panel without privileged motion choice

The existing development logs cover 128 simulated starts per task, two complementary visual fits and four initial image conditions. There are 768 physical starts, 6,144 inputs and 18,920 distinct executed assignments. The three visual changes use exposed LIBERO-Plus settings on project-generated starts. These are custom development conditions. The six-task panel cannot represent the full benchmark or an unseen test set.

The geometry comparison carries over to the three edited conditions. Mean squared site error drops from 328.14 to 268.05 mm². The table reports error in planned wrist targets in mm². The best available column ranks the two-source combinations with true coordinates. Continuous and best available are **geometric calculations only**.

| Condition | Equal | Per site | Best available | Continuous |
|---|---:|---:|---:|---:|
| Clean | 174.91 | 171.98 | 169.80 | 152.23 |
| Lighting | 185.66 | 181.93 | 179.47 | 160.79 |
| Texture | 252.97 | 234.50 | 230.94 | 195.85 |
| Sensor | 244.29 | 237.95 | 232.39 | 201.96 |
| All edits | 227.64 | 218.13 | 214.27 | 186.20 |

## Selected single-site contrasts

We enumerated pairs of previously chosen assignments differing at one site before looking up their outcomes. There are 7,228 such edges from 4,791 inputs and 763 starts. Switching toward Original produced 135 gains and 177 losses. On edited views there are 5,310 edges from 3,581 inputs and 762 starts. We first average edges per input, then inputs per represented physical start, then starts per task.

On edited edges the half-effect loss difference versus zero is −0.000015 [−0.000064, +0.000040]. The selected local effect can depend on other choices and differs from the uniform average on page 3. The complete endpoint contrast, switching **all** sites, is available everywhere. Predicting half its change with the sum of the scores improves squared error over zero by 0.000185 [0.000075, 0.000303] from 0.021376. Higher odd-order terms can contribute to this contrast.

The per-site choice is missing on **3,940/6,144** inputs. Its sharp success range given the available binary labels is 27.41% to 91.54%. On edited views alone 3,028/4,608 choices are missing, yielding 25.00% to 90.71%. Neither range can establish a policy gain.

---

# 6. An exploratory whole-layout decision

After inspecting endpoint prediction loss, we asked what happens if we always pick one complete layout. Choose Original if the sum of predicted coefficients is positive, retaining Equal on ties. Both endpoints were executed on every input under the same reference motion. We reuse the matching outcome. No new threshold or parameter was fitted. This question was added after inspection and needs independent evaluation.

| Condition | Equal | Original | Whole rule | Gains / losses |
|---|---:|---:|---:|---:|
| Clean | 1,297 | 1,260 | 1,291 | 13 / 19 |
| Lighting | 1,249 | 1,228 | 1,245 | 18 / 22 |
| Texture | 977 | 1,012 | 1,006 | 54 / 25 |
| Sensor | 1,100 | 1,070 | 1,103 | 41 / 38 |
| All edits | 3,326 | 3,310 | 3,354 | 113 / 85 |

Each condition has 1,536 inputs. The pooled edited difference against Equal is **+0.61 percentage points [−0.02, +1.24]** on 4,608 inputs. Three of six tasks improve. Original alone does better on texture. The clean difference is −0.39 points. The images and both visual fits from each physical start stay together in the bootstrap.

[[ROUTE]]

For the shuffled reference, assign each input a decision from another start of the same task, visual fit and condition. We evaluate the exact mean over all 127 alternatives and recompute the cell proportions in every bootstrap draw. On edits, matched choices gain 0.52 points [0.15, 0.88] over this control. On texture the excess is only 0.28 [−0.37, 0.93]. The comparison with a strong fixed estimator remains uncertain.

---

# 7. What would distinguish the explanations?

## The image may matter more than the wrist weighting

The whole-layout decision can be computed from every frozen score. Under the same decision constraint, simple XY scoring reaches 3,358 edited successes and the third estimate with wrist projection reaches 3,359. These counts slightly exceed the more elaborate residual rule. The data provide no reason to credit its wrist weighting with a control gain.

| Endpoint rule | Clean / 1,536 | Edited / 4,608 | Edited excess over shuffling, pp |
|---|---:|---:|---:|
| Earlier Main | 1,276 | 3,305 | +0.08 |
| XY | 1,293 | 3,358 | +0.55 |
| Third estimate through wrist | 1,285 | 3,359 | +0.61 |
| Wrist with residual model | 1,291 | 3,354 | +0.52 |

The test of choosing each site separately failed. The endpoint analysis probes a different question and cannot rescue the primary hypothesis. The evidence supports improving coordinate estimation and testing whether control uses that information. It does not support a general robustness claim.

## One next experiment, conditional on a new protocol

**Directly compare Equal with continuous coordinates.** Keep the same image-selected motion, initial physical state, height estimates, gripper schedule, feedback law and horizon. Feed only the movable XY estimates to the existing translator. Do not change motion retrieval. Freeze the present predictor before any execution. The only difference between paired executions should be these coordinates. Include every eligible new start. Report success changes paired by start, gains and losses, and the clean trade-off. Treat location and path error as diagnostics.

Use fresh development starts under a separately recorded protocol, leave the reserved evaluation untouched and estimate precision before committing to scale. If implementation requires handling infeasible positions, define that rule in advance and apply it symmetrically. No execution of this proposed test was authorized by the primary gate.

## Limits

All six tasks use a small reference library and share training demonstrations across fits. Previously studied examples support development, with no independent estimate of benchmark generalization. Alternative image heads, reference selection, contact models and end-to-end vision-action policies remain outside the evidence. Neither the motion example nor the observed task differences identify contact mechanics. Signals from the four exploratory endpoint rules are correlated and uncorrected for multiplicity.

---

# Appendix. Estimating a risk difference with sparse trials

For one scene let p and b be the new and baseline coefficient vectors, X the L by m matrix of mask signs, and Y the vector of binary outcomes. The target is a = XᵀY / L. Expanding the two squared errors cancels the unknown squared target.

<div class="eq">Δ = ‖p‖² − ‖b‖² + Σⱼ hⱼ Yⱼ &nbsp;&nbsp;&nbsp; with &nbsp;&nbsp; h = −2 X(p − b) / L.</div>

Keep every known contribution. For each missing mask add min(0, hⱼ) for the lower endpoint or max(0, hⱼ) for the upper. Both are attained by choosing missing binary outcomes independently by sign. This is identification under unrestricted completions. A sampling interval answers a different question. On development the wrist difference from zero lies between −0.003816 and +0.003787. There are 38,424 missing cells.

## An audit with one additional draw per table

Add half of each missing coefficient to the known contribution. Draw a missing mask J with probability qⱼ proportional to |hⱼ|. Add hⱼ(Yⱼ − ½)/qⱼ. The conditional mean is exact. With binary labels, the second moment of this random correction is Σ hⱼ²/(4qⱼ). Cauchy–Schwarz minimizes it at the stated distribution. Ignore zero coefficients and skip sampling if all are zero. This calculation is a specialization of importance sampling. Related work on [active testing](https://proceedings.mlr.press/v139/kossen21a.html) considers selective evaluation and correction of sampling bias.

We concealed all validation assignments outside the five old rules’ union, leaving 1,048 unknown cells. We enumerated every possible one-draw outcome using the complete records and recovered the exact mean on all 168 tables. The table reports standard errors due only to hypothetical independent draws, conditional on the finite data.

| Comparator | Exact difference | Uniform SE | Weighted SE | Variance saved |
|---|---:|---:|---:|---:|
| Zero | +0.000060 | 0.000335 | 0.000330 | 3.1% |
| Earlier Main | −0.000208 | 0.000801 | 0.000690 | 25.8% |

Sampling error exceeds the observed loss differences. This would be a weak way to resolve these small effects. No missing rollout was simulated or imputed. A fresh CPU replay reproduced all 26 numerical outputs byte for byte. The private bundle includes the protocol, per-input comparisons, audit and input hashes.

---

# Appendix. Does a simpler position estimate suffice?

This exploratory check was added after the endpoint analysis. We kept every stored coefficient fixed, predicted horizontal coordinates from the same first-frame features and compared them with true positions only after saving the proposals. Each value below is mean squared planar distance in mm², averaged within sites and then across sites, demonstrations or physical starts, and tasks. Lower is better.

| Data | Training mean | Equal | No kernel | Kernel alone | Continuous |
|---|---:|---:|---:|---:|---:|
| Controlled validation | 330.95 | 56.56 | 50.41 | 43.03 | 30.66 |
| Development clean | 545.04 | 250.76 | 243.39 | 221.08 | 217.80 |
| Lighting | 545.04 | 265.32 | 257.21 | 237.40 | 230.24 |
| Texture | 545.04 | 357.51 | 355.32 | 283.58 | 279.84 |
| Sensor | 545.04 | 361.58 | 384.75 | 299.04 | 294.07 |
| All edits | 545.04 | 328.14 | 332.43 | 273.34 | 268.05 |

## What the controls change

The constant baseline predicts the location of each landmark averaged over the visual training half for that task. The no-kernel residual uses the original two image heads and distribution descriptors. Its position estimates can differ from Equal even though its fitted scalar for predicting task effects is zero. Kernel alone is a direct image regression in physical coordinates. Continuous combines the two old estimates, direct regression and distribution evidence as described on page 3.

On the controlled validation demonstrations, the continuous estimator reduces error relative to Equal by 25.90 mm² [20.10, 31.85] and relative to the kernel alone by 12.37 mm² [8.64, 16.20]. On pooled edits it reduces error relative to Equal by 60.09 mm² [56.78, 63.57]. Relative to the direct kernel estimate the reduction is 5.29 mm² [−8.54, 15.50]. A substantial part of the improvement over Equal is already present in straightforward regression.

## Implication for the next test

The proposed paired experiment asks whether the complete continuous coordinates improve control over Equal. Even a gain in that test would not isolate the contribution of the seven-feature model over direct regression. Both the geometry and control claims should remain specific to their comparators. The coordinate files in the private bundle describe proposed inputs. They contain no new actions or trial outcomes.
