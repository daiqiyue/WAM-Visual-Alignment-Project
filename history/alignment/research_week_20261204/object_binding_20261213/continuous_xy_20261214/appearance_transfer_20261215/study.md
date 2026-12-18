# Does better localization improve control under visual changes?

**A paired study of object position supervision in demonstration transfer**  
Research manuscript · 15 December 2026 · Simulation

## Abstract

We ask whether improving a robot’s position estimates helps it complete a task specifically under visual change. We freeze a two-camera location estimator and its reference controller, then compare a supervised continuous correction with direct kernel regression. Our primary test subtracts the clean control advantage from the advantage under edits. A second intervention exchanges correction vectors across starts to test whether their association with a particular scene matters.

We evaluate 32 new appearance configurations on 768 new physical starts across six two-placement tasks. In 12,288 paired simulations the correction changes success by **+2.52 [+1.52, +3.47] percentage points** under edits and by +2.86 [+1.04, +4.69] on clean images. The edited gap minus the clean gap is **-0.35 [-2.28, +1.61] points**. The test leaves an additional robustness gain unresolved. A further 6,144 simulations exchange corrections. Matching them to their own scenes changes edited success by +5.60 [+4.64, +6.53] points relative to exchange. On edits, matching gains 116 completions over direct regression while exchange costs 142. The exchange gap combines both effects.

[[EFFECT]]

The intervals condition on six tasks, two related training partitions and a custom appearance generator. The simulator is LIBERO. This is a test of a fixed trajectory-transfer controller. We do not evaluate a learned Cosmos action head, real-world manipulation or a complete external robustness benchmark.

---

# 1. A separate test of visual generalization

## The motivating result

On an earlier development panel, the continuous correction improved edited completion by 8.90 percentage points relative to a regularized grid head. A direct coordinate regressor recovered much of that gap. Compared with that stronger baseline, the correction gained 3.30 points on edits and 3.65 on clean inputs. The interaction was −0.35 [−2.13, +1.43]. A high success rate under appearance changes can accompany equally strong clean gains.

We fixed both estimators, the motion selector, and a new test before rendering. Each block contains a pair of colored lights, a procedural tabletop texture and a camera noise law. Each edit is applied separately. We use six fixed tasks and four new starts per task per block. Every method sees exactly the same image pair at a given input.

[[NEW]]

| Edit | External mean | External max | Wrist mean | Wrist max |
|---|---:|---:|---:|---:|
| Lighting | 14.95 | 29.27 | 14.79 | 34.93 |
| Tabletop | 28.02 | 42.52 | 37.88 | 65.53 |
| Sensor | 13.57 | 24.74 | 0.00 | 0.00 |

Entries are the mean and maximum across starts of each image’s mean absolute channel change on an 8-bit scale. Both rendered edits preserve camera poses, physical states and task geometry. Only the external image receives synthetic camera noise. An exact replay of the noise operator and independent image checks covered all 768 starts.

---

# 2. Where the location signal enters the controller

## The two estimators

The supervision comes from 186 clean [LIBERO](https://arxiv.org/abs/2306.03310) demonstrations. Within each task, two complementary partitions exchange the localization data and the motion bank. They share demonstrations and are correlated. A separate 42-demonstration validation set used in prior work remains excluded. We make no changes to fitted parameters in this study.

An external camera and a wrist camera provide 128 × 128 images. Frozen [DINOv2](https://arxiv.org/abs/2304.07193) descriptors are projected into a 14 × 14 grid of 32 channels per view. A calibrated camera projects an 81-point, one-centimetre-spaced lattice for each movable landmark. Both estimators use the same bilinearly sampled features.

**Kernel (K)** directly regresses planar positions from the concatenated two-camera descriptors with a centered linear kernel. The ridge penalty is 0.1 times mean centered training self-similarity.

**Continuous (C)** starts at the midpoint of two frozen estimates, one learned from discrete location targets and one with coordinate error and feature stability supervision. A shared ridge fit predicts the displacement from that midpoint using seven vector features. These encode direct regression, a prior, the average mode, skew, disagreement between heads, a covariance-weighted prior and variance-weighted disagreement. Training uses clean out-of-fold predictions, a penalty of 0.05 and squared position error averaged hierarchically over landmarks, sites, demonstrations and tasks. Thus C incorporates K. This is a comparison between complete readouts, and cannot isolate the causal effect of one loss.

## From predicted points to commands

A frozen selector uses the original head to retrieve six motions by wrist-relative geometry. The best smoothed historical training success among the six selects a single motion. For every method we preserve the selected demonstration, height predictions, fixed landmarks and gripper schedule. The selected motion can differ between clean and edited inputs. We compare methods within each appearance.

For a demonstrated wrist target, let d be its horizontal distance in metres from each demonstration anchor. The shift is an average of the changes in anchor locations, with weights proportional to (0.01² + d²)⁻³ᐟ². The starting wrist is also an anchor. A measured pose supplies feedback every eight commands. Closed-loop states can diverge after the first action. A trial stops on success, environment termination or the end of the reference, capped at 520 commands. Every valid failure is retained.

## Prior work and scope

[DINOBot](https://arxiv.org/abs/2402.13181) combines retrieval and alignment using DINO features. [K-VIL](https://arxiv.org/abs/2209.03277) uses geometric keypoint constraints to represent manipulation skills. [Franzese et al.](https://arxiv.org/abs/2404.13458) transport motion policies from keypoints. [Vitiello et al.](https://proceedings.mlr.press/v229/vitiello23a.html) analyze pose estimation in trajectory transfer. Our question concerns the incremental value of a scene-specific location correction for completion under controlled appearance changes.

---

# 3. Paired success and the clean advantage

## Raw outcomes

| Appearance | Pairs | Continuous | Kernel | C wins / losses |
|---|---:|---:|---:|---:|
| Clean | 1,536 | 1,381 (89.91%) | 1,337 (87.04%) | 94 / 50 |
| Lighting | 1,536 | 1,403 (91.34%) | 1,363 (88.74%) | 78 / 38 |
| Tabletop | 1,536 | 1,229 (80.01%) | 1,199 (78.06%) | 130 / 100 |
| Sensor | 1,536 | 1,316 (85.68%) | 1,270 (82.68%) | 108 / 62 |
| All edits | 4,608 | 3,948 (85.68%) | 3,832 (83.16%) | 316 / 200 |

A win means only C succeeded. A loss means only K succeeded. Fits and appearances share 768 starts. 

## Primary estimand

Within each block, average the paired success difference g = C − K across starts and fits for each condition. Then average D over the 32 blocks.

<div class="eq">D = (g<sub>light</sub> + g<sub>tabletop</sub> + g<sub>sensor</sub>) / 3 − g<sub>clean</sub></div>

This contrast asks whether visual change increases the advantage of C relative to K. Success rates are bounded, so different clean ceilings can affect D. It does not identify a model-independent property of invariance.

| Endpoint | Difference [95% interval], pp | Fit 0 | Fit 1 |
|---|---:|---:|---:|
| Clean | +2.86 [+1.04, +4.69] | +3.12 | +2.60 |
| Lighting | +2.60 [+1.24, +4.04] | +3.39 | +1.82 |
| Tabletop | +1.95 [-0.33, +4.30] | +0.91 | +2.99 |
| Sensor | +2.99 [+1.17, +4.82] | +3.26 | +2.73 |
| All edits | +2.52 [+1.52, +3.47] | +2.52 | +2.52 |
| Edits minus clean | -0.35 [-2.28, +1.61] | -0.61 | -0.09 |

Each of 20,000 replicas resamples 32 whole blocks with replacement, retaining all tasks, starts, conditions and fits. The primary interval is a percentile interval. A secondary t interval over the block contrasts is [-2.40, +1.71] points. The two fits share data.

## Prespecified decision

Before generating the new images we required positive lower endpoints for both the edited gap and the edited-minus-clean contrast. The prespecified criterion for extra robustness is unmet. The data leave open whether the estimator has a larger advantage under the new edits than under clean views. Only this first comparison is primary. The additional exchange analysis was fixed after rendering and before observing any new control outcomes.

---

# 4. Variation across appearances and tasks

[[BLOCK]]

| ID | Objects | Clean, pp | Edited, pp | Wins / losses | D, pp |
|---|---|---:|---:|---:|---:|
| 0 | Two mugs | +2.73 | -2.34 | 49 / 67 | -5.08 |
| 1 | Mug and pudding | +7.81 | +6.51 | 78 / 28 | -1.30 |
| 4 | Soup and cheese | -1.95 | +0.91 | 16 / 9 | +2.86 |
| 5 | Soup and sauce | +8.98 | +10.55 | 123 / 42 | +1.56 |
| 6 | Two moka pots | 0.00 | -0.65 | 22 / 27 | -0.65 |
| 7 | Cheese and butter | -0.39 | +0.13 | 28 / 27 | +0.52 |

Each task has 256 clean pairs and 768 edited pairs. Wins and losses refer to edits. T6 also requires stove activation. The edited-minus-clean contrast was positive on 16 blocks and negative on 15 blocks. Both starts and visual settings vary across blocks.

Removing one block at a time gives a primary contrast from -0.81 to 0.00 points. Removing one task at a time gives -0.99 to +0.60. The trained estimators remain fixed.

A post hoc comparison shows matching signs on all six tasks. Net edited wins went from (−45, 47, 57, 88, −11, 16) to (−18, 50, 7, 81, −5, 1) in table order. On the new panel, tasks 1 and 5 contribute 131 of the net 116 successes. The remaining four tasks contribute −15 in total. The two edited-minus-clean estimates agree to two decimals because 152 − 3 × 56 and 116 − 3 × 44 both equal −16. The intervals differ.



---

# 5. Exchange the correction, keep its distribution

## What if the change is a constant offset?

For start i write rᵢ = Cᵢ − Kᵢ for the entire planar difference. This quantity includes all changes between the two estimators. Define the alternative layout Xᵢ = Kᵢ + rⱼ using a different start j. We swap complete vectors between slots 0 and 1 and between slots 2 and 3 of every task and block. Partners stay fixed across fits and appearances. The operation retains the multiset of corrections and their correlations across objects within each cell. It breaks which scene gets which correction.

The alternative uses another evaluation image and is a controlled intervention. No evaluation image fits a parameter. X uses the recipient’s heights, retrieval and feedback. We performed one new run per input, retaining the main execution results. Prediction came before scoring. No true location or success flag enters the exchange.

| Appearance | C | X | K | C vs X wins / losses | X vs K wins / losses |
|---|---:|---:|---:|---:|---:|
| Clean | 1381 | 1302 | 1337 | 123 / 44 | 54 / 89 |
| Lighting | 1403 | 1321 | 1363 | 122 / 40 | 49 / 91 |
| Tabletop | 1229 | 1150 | 1199 | 149 / 70 | 81 / 130 |
| Sensor | 1316 | 1219 | 1270 | 149 / 52 | 56 / 107 |
| All edits | 3948 | 3690 | 3832 | 420 / 162 | 186 / 328 |

[[MATCH]]

On edited images C minus X is +5.60 [+4.64, +6.53] points, and X minus K is -3.08 [-4.04, -2.11]. Matching corrections to scenes improved completion over reassignment. A mismatched residual may create an implausible layout. The contrast C minus X cannot be interpreted as the benefit over the unmodified estimator. That benefit is measured directly by C minus K. The gaps add exactly, while the individual confidence limits generally do not.

---

# 6. Why scene matching can matter

## An identity for object error

Use millimetres, with the inner product averaging equally over physical sites and over their landmarks within sites. Let Y be the known positions for evaluation. Write eᵢ = Yᵢ − Kᵢ. For two starts i and j the increase in squared position error under exchange is

<div class="eq">[ ‖eᵢ − rⱼ‖² + ‖eⱼ − rᵢ‖² − ‖eᵢ − rᵢ‖² − ‖eⱼ − rⱼ‖² ] / 2<br>= ⟨ eᵢ − eⱼ , rᵢ − rⱼ ⟩.</div>

Expand the four squares. The baseline errors and correction norms each appear once with each sign and cancel. Only a within-pair cross term survives. A constant offset can improve C over K while contributing exactly zero here. Averaging over all three disjoint pairings of four starts gives 8/3 times the within-four empirical covariance inner product with divisor four. This second calculation is geometric. We did not assign success to unexecuted pairings.

## Different demonstrations induce different metrics

Let Wᵢ map a position residual to scheduled planar wrist displacements at the common eight-command feedback times of the selected demonstration. Scale its rows by the inverse square root of the number of targets, so squared length is mean squared path error. Define Gᵢ = Wᵢᵀ Wᵢ and use the ordinary matrix inner product. Expanding the same four terms with Gᵢ and Gⱼ now yields a shared and a varying part.

<div class="eq">Shared = ⟨ (Gᵢ + Gⱼ)(eᵢ − eⱼ) / 2 , rᵢ − rⱼ ⟩<br>Varying = ⟨ (Gᵢ − Gⱼ)(eᵢ + eⱼ − rᵢ − rⱼ) / 2 , rᵢ − rⱼ ⟩</div>

The second term vanishes for identical registration weights. We verified that the sum equals the directly measured path error gap on all 3,072 pairs, with maximum discrepancy 9.38e-13 mm². This decomposition holds for scheduled targets. Feedback, clipping and contact are outside its scope.

| Appearance | XY | XY all pairings | Wrist | Shared | Varying |
|---|---:|---:|---:|---:|---:|
| Clean | 22.18 | 22.30 | 15.41 | 15.42 | 0.00 |
| Lighting | 23.81 | 24.10 | 16.22 | 16.32 | -0.09 |
| Tabletop | 32.05 | 32.45 | 21.50 | 21.44 | 0.06 |
| Sensor | 27.98 | 27.04 | 18.49 | 18.90 | -0.41 |
| All edits | 27.95 | 27.86 | 18.74 | 18.89 | -0.15 |

Entries are exchanged minus matched mean squared errors in mm². Positive values favor matching. XY uses the site metric. Wrist uses the actual reference’s scheduled metric. These elementary identities quantify dependence on assignment without requiring a prediction of success from geometry.

---

# 7. Does better geometry guarantee completion?

| Appearance | K location | C location | K wrist | C wrist |
|---|---:|---:|---:|---:|
| Clean | 51.14 | 39.30 | 35.74 | 27.03 |
| Lighting | 61.05 | 47.23 | 42.12 | 32.39 |
| Tabletop | 103.85 | 88.78 | 72.54 | 61.05 |
| Sensor | 100.57 | 88.58 | 75.47 | 67.95 |
| All edits | 88.49 | 74.86 | 63.38 | 53.80 |

Values are squared distances in mm² averaged over the fixed starts and fits. The reference for wrist error uses the same demonstration with true planar coordinates. It covers the entire scheduled horizon, so success or early stopping cannot shorten the evaluation. On edited inputs the C minus K location difference is -13.62 [-16.42, -10.92] mm². The wrist difference is -9.58 [-11.48, -7.78] mm².

## The point at which geometry stops predicting the outcome

On 1,098 of 4,608 edited comparisons, measured wrist positions diverged by at least 1 cm at a shared feedback time. We only compare recorded feedback times before either run ends. Of the 516 edited pairs with differing success, **133 favored the estimator with larger scheduled wrist error**. This is a descriptive comparison conditional on disagreement. Terminal predicates cannot identify missed grasps, release failures or collisions.

## What carries over from the earlier study?

The earlier study used 768 other physical starts with previously seen [LIBERO-Plus](https://arxiv.org/abs/2510.13626) settings. It gave 3,791 edited completions for C and 3,639 for K out of 4,608. That study also projected C onto mixtures of three location estimates, obtaining 3,707 successes, and excluded the target task from the shared calibration fit, obtaining 3,817. We retained the original C and K selection. A different population of visual parameters and starts prevents attributing a change across studies to either factor alone.

Here we observe 3,948 vs 3,832 edited completions. Our study separates the decision to replace the estimator, the effect of assigning the resulting correction to another scene and the extra change in the clean-to-edited gap. A positive finding on one of those questions cannot settle the others.

## Limitations

A small number of repeated tasks, access to simulator positions during clean training, known camera calibration and a fixed scripted transfer rule all limit external validity. The two estimators do not receive task instructions in free-form language. Our experiment does not address open-world task selection or the relative benefit of having any object labels compared with none. As emphasized by [Jiang et al.](https://arxiv.org/abs/2606.04233), performance on a fixed manipulation setup can be sensitive to data and protocol choices.

---

# Appendix. Reproduction and evidence

## Frozen data and order of operations

The physical seed for block b, task t and slot j is 1215040000 + 1000 t + 4 b + j. Each block has four slots per task. Python’s seeded generator uses 1215263600 + b for the visual parameters. Each material is a mixture of six periodic waves with spatial frequencies spanning one to sixty horizontal cycles per tile. The external sensor operator uses intensity-dependent Poisson samples plus independent Gaussian read and row noise. No robot dynamics change. The camera replicas must match the original simulation’s poses, geometries and physical state. We preserve input hashes in the local release.

The two visual readouts, clean training partition and controller came from the preceding study. Before running controls we checked the old predictions, verified every new motion choice using a second implementation and recovered the position estimates to a maximum absolute discrepancy of 7.77e-16 metres. There are 18,432 calculated layouts for three readouts in that verification, including the auxiliary grid estimate. Only C and K enter the primary simulation. X is a separately constructed intervention.

## Independent command and success checks

From recorded wrist states we reconstructed 3,323,498 main commands and 1,664,986 supplemental commands. The largest absolute error was 0.00e+00. Twelve reverse-order checks and six additional duplicates matched exactly. All 18 are excluded. The audit re-counted outcomes from terminal predicate strings and used integer block totals to compute intervals, agreeing within 1.78e-15 points.

The first image checker read the configuration one level too high. It was corrected without rerendering. The first exchange writer could not serialize an array. Converting it to a list allowed saving. We required exact agreement after reloading all 6,144 positions. Both failures occurred before corresponding results were scored. No genuine control failure was reclassified.

## Scope of replication

A clean temporary directory recreated 24 numerical outputs byte for byte from the frozen feature grids, controls and metadata. This verification does not render images again or repeat all physics. No reserved cases entered the study. No model was fitted on these test appearances. All success intervals refer to the specified block generator and fixed methods. Secondary comparisons have no multiplicity adjustment.

## Conclusion

The prespecified criterion for extra robustness is unmet. The data leave open whether the estimator has a larger advantage under the new edits than under clean views. Matching corrections to scenes improved completion over reassignment. The success contrast and the geometry identities answer different questions. Only a separate frozen test can support transfer to new tasks or another policy architecture.
