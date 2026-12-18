# Closed-loop three-dimensional tracking around the first grasp

We took all 18 eligible failures from the previous fixed closure-timing comparison and used the selected original clean demonstration for each case. Each control kept that demonstration's gripper schedule. We replayed the original action stream exactly, tracked the translated clean hand path for the first approach and lift, and tracked the path transformed through the full target body frame. The two interventions use the same original pose-controller gains and consume the same post-intervention action tape. The target geometry was read from the simulator once before closing. This is a mechanism test on exposed starts with privileged geometry.

| Measured on 18 matched starts | Original replay | 3D translation | Full object frame |
| --- | ---: | ---: | ---: |
| Stable bilateral contact before planned release | 0/18 | 13/18 | 12/18 |
| Lifted first object at least 2 cm while contacted | 0/18 | 11/18 | 12/18 |
| First object placed at the terminal step | 0/18 | 9/18 | 10/18 |
| Whole task completed | 0/18 | 5/18 | 5/18 |

These comparisons preserve the control state, actions and proprioception before the intervention. The first-object lift differences passed the predefined physical screen. The physical outcomes use fallback commands from the original tape after the intervention. We have not measured policy behavior with a new fallback decision or a vision-only geometry estimate on these starts. The simulator orientation gap was less than 4° in every case. The translation arm is sufficient to justify testing position correction before adding rotation to the deployed arm. [Original protocol](protocol.md) · [Verified per-case physics and actions](physical_CPU_7602358/verified.json) · [Independent action, contact and lift recount](physical_readback.json)

## Clean-only visual readout of the pinch center

The registration stage retained 276 of 308 original training examples and 59 of 71 separate clean validation examples. Both the fingertip-label geometry and the fitted normalization use only original clean demonstrations. Each learned predictor estimates two points before the wrist reaches them. The local frozen DINOv2 model receives the two current RGB images around a fixed training-role stencil. The matched shuffled arm uses the same feature layout with training images permuted within task and movable-object role.

| Validation readout | Pinch center mean error | Endpoint mean error | Directed axis mean error |
| --- | ---: | ---: | ---: |
| Fixed clean role mean | 2.00 cm | 2.18 cm | 32.8° |
| Role and proprioception | 1.88 cm | 2.07 cm | 33.2° |
| Current visual and proprioceptive inputs | 1.45 cm | 1.73 cm | 38.0° |
| Same visual head with shuffled training images | 2.43 cm | 2.66 cm | 39.0° |

The visual pinch center improves 0.43 cm relative to proprioception and 0.98 cm relative to the shuffled control. It passes the separate screen for translation. The full pose screen fails because its orientation is worse than the proprioceptive control. These are clean validation estimates, and their effects on direct policy rollouts remain unmeasured. [Frozen label coverage](pinch_CPU_7602469/verified.json) · [Visual protocol](visual_protocol.md) · [Paired validation predictions](visual_GPU_7602469/verified.json)

## Clean physical compatibility check

The check reproduced all 70 previously verified clean retrieval trajectories exactly in the reference arm. The local position correction activated on 62 starts and completed 55/70 tasks, compared with 53/70 under the original controller. Seven starts changed from failure to success and five changed from success to failure. The two policies were evaluated through the chosen donor's command horizon using simulator ground truth for the corrected location. This paired result passes the aggregate clean criterion. It identifies individual regressions that must be tracked in the direct comparison. [Verified reference action hashes and paired outcomes](clean_CPU_7602583/verified.json)

## Sensed translation in direct development rollouts

We evaluated 20 exposed clean starts and all 18 exposed disturbances from the grounded first-grasp analysis. Both new heads use exactly the same translation rule, hand orientation reference, sequence timing, and native-policy fallback. Only one head adds current visual features. The comparator is the archived frozen router from the same starts. The 76 new scores include two terminal runs recovered from the original output directory after independent seed, reset, and asset checks.

| Start group | Original router | Proprioceptive translation | Visual translation |
| --- | ---: | ---: | ---: |
| Clean development | 20/20 | 19/20 | 19/20 |
| Previously failed Long disturbances | 0/18 | 7/18 | 5/18 |

The candidate controllers share the same clean regression, clean_t09_i21. Among the disturbances the proprioceptive branch won three head-to-head and the visual branch won one. This is an exposed failure-selected development cohort. It does not estimate overall OOD success. The visual branch failed the frozen development promotion comparison. We selected the proprioceptive branch as a separate candidate for new independent evaluation with the original learned DINOv2 scene router intact. [Case pairs and actual rollouts](development_verified.json) · [Development protocol and selection criteria](development_protocol.md) · [New candidate's independent protocol](independent_protocol.md)

For all 18 disturbed cases we audited the realized approach boundary and compared the predicted translation against the archived simulator-body reference. The median 3D error is 2.21 cm for the proprioceptive arm and 2.28 cm for the visual arm. Their median vertical errors are 0.24 and 0.53 cm. The same vision model that lowers center error on clean validation did not lower median translation error on these disturbances. The geometrically computed reference describes an earlier matched intervention. It does not establish how changing only depth would affect policy success. [Paired three-dimensional estimates](translation_readback.json)

Horizontal error medians were similar at 2.10 cm and 2.05 cm. The offline recombination of visual XY and proprioceptive Z had a median three-dimensional error of 2.24 cm, between the two observed predictions. These numbers leave little support for starting another rollout comparison on that axis switch alone. [Per-axis diagnostic](translation_axis_readback.json)

The clean feature fits used 347 allocated H100 seconds. The direct development evaluation used 3,867 allocated H100 seconds including a failed initial GPU transfer, corrected receipt work, and an unscored renderer migration. Two complete control trajectories from the receipt failure were verified and reused under the same experiment identity. [Resource and recovery job records](jobs.tsv)
