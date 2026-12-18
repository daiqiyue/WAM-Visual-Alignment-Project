# Independent confirmation of the frozen first-grasp return

The panel contains 159 starts and 39 distinct raw initial states, including 20 clean starts and 19 layout starts. Case IDs, raw states and warmed physics states have zero overlap with the four previously verified fixed-checkpoint panels. One training order was scored. Gains and losses compare the guarded router against the original router.

| Condition | Native v184 | DINOv2 route | Route + first-grasp return | Gains / losses |
| --- | ---: | ---: | ---: | ---: |
| Clean | 19/20 | 19/20 | 19/20 | 0 / 0 |
| Background | 7/20 | 17/20 | 17/20 | 0 / 0 |
| Viewpoint | 8/20 | 15/20 | 15/20 | 0 / 0 |
| Language | 19/20 | 19/20 | 19/20 | 0 / 0 |
| Lighting | 13/20 | 18/20 | 18/20 | 0 / 0 |
| Object layout | 17/19 | 17/19 | 17/19 | 0 / 0 |
| Robot initial state | 11/20 | 12/20 | 14/20 | 2 / 0 |
| Sensor noise | 12/20 | 13/20 | 13/20 | 0 / 0 |
| Visual / physical OOD | 68/119 | 92/119 | 94/119 | 2 / 0 |
| All OOD | 87/139 | 111/139 | 113/139 | 2 / 0 |

The incremental seven-category effect was +1.44 percentage points (descriptive 95% task interval +0.00 to +3.62). The whole guarded policy was +18.71 points above native (interval +11.43 to +27.74). The clean–OOD gap was 13.71 points. The predeclared ten-point gap check failed.

11 starts required a new guarded trajectory. 148 reused verified unchanged actions. Task intervals resample ten tasks with paired trials kept together. Category estimates use the available case counts.

[Paired records](paired.csv) · [Verification](verified.json) · [Overlap and transition audit](independent_readback.json) · [Figure](independent_effects.pdf)

### Residual failures and physical recovery

The guarded policy left 26 OOD failures. Native alone succeeded on six of them, giving an outcome-informed upper bound of 119/139 over the observed alternatives. That upper bound is within ten points of the measured clean score and requires retaining every guarded success while finding all six complementary native successes. Across the 20 starts where all three policies failed, 15 left at least one goal object without sustained bilateral contact. Four moved a goal object at least 2 cm after contact without ever making its goal predicate true. One episode can contribute multiple stages.

The archived-action replay covered every residual failure and every actual switch. In both independent rescues, the original scene router had failed to establish sustained contact with one task object. The guarded run established contact with the white-and-yellow mug at step 220 and with the alphabet-soup can at step 128 on their respective starts. These trajectories also ultimately met the associated goal criteria. [Verified 40-tape physical replay](residual_physics_verified.json)
