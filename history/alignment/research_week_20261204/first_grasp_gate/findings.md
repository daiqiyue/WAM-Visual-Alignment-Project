# First-grasp return on the exposed 320-case Long panel

All 23 changed-control trajectories passed paired initial-state and action-prefix checks. The other 297 cases reused the exact unchanged action paths. The gate watches the first sustained closure during the retrieved demonstration. A low aperture and a negative acquisition detector trigger a return to the existing native policy. Eligibility was determined before reading Plus intervention scores with 308 original clean training and 70 independent clean validation demonstrations. The policy has no access to simulator object state or official perturbation labels. [Protocol](protocol.md) · [Complete case receipts](direct_verified.json)

| Condition | Original scene router | Router with first-grasp return | Gains / losses |
| --- | ---: | ---: | ---: |
| Clean | 38/40 | 38/40 | 0 / 0 |
| Background texture | 28/40 | 28/40 | 0 / 0 |
| Camera viewpoint | 20/40 | 21/40 | 1 / 0 |
| Language instructions | 39/40 | 39/40 | 0 / 0 |
| Lighting | 33/40 | 34/40 | 1 / 0 |
| Object layout | 31/40 | 35/40 | 4 / 0 |
| Robot initial state | 27/40 | 29/40 | 2 / 0 |
| Sensor noise | 31/40 | 33/40 | 2 / 0 |
| OOD across all seven categories | 209/280 (74.6%) | 219/280 (78.2%) | 10 / 0 |
| Six visual and physical categories | 170/240 (70.8%) | 180/240 (75.0%) | 10 / 0 |

The gain across seven categories was 3.57 percentage points. The descriptive 95% interval was +1.43 to +6.07 points over 20,000 resamples of ten tasks, keeping each task's cases paired. Clean success was 95.0%, leaving a 16.8-point gap. Four gains were cases on which both existing actors had failed when started at step zero. The four layout gains were originally completed by the native actor from step zero and were recovered by switching at steps 80, 96, 96 and 136. The previous layout deficit was six successes relative to native and fell to two on these cases. Thirteen other switches retained their original outcomes, including the sole previously successful switch. [Original fixed-policy comparison](../paper_evidence/broad_panel_evidence/findings.md) · [Matched branches and switch times](opportunity_bounds.json)

This single-order comparison uses development cases for which the original actor outcomes were already known. A fresh official confirmation is needed, particularly to tell whether the four layout recoveries repeat under new object placements. The observed gains did not erase the clean–OOD gap.

## Physical replay and remaining coverage

All 23 changed action pairs reproduced their scored outcomes. The replay reused 15 previously verified original action tapes. In seven of the ten rescued tasks, at least one originally missed movable target formed its first stable bilateral contact after the return. That accounts for eight rescued target goals. Several other recovered goals improved after an existing grasp or involved a fixture. Across all changed trajectories, 14 individual task predicates became satisfied and eight were lost. The lost predicates occurred in episodes whose original whole-task scores had already failed. [Verified contact and task-predicate traces](physical_CPU_7609209/verified.json)

Across the 280 OOD cases the guarded router leaves 61 failures. Of those, 16 were solved by the native actor alone and 45 were unsolved by all three measured policies. Selecting each observed success with hindsight would yield 235/280, three short of the 238/280 required to come within ten percentage points of clean on this panel. Viewpoint, background texture and robot initial state account for 36 of the 45 common failures. The remaining gap therefore includes states that require new execution behavior. [Paired coverage audit](residual_coverage.json)
