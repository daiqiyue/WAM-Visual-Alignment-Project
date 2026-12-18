# Where original clean demonstrations stop observing placement stability

The all-task audit completed on the original LIBERO-10 training split. It verified 82,549 recorded states across 308 demonstrations and 16 named movable placement roles. Every recorded wrist pose passed the frozen registration check. The earlier two-task run is reused for 60 demonstrations. CPU job 7734165 re-read the remaining 248 episodes. The combined bounded range reads used 400,068,518 bytes of original state and command assets, including scene configuration. No strategy rollout, validation episode, visual training run or LIBERO-Plus input contributed. [Full clean audit](clean_phase_panel_verified.json) · [Frozen selection and labels](clean_phase_panel.md)

| Terminal-positive placement events in the original training demonstrations | Count |
| --- | ---: |
| Official predicate satisfied at the final recorded state | 493 |
| Continued detached predicate for at least eight verified states ending at the record boundary | 361 |
| Detached for two to seven states at the tail | 55 |
| Detached for one state at the tail | 6 |
| Still touching a finger at the final recorded state | 71 |

The last four rows partition the 493 official terminal positives. In total, **132/493 (26.8%)** do not have an observed eight-state detached tail. These events still meet the official recorded terminal predicate. The eight-state criterion measures an additional notion of persistence. A shorter demonstration can end before persistence is observed. In the book-and-caddy role all 33 predicate-positive trajectories end with some fingertip contact. In the pudding role, 27 of 29 do. For the first mug of the two-mug task, all 31 predicate-positive trajectories have at least eight observed detached states. Pooling roles conceals this difference.

## Censor-aware object supervision

Define separate per-role labels for current official goal attainment and current finger contact. A persistence target is relevant only when the current object is already placed and detached. At horizon 2, 8 or 24, a recorded loss of that condition establishes a negative label. A full, uninterrupted observed window establishes a positive label. If observations end before the horizon and no loss has been recorded, mark the target unknown and omit its persistence term. An episode that satisfies the task while still holding the object can contribute to the attainment and contact targets. It supplies no evidence of post-detachment persistence. Train and evaluate each time-dependent target with explicit observation masks and equal episode contribution.

A possible learned controller uses the same frozen 784-token interface and an observation-conditioned goal-state readout to decide whether another object remains and whether it is safe to leave a just-placed object. The learned state could condition a new native action chunk or a minimal instruction for the remaining role. Match the readout size, position supervision, and action expert against a version that lacks the persistence loss. Test the output's effect on actions and on completion at a fixed time budget. The current audit proves availability and censoring of clean labels. The persistence head and deployable stage controller have not been trained or scored. [Two-role clean audit](clean_phase_findings.md) · [Matched continuation setup](replanning_protocol.md)
