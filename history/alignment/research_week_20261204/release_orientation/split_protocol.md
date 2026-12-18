# Separate the held-object and destination position errors

Use exactly the four exposed mug starts from `mug_translation_7576160`. Preserve the source demonstration, warm-up, action prefix, scheduled opening, 16-step closed-gripper window, orientation, five-centimeter cap, contact guard, and completion horizon. The position feedback uses the same clean median object-to-receiver displacement. Compare four feedback inputs at the original four-action feedback cadence.

| Arm | Receiver | Held mug |
|---|---|---|
| estimates | Frozen initial scene estimate | Registered donor grasp offset transformed by current wrist pose |
| receiver_truth | Current simulator plate position | Same donor offset |
| subject_truth | Same initial estimate | Current simulator mug position |
| both_truth | Current simulator plate position | Current simulator mug position |

Both truth must reproduce the archived correction action bytes and four outcomes. Count only actual openings and full task completion. Preserve the exact original command prefix in all arms. The original and matched nominal results are already verified and reused. Record position errors before and after, loss of grasp, and both task predicates. No network fitting, new benchmark evaluation, or protected cases enter this experiment.

The receiver path qualifies for an independent clean visual readout test if receiver truth completes at least three of the four cases and gains at least two completions over estimates. Use the symmetric rule for subject truth. If both paths qualify, prioritize the one with more completions, then the receiver path if tied because its correction requires tracking a static object. If neither qualifies, the result supports joint errors or failed control and does not justify commissioning one component from these cases alone. Even estimates uses the original bilateral simulator guard here, so its success is a physical diagnostic. Direct policy tests require an observation-only guard, the original observation cadence, and validation on independent clean episodes first.
