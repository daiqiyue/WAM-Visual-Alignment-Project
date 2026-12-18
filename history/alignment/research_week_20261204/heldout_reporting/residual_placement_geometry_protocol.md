# Carry and placement on archived Long rollouts

Replay the original router's actions for all 20 unsuccessful OOD starts from order zero and every available exact clean counterpart. Reuse the existing headless validator and require the recorded start and terminal outcome to match. This measures the archived trajectories. It adds no controller calls or policy scores.

Use the existing placement bank built from the original clean training split. Join the task by the archived original instruction to the clean task index. For each supported placement role, compare three-dimensional object position relative to the receiving geometry against the preexisting episode-median clean reference. Keep the same horizontal and height bounds as the earlier clean placement diagnostic. Unsupported roles remain in the report. No OOD position is used to fit the reference.

Separately count missing conditions that were once achieved, failure to make sustained bilateral contact, failure to reach horizontal or combined height and horizontal bounds while held, and failure around the observed opening command. Compare the same placement goal on the matched clean rollout when it succeeded. The reference region summarizes original demonstrations. Openness, grasp and passage through this region do not define the simulator reward or identify the effect of a policy intervention.
