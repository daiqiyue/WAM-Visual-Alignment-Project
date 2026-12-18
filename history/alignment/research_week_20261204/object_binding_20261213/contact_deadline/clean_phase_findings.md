# Original demonstrations separate goal attainment from released placement

CPU job 7734035 verified all 60 original LIBERO-10 training demonstrations from the two cup placement tasks. It read the stored state and command arrays through a range stream and checked all 15,233 observed wrist states against the established clean pose registration. No validation episode, Plus observation or synthetic image was used. The audit contains no policy action. [Frozen procedure](clean_phase_recovery.md) · [Audited rows and actual range bytes](clean_phase_recovered.json)

| Original training role | Official predicate true at recorded end | Terminal detached for at least eight recorded frames | Terminal detached for two to seven frames | Old opening and bilateral label |
| --- | ---: | ---: | ---: | ---: |
| First mug, two-mug task | 31/31 | 31/31 | 0/31 | 23/31 |
| Second mug, two-mug task | 30/31 | 15/31 | 14/31 | 28/31 |
| First mug, pudding task | 29/29 | 28/29 | 1/29 | 20/29 |
| Pudding, pudding task | 29/29 | 0/29 | 2/29 | 2/29 |

The shortage of stable released pudding labels persists without the earlier eligibility requirement for pre-opening bilateral contact. Twenty-seven of the 29 recorded demonstrations end with the pudding touching a finger, including 24 with both fingers touching. The other two give only short detached tails. Thus these recordings contain positive task-attainment labels and no eight-frame detached pudding labels under this definition. This does not show that the remaining demonstrations would fail to release the pudding if observed for longer.

Original data are much stronger for a stage transition after the first mug. The first placement has an observed handoff with the companion predicate still pending in 31/31 two-mug episodes and 27/29 pudding episodes. The two predicates and subject-specific contact state can support separate supervision of the remaining goal and proof of stable release.

## Consequence for visual supervision

Keep the current physical state target and the observed official predicate separate from a future detach-and-persist target. Train the latter only if the original clean episode records the whole requested horizon, or model the recorded prefix as a right-censored observation. Frames after a recorded cutoff are unknown for persistence. A success followed by a short observed record should not become a negative persistence label. A terminal official predicate while the gripper still touches the object should not become a positive detached label.

With one observation-conditioned head per role, predict goal attainment, whether the robot currently holds the task object, and remaining-goal identity. A stage-aware controller can choose a remaining instruction after a calibrated observed transition, while the frozen action expert and geometry pathways stay matched. The proposed contact and persistence outputs get supervision from original training state labels only. The policy will have access to images and proprioception at test time. Before a separate clean-only fit, evaluate the fixed-policy control independently by swapping just the compound instruction for its remaining original clause at the same observed anchor. [Prompt-only control](remaining_goal.md) · [Fixed-policy continuation study](replanning_protocol.md)
