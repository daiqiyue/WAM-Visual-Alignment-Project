# What changed in the original six-category OOD comparison

All 100 archived action streams at the 50 native-versus-router disagreements reproduced the starting physical state and terminal success in a renderer-free simulator. The comparison includes every OOD disagreement in the completed Long subset. It measures progress along the recorded trajectories using their existing commands. Pixel corruption is unnecessary for this replay because the commands are already fixed. The first replay attempt stopped when the image-noise wrapper requested an RGB observation. The verified replay bypassed that image-only step and checked that the recorded states and outcomes still matched. [Paired replay evidence](official_failure_replay_analysis.json) · [Original rollout results](expanded_results/paired_cases.csv)

| Progress marker in the failed trajectory | Native failed, router succeeded | Router failed, native succeeded |
|---|---:|---:|
| All discordant cases | 36 | 14 |
| Reached none of the initially unmet goal predicates | 22/36 | 2/14 |
| Moved at least one goal-linked movable body by more than 2 cm | 26/36 | 13/14 |
| At least three consecutive closed-command samples with bilateral contact on a goal-linked movable body | 23/36 | 14/14 |
| Reached an initially unmet goal predicate and had lost it by the end | 3/36 | 1/14 |

Background accounted for 14 of the gains. Thirteen of those 14 native failures reached none of the initially unmet predicates, and six reached the bilateral-contact marker. All six camera-viewpoint trajectories lost by the router reached the bilateral-contact marker, and five moved at least one goal object by more than 2 cm. The measurements distinguish reach and early task progress from later incomplete execution. Contact and movement can refer to one object in a multi-object task, so they provide evidence of progress without establishing a stable grasp on every required object. [Perturbation breakdown](official_failure_replay_analysis.json)

The later camera-only panel used separately reserved initializations. Its four-policy results address transfer to new camera variants and remain separate from these 50 replays. [Camera-only comparison](../camera_geometry_gate/camera_closedloop_results/findings.md)
