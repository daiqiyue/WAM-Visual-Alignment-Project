# Robustness from identical physical starts

Each of 30 clean starts has six corresponding perturbation starts. The readback verified the same raw simulator state, post-warmup physics, proprioception and instruction for all 180 clean–OOD pairs. These are new initialization rows in previously used appearance variants. We read the existing 630 completed trajectories and kept the frozen policies and checkpoints. [Verified pair data and initial actions](independent_210_same_physics_readback.json) · [Original comparison](fresh_panel_results/findings.md)

| Policy | Clean success | Keeps success under all six shifts among clean successes | OOD successes from its clean-success starts |
|---|---:|---:|---:|
| Native v184 | 27/30 | 0/27 | 89/162 |
| Fixed DINOv2 retrieval | 22/30 | 14/22 | 118/132 |
| Appearance router | 27/30 | 16/27 | 140/162 |

The router and native policy jointly succeeded on 25 clean starts. Within these same starts the router solved 130/150 perturbed episodes and native solved 84/150. The paired change was 55 gains and nine losses. Restricting instead to the 22 starts that the router and fixed retrieval both solved on clean gives 121/132 and 118/132, with three gains and zero losses. These restrictions describe transfer from demonstrated clean competence on this panel. The original unconditional counts include every start.

Under background texture shifts, the median RMS change in the first eight translation commands was 0.091384 for native v184 and 0.00000534 for fixed retrieval, in executed controller units. Under sensor noise the medians were 0.043521 and 0.00001244. Comparisons use the first planned chunk at the matched reset. Fixed retrieval also reused the clean donor in 137/180 perturbation runs, while donor-changing runs contributed 35 successes. Stability can therefore reflect both retargeting and reuse of demonstration actions.

The router switched actors relative to its clean decision on 108/180 perturbation starts. Its median initial translation change was 0.110397 when it switched and 0.00000215 when it kept the same actor. The router's stronger task retention can coexist with larger initial command changes on the cases where it switches policy. Later rollout states depend on the executed actions and can diverge. The observations concern complete policy behavior and first-command sensitivity. [Per-case receipts](independent_210_same_physics_readback.json) · [Matched-reset figure](independent_210_physical_pairs.pdf)
