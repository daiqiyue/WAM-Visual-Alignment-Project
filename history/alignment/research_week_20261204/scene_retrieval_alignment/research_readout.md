# Clean-only geometric demonstration retrieval under visual shifts in LIBERO

## Result at a glance

A frozen dual-camera DINOv2 readout estimates object and fixture positions from the initial observation. Matching and retargeting a clean demonstration around these positions improves closed-loop performance on an exposed visual development panel. The resulting policy solves 98 of 120 perturbed cases compared with 72 for native v184. A paired control that substitutes the mean training layout solves 77 cases. The main limitation is clean task completion, which drops from 20 of 20 for v184 to 16 of 20 for visual retrieval.

## Policy and data

The policy uses a frozen DINOv2 encoder with a supervised geometric readout fitted on 308 original clean LIBERO-10 training demonstrations. The readout estimates scene landmarks from external and wrist images once at the start. Given a task, the controller selects a clean demonstration using wrist-relative landmarks and initial wrist orientation. It warps the demonstration path from its original landmark positions to the estimated scene and corrects the wrist trajectory every eight actions. If this demonstration ends before success, the unchanged native v184 policy continues the task with its original 784-token interface and action DiT.

The task-mean control substitutes clean training mean positions for the image-conditioned positions in both selection and retargeting. It uses the same bank, execution code, replanning interval and native continuation. Native v184 provides a separate policy comparison. All approaches inherit the original Cosmos/DiT4DiT pretraining history, including exposure to `libero_all` in the released checkpoint. The geometric fitting and bank construction in this project use only the original clean training split.

## Paired direct evaluation

The development panel includes ten LIBERO-10/Long tasks and two initial states per task. The corresponding LIBERO-Plus subset has two variants each for lighting, background texture and sensor noise. All 120 visual cases have an exact initial physical state match to their associated clean cases. The panel was already exposed. The 90 additional perturbation rollouts with visual retrieval complete the broader panel beyond the first 30 used to motivate the check.

| Condition | Native v184 | Mean layout | DINOv2 layout |
|---|---:|---:|---:|
| Clean | 20/20 | 13/20 | 16/20 |
| Lighting | 36/40 | 26/40 | 34/40 |
| Background texture | 13/40 | 25/40 | 33/40 |
| Sensor noise | 23/40 | 26/40 | 31/40 |
| All visual perturbations | 72/120 | 77/120 | 98/120 |

Visual retrieval is 21.7 percentage points better than v184 on this OOD panel, with 34 paired gains and eight losses. Against the same-controller mean layout arm, the net difference is 17.5 points, with 30 gains and nine losses. Descriptive 95% task-cluster bootstrap intervals are [4.2, 37.5] and [0.0, 36.7] points, respectively. On the additional 90 perturbation cases alone, the native and visual retrieval counts are 54 and 75. Seven direct GPU allocations for the expansion use 3,302 H100 seconds. The mean control uses 3,667 H100 seconds.

## Mechanism and remaining failure modes

The mean control recovers 12 more background cases than native v184 in net count. Current-image geometry adds another eight cases on the same background panel. This supports contributions from both structured demonstration execution and current-image scene conditioning. Since the layout simultaneously changes donor selection and path warping, the mean ablation measures their combined dependence on current-image inputs.

At the restored physical starts, the donor selected from image-derived landmarks has a smaller initial landmark mismatch in 79 of 120 perturbation cases. The mean-layout donor is closer in nine cases, and both methods choose the same donor in 32. The visual donor is geometrically closer in seven of the nine cases where visual retrieval loses to the mean control. Initial matching accuracy alone leaves execution failures unresolved. [Physical start audit](donor_quality_7579264/findings.json)

At identical physical starts, the median change in the first eight translation commands under background perturbations is 0.08371 in controller units for native v184 and 0.00000676 for visual retrieval. The retrieval policy selects the same demonstration in 24 of 40 background trials. All 32 background trials whose clean counterpart succeeds remain successful for visual retrieval. The measurements describe sensitivity to appearance at the initial state and do not hold state fixed after the first command.

The clean deficit includes more than one placement failure. In a paired clean replay, the cup initially enters the plate region and is dragged out while the gripper remains closed. Earlier opening alone preserves the placement and recovers that replay. In the two-pot task, one pot slides out of the support region after release. Neither matched eight-step pause recovers that case. An observable pre-opening support readout trained on clean demonstrations fails its independent clean check. A separate first-action arbitration rule retains clean successes when scored on archived alternatives, but selects retrieval on only five OOD cases and reaches 77 of 120 overall.

An outcome-conditioned crossing isolates the donor and the execution layout on the nine visual failures that the mean-layout control solves. Replacing the donor while keeping the image layout recovers seven cases. Keeping the initial donor and using the mean layout recovers none. Six recoveries correspond to one moka-pot initialization under six render variants. This finding motivates learning donor feasibility from physical transfers among original clean demonstrations. [Crossed donor and layout control](crossed_layout_findings.md)

A pairwise ranker trained on 924 physically executed transfers among 308 original clean demonstrations solves 54 of 70 held-out clean starts with image-derived layouts. The original distance rule solves 53, and always choosing the second-ranked demonstration solves 56. The learned ranker gains five and loses four relative to the original rule, and it misses the predefined screen for a new Plus run. [Clean transfer ranking](../clean_transfer_rank/findings.md)

Adding a donor proposed by the clean task-mean layout expands 23 of 70 held-out clean candidate sets. Hindsight coverage stays at 67 out of 70. With the expanded pool, a ranker with a regularized donor-specific reliability intercept solves 57 compared with 55 for the same geometry-only model and 53 for the original nearest donor. The reliability intercept recovers eight cases and introduces four failures relative to the nearest donor. A margin switch calibrated on out-of-fold original training transfers solves 55, with five gains and three losses. Both variants miss the clean regression limit. Exact replay of all disagreements traces two introduced failures to before the grasp-and-move criterion and two to after that criterion but before placement. [Donor reliability, controls and replay](../donor_transfer_prior/findings.md)

## Scope of the claim

These experiments support a clean-only visual-geometric retrieval system improving control under several visual shifts on an exposed development panel. The current policy still has a 20-point clean deficit relative to v184, and clean retention is required before opening the reserved confirmatory panel. One frozen training setup, three visual disturbance categories and ten tasks support a scoped robustness claim. The work still needs independent confirmation, additional perturbation categories and a clean-preserving policy to support a broader benchmark claim.

[Base results and action tapes](full_panel_results/verified.json) · [Mean-layout protocol and scores](mean_control_results/findings.md) · [Paired appearance sensitivity](full_panel_results/appearance_stability.json) · [Placement experiments](../support_timing/findings.md) · [Arbitration experiments](arbitration_findings.md)
