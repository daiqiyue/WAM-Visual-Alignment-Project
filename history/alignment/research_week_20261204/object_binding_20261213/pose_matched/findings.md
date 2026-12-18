# Matched pose and time pairs on original clean demonstrations

Elapsed-step sensitivity offers one distinction between the fixed proprioceptive and visual phase heads. In 201 first-goal frames across 14 held-out clean demonstrations, increasing the elapsed input by 32 steps shifted average detachment probability upward by 7.29 percentage points for the pose head, 0.60 points for the visual head and 0.72 points for the receiver-relative visual head. Only that scalar changed during the diagnostic. It measures sensitivity in the fixed readouts. [Independent clock readback](../learned_handoff/time_readback_7736311.json)

The natural pairing test conditions on task and goal role, uses different original demonstrations, and requires closely matched pose, jaw opening and elapsed time while holding opposite detached-placement labels. The fixed rule found 154 training pairs across 173 demonstrations and 28 independent validation pairs across 28 demonstrations. Of the latter, 20 demonstrations supplied positive anchors, which determine the pair weighting. This is a small diagnostic slice of naturally difficult observations. Six new heads completed and reproduced their saved probabilities exactly when restored independently. [Support and raw pair indices](support_7736362.json) · [Weights](/path/to/shared/assets/cosmos_visual_alignment/object_binding_dec13/pose_matched_7736379/heads.pt) · [Independent contrasts](/path/to/shared/assets/cosmos_visual_alignment/object_binding_dec13/pose_matched_7736379/independent.json)

| Clean readout | Detachment Brier ↓ | Detachment AP ↑ | Matched pair ranking ↑ |
| --- | ---: | ---: | ---: |
| Pose, task, role and elapsed time | 0.014468 | 0.972511 | 81.7% |
| Visual features and phase | 0.010905 | 0.982825 | 73.3% |
| Receiver-relative supervision | 0.011320 | 0.983465 | 73.3% |
| Receiver-relative plus random negative pairs | 0.011392 | 0.981928 | 73.3% |
| Receiver-relative plus natural matched negative pairs | **0.010441** | 0.982764 | 70.0% |

The natural matched loss reduces full-split detachment Brier by 0.000952 versus random negative pairs, with a descriptive held-out episode interval of [−0.001583, −0.000327]. The 28-pair ranking drops by 3.3 percentage points. The change in this metric is based on few positive-anchor episodes. The matched loss's mean relative XY error is 4.63 cm, compared with 4.55 cm for the random-pair control and 4.51 cm for the original receiver-relative head. The result supports a small clean probability-quality improvement relative to the two geometry-supervised controls. The baselines already cover the hard-pair ranking and relative geometry metrics more effectively. This geometry-gated training variant therefore lacks evidence to justify an additional OOD policy trial on its own. [Per-seed evaluation](/path/to/shared/assets/cosmos_visual_alignment/object_binding_dec13/pose_matched_7736379/verified.json)

Temporal shortcut evidence in memory-augmented VLAs motivates explicit checks of timing signals. Phase-conditional grounding studies also distinguish the image referents used for picking from those used for placement. This experiment separates the visual evidence for already released placement from the elapsed scalar in a fixed head and estimates the effect of a particular clean-only matching loss. [Zhang and An](https://arxiv.org/abs/2611.14488) · [Chavan et al.](https://arxiv.org/abs/2609.05376)

## Accuracy at the pre-opening decision

The recovered relative head improves full-validation XY error across 70 held-out clean demonstrations, but its error is higher on the nine registered two-task episodes near their first opening. At leads 1–16 and 17–32 on the original frame grid, the world-coordinate head gives 4.12 and 3.32 cm mean relative XY error. The relative-coordinate head gives 4.36 and 3.72 cm. Both variants use exactly the same observations in both comparisons. Each lead bin has one frame per episode.

| Original commands to opening | Empirical allowance | Reference truly inside | World errors (false inside / false outside) | Relative errors (false inside / false outside) |
| --- | ---: | ---: | ---: | ---: |
| 1–16 | 0 | 4/9 | 1 / 3 | 1 / 4 |
| 1–16 | 2 | 4/9 | 2 / 3 | 1 / 2 |
| 17–32 | 0 | 2/9 | 0 / 2 | 1 / 1 |
| 17–32 | 2 | 2/9 | 0 / 2 | 1 / 1 |

The train-mean relative location is only 2.21 cm from the observed location on average in the late bin, but it declares all nine observations inside and would misclassify five. Relative XY error, expected horizontal release band, collision-free motion, successful release and eventual task completion are distinct quantities. This small readback establishes the first two only. The two-command allowance improves two relative-head decisions in one bin and has no uniform effect across the two heads. The numbers are a reason to validate a training objective at the decision window and preserve both kinds of decision error. [Locked protocol](release_margin_protocol.md) · [Per-frame data](release_margin_7736689.json) · [Independent arithmetic readback](release_margin_independent.json)

## Directly supervise the receiver margin

The all-task support audit supplied 711 pre-opening windows from 238 original clean training episodes and 160 from 53 independent validation episodes. Twelve of 16 task-role pairs had at least 12 training examples with sustained detached terminal placements, covering eight tasks. Fitting used the same data, initialization, optimizer, 700 update batches and extra-window samples in both new arms. Only the added loss changed. No policy weights changed.

| Supervision | Brier ↓ | False inside / outside | Relative XY error ↓ |
| --- | ---: | ---: | ---: |
| Original receiver-relative | 0.2143 | 2 / 42 | 5.28 cm |
| Extra coordinate loss near opening | 0.1379 | 6 / 25 | **3.20 cm** |
| Decision margin near opening | **0.1094** | **2 / 19** | 5.27 cm |

The paired Brier difference between extra margin and extra coordinate supervision is −0.0285, with a descriptive episode interval of [−0.0568, −0.0022]. The aggregate improvement comes mainly from the 80 windows closest to opening. Six newly fitted heads and three baseline heads reproduced all reported predictions in an independent allocation. The initial coordinate gradient of the added margin loss was 22–38 times the extra coordinate control. A separate gradient-only contrast uses precomputed weights from the training minibatch to check this contribution. [Fit and per-seed results](/path/to/shared/assets/cosmos_visual_alignment/object_binding_dec13/placement_margin_7736915/verified.json) · [Recovery](/path/to/shared/assets/cosmos_visual_alignment/object_binding_dec13/placement_margin_7736915/independent.json) · [Locked gradient contrast](placement_scale_lock.json)
