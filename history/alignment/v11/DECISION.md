# v11: frozen clean teacher targets under perturbed observations

Completed v10 preserves clean10/10 but OOD16/30 exactly matches oldH8 in all30 labels. Background4/10 and sensor4/10 remain weak. Lower teacher loss and directly aligning native H17 were insufficient. Do not extend the unchanged clean-only recipe or select the better-looking1000 checkpoint after the fixed2000 evaluation.

New hypothesis: use the same frozen Theia, H17 input, LN/Linear projector, warm native expert/8-depth residual reader, LoRA/freezing, LR1e-5 and coefficient.1. The teacher sees original clean real RGB at offsets0/2, two views, original future-valid mask. The student alignment is measured on the exact augmented video forward whose memories feed the action expert. Targets remain loss-only. Inference keeps the same expert and removes teacher/projector.

Use the existing, unchanged v8 photometric augmentation. Preserve its .5clean+.5aug action FM, same action noise across branches, and original clean video FM. Main matching references are completed v8 augmentation-only and self-consistency2000; v10 clean-only is descriptive because its training distribution/objective differs. The no-alignment control's unused memory-MSE diagnostic is not comparable numerically to teacher cosine. Teacher vs self-target also differs in target space, loss form, projector and offline teacher cost; do not call that a pure single-loss causal comparison.

All new weights start independent originalC0, never v10-trained parameters. ReleasedC0 sawlibero_all; posttraining staysLIBERO-10 with the same308 training episodes and fixed20 validation windows from10 independent posttraining episodes. Same sampling/noise/normalization/time/positions/horizon and2000 endpoint. No teacher is added and no action head is redesigned.

First replay16 actual updates of the old v8 augmentation-only control; then independently smoke16 teacher updates, actual H17 gradients, future-noise identity, no teacher input to action, exact next-update/all-loss/augmentation restore, and native4-step inference. CPU pixel/route checks are not GPU correctness. Admit one2000-step teacher pilot only after actual smoke cost/memory and fidelity pass. Use the same40 exposed cases only afterward; preserve all gains/losses. No new formal/heldout or3-seed runs now.

The raw-HDF5 state schema audit is a separate future data capability, not a prerequisite or implemented counterfactual renderer here. No new raw-data download or simulator rendering is needed for this hypothesis.
