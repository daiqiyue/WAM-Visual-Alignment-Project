# Correction decision — do not start new training

Decision UTC 2026-10-28T02:30:21.970884+00:00. All five model diagnostics and30 same-state pairs have completed. **No correction model is launched;0 policy updates,0 new closed-loop episodes.** This decision is evidence-based, not a lack-of-budget stop.

The only considered candidate is **agra_observed_target_only**: retain current+future video tokens and complete native action memory, remove only future-group alignment targets. No alternative teacher, layer, head, learning-rate or multi-factor search was attempted.

Actual evidence: AGRA seed0 validation future-projector cosine is0.7006/0.6702 (external/wrist), below repeat-current0.9583/0.8620. This is not specific to a harmful future objective: current readout also has imperfect reconstruction. Four fixed normalized gradient windows show mixed future/action directions, not a consistent conflict; weighted gradients do not establish objective dominance. Slight current-token invariance gains do not reduce background-induced action changes.

Therefore the prerequisite for a targeted corrective change is not established. Dropping future targets now would test an unresolved attribution question, not repair a demonstrated bug or guarantee robustness. Stop expansion and report the complete three-seed comparison plus these bounded mechanism findings. Keep all negative results and old checkpoints.

If this one candidate is independently authorized later, a valid comparison must start from the identical C0/seed0, use the locked308-episode split/data order,5000 action updates, LoRA rank, optimizer/LR, video/action objectives and projector capacity. Each remaining alignment group must use a valid-token mean; compare0.1*current loss to the original0.1*(current+future)/2, with gradient magnitude reported explicitly. Do not silently halve the total objective. Preserve both video time groups and all action tokens. Reuse the audited original full-target seed0/5000-step control; do not warm-start just one arm. Write a new pre-execution budget and stopping rule before running. Development assessment uses only the old development list. Any comparison to v3 final is exposed/exploratory; independent confirmation is not available from the already-viewed final list.

Not run: correction smoke, correction training, correction checkpoint/restore, correction closed-loop evaluation. These are deliberately absent, not pending success claims.
