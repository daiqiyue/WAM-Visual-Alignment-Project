# v9 control clean subset complete

Augmentation-only control,2000 updates,training seed0: **9/10** successes across all10 fixed development tasks. This is not a complete80-trial evaluation or a new formal benchmark.

Failed cases:['clean_case009']. Each failure reached the genuine520-step limit; none is rerun for a better outcome. Infrastructure errors0.

Old v8 matched2000 augmentation-only control:9/10. Changed clean success labels:[]. Training augmentation changed; lower offline cleanFM did not improve these clean outcomes. This is not proof that augmentation has no effect in other cases.

All10 source contracts, counter/cache/RNG resets, chunk seeds, finite executed action arrays and trace lengths passed CPU checks. All10 initial simulator states and first inputs exactly match the same oldv8 cases. Only starting conditions and RNG rules are paired; later physical states may diverge.

The consistency model has not yet been evaluated, and the control OOD subset is incomplete. Therefore alignment benefit, clean/OOD gap, and aggregate method success rate remain unavailable. The same80-case protocol continues unchanged in job6865025, with CPU summary6865026 pending.

Raw cases/videos:control_clean_by_case.csv. Detailed immutable-source/metadata evidence:evaluation/evidence/control_clean_completion.json. No GPU simulation was rerun by this analysis.
