# Fixed clean10 completed; full OOD pending

All ten predetermined clean cases at fixed2000/seed0. All20 initial-state/input comparisons with both completed v8 references matched exactly; trial counter/cache/RNG/action traces passed. No simulator re-run by this analysis.

|Setting|Clean successes|
|---|---:|
|Augmentation_only|9/10|
|Self_consistency|9/10|
|Theia_augmented|9/10|

Every clean flip versus both references:

No clean success-label flips.

Full30-case OOD success remains unavailable until the complete fixed cohort. This is not a full LIBERO-Plus result or proof of OOD robustness. Later rollout states naturally diverge despite paired starts/RNG rules. Teacher and train-only projector are absent from policy action inference. No human failure annotation performed.
