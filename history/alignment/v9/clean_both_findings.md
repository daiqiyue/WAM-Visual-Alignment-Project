# v9 paired clean subsets complete

**Augmentation-only:9/10. Memory-consistency:9/10.** Both use2000-step seed0 checkpoints and the identical10 prelocked development clean cases. This is a one-seed/one-initialization-per-task subset.

All paired outcome changes:

- loss: clean_case006, benchmark task6; control=True, consistency=False.
- gain: clean_case009, benchmark task9; control=False, consistency=True.

The consistency model recovers clean_case009 but loses clean_case006; net clean success count is unchanged. This does not establish equivalence or general benefit. Action changes are measured only from the shared initial observation; they do not imply equal later physical states.

All20 source contracts, counter/cache/RNG resets, action trace lengths/chunk seeds and finite executed action arrays passed CPU checks. All10 paired initial physical states and first inputs match exactly. Genuine520-step failures are retained, without performance-improving reruns.

Control OOD is already15/30; method OOD remains incomplete and unavailable as a full score. The existing80-trial job6865025 continues, with CPU6865026 waiting for terminal full analysis. No checkpoint, case list or loss is changed.

Raw cases/videos:clean_both_by_case.csv; paired cases:clean_both_paired_cases.csv. Hash/reset/action proof:evaluation/evidence/clean_both_completion.json. Earlier snapshots remain preserved.
