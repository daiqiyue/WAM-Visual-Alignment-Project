# Paired2000-vs4000 development comparison

State:completed. Reuses80 old trials; no policy rerun from this analysis.

Within4000 isolates the added loss. Cross-budget changes include extra training; not fullLIBERO-Plus or independent final evaluation.

|Step|Model|Clean|OOD|Lighting|Background|Sensor|
|---:|---|---:|---:|---:|---:|---:|
|2000|augmentation_only|9/10|17/30|8/10|5/10|4/10|
|2000|memory_consistency|9/10|19/30|9/10|6/10|4/10|
|4000|augmentation_only|10/10|15/30|7/10|4/10|4/10|
|4000|memory_consistency|10/10|16/30|8/10|5/10|3/10|

All cross-budget outcome flips (both directions):

- augmentation_only: clean_case009, gain.
- augmentation_only: plus_case009, loss.
- augmentation_only: plus_case025, loss.
- memory_consistency: clean_case009, gain.
- memory_consistency: plus_case005, loss.
- memory_consistency: plus_case013, loss.
- memory_consistency: plus_case018, loss.

Only starting states/inputs and RNG rules are paired; later trajectories may diverge. No human failure annotation is fabricated.
