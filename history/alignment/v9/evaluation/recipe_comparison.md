# Same-budget augmentation-recipe comparison

State:completed. Old80 reused; new80 only.
Within v9 compares the additional alignment loss at matched augmentation. Cross-recipe differences include augmentation.
This is descriptive, one training seed and exposed development cases.

|Recipe|Model|Clean|OOD|Lighting|Background|Sensor|
|---|---|---:|---:|---:|---:|---:|
|v8_original|augmentation_only|9/10|17/30|8/10|5/10|4/10|
|v8_original|memory_consistency|9/10|19/30|9/10|6/10|4/10|
|v9_coverage|augmentation_only|9/10|15/30|7/10|4/10|4/10|
|v9_coverage|memory_consistency|9/10|16/30|8/10|4/10|4/10|

All cross-recipe flips, both directions:

- augmentation_only plus_case007: loss.
- augmentation_only plus_case013: gain.
- augmentation_only plus_case015: loss.
- augmentation_only plus_case025: loss.
- memory_consistency clean_case006: loss.
- memory_consistency clean_case009: gain.
- memory_consistency plus_case010: loss.
- memory_consistency plus_case013: loss.
- memory_consistency plus_case018: loss.

Only initial states/inputs and RNG rules are paired; subsequent trajectories may diverge. No human failure review is fabricated.
