# Sensor-family reporting protocol for the locked v9 development cohort

Fixed before new v9 control outcomes. Reuse the existing pinned source audit and40 cases per model; no new task, initialization, sample selection, or rollout is added.

|Official sensor family|Planned cases per model|Old v8 augmentation-only,2000|Old v8 consistency,2000|New v9 results|
|---|---:|---:|---:|---|
|Motion blur|0|unavailable|unavailable|unavailable: not in protocol|
|Gaussian blur|1|0/1|0/1|not run|
|Zoom blur|3|3/3|3/3|not run|
|Fog|5|1/5|1/5|not run|
|Glass blur|1|0/1|0/1|not run|

The old results above are descriptive reuse of existing v8 records, NOT new v9 evaluation. Each family contains different tasks/severities, so differences between cells do not identify the causal effect or inherent difficulty of a corruption family. Counts are too small to establish stable per-family rates.

The completed v9 CPU reporting stage will produce all five rows for both methods and both recipes in evaluation/sensor_family_success_summary.csv. Missing motion-blur coverage stays unavailable, never0% and never an invented denominator. Aggregate OOD remains the original30 cases/model; this table neither increases sample size nor changes the prelocked80-rollout cohort.

Source mapping: ../v8/evidence/sensor_coverage_audit.json, reusing its recorded noise ranges and checking the pinned official source SHA. Source/record hashes and the actual CPU reference check are in evaluation/evidence/sensor_report_check.json. The reporting check performed no GPU model execution and created no v9 success measurements.

The training intervention remains unchanged: half original RGB augmentation, otherwise uniform custom optical families on external RGB. The training operators are not official bit-exact benchmark operators. Five training families do not imply that all five are tested by this development list.
