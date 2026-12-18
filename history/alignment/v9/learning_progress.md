# v9 measured learning progress

State:completed_model_components; scheduler completion is separate. No control success rate.

|Model|Step|Clean FM|New-recipe augmented FM|Memory MSE|
|---|---:|---:|---:|---:|
|augmentation_only|0|0.00189449|0.07334503|0.09428898|
|augmentation_only|1000|0.00264341|0.05124060|0.09005441|
|augmentation_only|2000|0.00245474|0.03971787|0.08536789|
|memory_consistency|0|0.00189449|0.07334503|0.09428898|
|memory_consistency|1000|0.00271173|0.05015910|0.08361572|
|memory_consistency|2000|0.00256520|0.03928724|0.07449033|

All points measured. New-recipe augmented metrics are not directly ranked against the old augmentation distribution. Memory uses each model's own detached clean-student target, not a frozen semantic teacher. Repeated windows/noise are not independent demonstrations. No convergence or robustness claim from loss.
