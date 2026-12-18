# Actual4000-step continuation learning progress

Model component state:completed_model_components; scheduler state is recorded separately by the completion gate.

Inherited2000 prefix is included once. Smoke weights/logs are excluded. No additional measurement is interpolated.

|Model|Logged committed steps|Latest validation step|CleanFM|AugmentedFM|Memory relativeMSE|
|---|---:|---:|---:|---:|---:|
|augmentation_only|4000|4000|0.00303322|0.02378035|0.10376687|
|memory_consistency|4000|4000|0.00303522|0.02302176|0.08712496|

Memory target is the changing clean student memory, not fixed-teacher semantic accuracy. Weight0 control monitors it; method trains with weight.1.
C0 sawlibero_all; post-training isLIBERO10 only.20 windows are10 episodes, not20 independent demonstrations.

![Validation](figures/validation_loss.png)

![Training](figures/training_loss.png)

Raw source-hashed points:training_validation_points.csv. This report contains no new control outcome.
