# Clean-teacher / augmented-student learning progress

New arm: 2000/2000 committed updates. Fixed 20 episode-disjoint validation windows / 10 episodes.

|Model|Step|Clean action FM|Augmented action FM|Auxiliary|Metric|
|---|---:|---:|---:|---:|---|
|Augmentation only|0|0.00189449|0.07706744|0.13232503|memory MSE|
|Augmentation only|1000|0.00347420|0.03800539|0.12142323|memory MSE|
|Augmentation only|2000|0.00322557|0.02913445|0.11267343|memory MSE|
|Self-consistency|0|0.00189449|0.07706744|0.13232503|memory MSE|
|Self-consistency|1000|0.00356694|0.03737374|0.10779598|memory MSE|
|Self-consistency|2000|0.00329232|0.02914556|0.09515002|memory MSE|
|Clean Theia target|0|0.00189449|0.07706744|0.99319788|Theia 1-cosine|
|Clean Theia target|1000|0.00348304|0.03811608|0.63107918|Theia 1-cosine|
|Clean Theia target|2000|0.00329536|0.02931073|0.54110340|Theia 1-cosine|

![Validation](figures/validation_completed2000.png)
![Training](figures/training_completed2000.png)

Markers are actual measurements; connecting lines do not add measurements. No video-validation loss was recorded. Auxiliary metrics use different teachers/target spaces and must not be ranked against each other.
Independent original C0 initialization; C0 previously saw libero_all, posttraining only LIBERO-10. The exact v8 augmentation, action/video objectives, sampler and fixed2000 endpoint are retained. No checkpoint is selected from development rollout outcomes.
Lower representation or action losses alone do not demonstrate improved OOD control; see the paired closed-loop report.
