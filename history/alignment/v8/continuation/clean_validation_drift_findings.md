# Clean validation drift: existing measurements through3500

CPU arithmetic only; no new training, rollout, or checkpoint selection. All10 tasks are retained, with2 fixed validation windows per task from10 episode-disjoint episodes. The companion CSV explicitly maps dataset indices to benchmark task indices using the audited instruction mapping.

The augmentation-only control has clean actionFM above initialC0 in10/10 task episodes at3500. The increase is not limited to the task that failed the completed2000-stage clean rollout.

Benchmark task9 (dataset2), yellow/white mug into microwave and close it, contributes 45.36% of the aggregate signed initial-to3500 cleanFM increase and 86.42% of the signed3000-to3500 rebound. Its cleanFM is0.00728088→0.01279859 from initial to3500; other tasks retain positive initial-to3500 differences too. These are contributions to signed mean loss changes, not fractions of rollout failures or independent demonstrations.

This task is also the shared clean failure of the completed2000-stage augmentation/consistency models. That association does not establish why the policy fails: offline noisy-action FM and closed-loop sampled control differ, there are only2 validation windows per task, and the3500 checkpoint has not been evaluated in closed loop. No contact or semantic failure cause is inferred.

The existing4000 endpoint and80-case comparison stay fixed. Matching method3500 validation is not yet run. This diagnostic does not justify selecting3500 or changing the current recipe. If paired4000 control still shows clean degradation, preservation ofC0 behavior is a concrete question for a later bounded experiment, separate from whether additional memory consistency improvesOOD. No such experiment is launched here.

Evidence: clean_validation_drift_by_task_through3500.csv and evidence/clean_validation_drift_through3500.json. Source raw means are the initial/2000/2500/3000/3500 validation JSONs indexed by the CSV columns; the raw inputs are unchanged.
