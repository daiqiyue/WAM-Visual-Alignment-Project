# Executed temporal coverage and task-number mapping

CPU analysis of completed training records only; no new optimizer update or rollout. Both arms have exactly the same2000 window presentations,1987 distinct windows,308 train episodes.

Dataset group numbers differ from benchmark task numbers. Actual instructions match10/10 tasks exactly; this is an analysis-label convention difference, not evidence of a training input bug. Raw historical records are preserved. Use task_index_mapping.csv or matched_validation_by_benchmark_task.csv when relating losses to rollout tasks.

|Benchmark task|Dataset group|Train episodes|Early/middle/late presentations|Episode-thirds visited|Episodes sampled in last10%|
|---:|---:|---:|---:|---:|---:|
|0|5|27|66/67/67|81/81|15|
|1|7|40|67/67/66|120/120|21|
|2|3|33|67/67/66|99/99|14|
|3|8|28|67/67/66|84/84|19|
|4|0|31|67/67/66|93/93|12|
|5|9|33|67/67/66|99/99|12|
|6|1|29|67/67/66|87/87|14|
|7|4|35|66/67/67|105/105|16|
|8|6|24|67/66/67|72/72|14|
|9|2|28|67/67/66|84/84|14|

All924 eligible episode-thirds were visited at least once.151 of308 episodes had at least one sample in their final10%. Thus there is no evidence that an entire trajectory third was omitted; this is not proof that2000 updates are sufficient for control or that terminal actions are mastered.The actual full-future videoFM count is1940 of2000, matching executed masks.

The fixed validation contains20 windows from10 episodes (one per task), at25%/75% of trajectories. It is not all71 eligible validation episodes and does not directly measure final10% actions.

The shared clean failure is benchmarktask9 (mug/microwave), which corresponds to datasetgroup2, not datasetgroup9. Its fixed two-window clean validation FM is:

|Model|0|1000|2000|
|---|---:|---:|---:|
|augmentation_only|0.00728088|0.01314897|0.01240003|
|memory_consistency|0.00728088|0.01381379|0.01250467|

This window-level loss is a proxy on one episode and is not a causal explanation of the clean failure. In particular, no endpoint-phase or attention diagnosis is inferred. Do not change the dataset sampler, action protocol or alignment target on the basis of numeric task IDs. The matched consistency rollout is still running.
