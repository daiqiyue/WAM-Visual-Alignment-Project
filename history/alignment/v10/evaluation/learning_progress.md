# H17 teacher-layer learning progress

Actual H17 log updates:2000/2000; status:completed. Same original C0, v7 recipe and fixed20 validation windows from10 episodes. C0 previously sawlibero_all; posttraining isLIBERO-10 only.

| Model | Step | Action validation FM | Theia validation1-cosine |
|---|---:|---:|---:|
|No alignment|0|0.00189449|unavailable|
|No alignment|1000|0.00190095|unavailable|
|No alignment|2000|0.00193745|unavailable|
|Theia H8|0|0.00189449|0.99318245|
|Theia H8|1000|0.00190199|0.64908357|
|Theia H8|2000|0.00195108|0.54471433|
|Theia H17|0|0.00189449|0.99348294|
|Theia H17|1000|0.00186357|0.62607813|
|Theia H17|2000|0.00194460|0.52341139|

![Actual validation](figures/validation_loss_completed2000.png)
![Raw training](figures/training_loss_completed2000.png)

Alignment is the existing current/first-future patch loss at RGB offsets0/2, with two camera views and the original validity mask. It is not a metric for every future frame. Video validation is unavailable; only actual training video loss is plotted.
Markers are original measurements and connecting lines do not create observations. Sparse points do not establish a plateau; lower auxiliary loss or different commands do not establish robustness. The fixed2000 endpoint is not selected using rollout scores.
Unique episodes/windows are counted from actual committed-update records; windows within an episode are not independent demonstrations. Dataset task indices and LIBERO benchmark task IDs have different ordering.

Control outcome entry: closedloop_report.md. Historical v3 results and unused heldout cases remain unchanged.
