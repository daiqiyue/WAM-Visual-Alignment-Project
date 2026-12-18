# v11 fixed2000 training completed; control results pending

Latest actual execution: CPU endpoint gate6868174 COMPLETED91seconds/0:0, finite retained2000 checkpoint/source/sampler/restore checks passed. CPU completed curves6868925 COMPLETED15seconds/0:0; both PNGs inspected by assistant, no human review. Primary fixed40 GPU evaluation6868936 verified RUNNING on H100; no new complete score. CPU summary6868937 and paired analysis6868943 wait; supplemental readout6868944 waits for primary evaluation. Earlier gate-pending statements below are prior snapshots.

![Completed validation curves](evaluation/figures/validation_completed2000.png)
[All raw training curves](evaluation/figures/training_completed2000.png)

H100 job6868084 COMPLETED/0:0,3795 allocated GPU-seconds. Exactly2000 contiguous updates,308 posttraining train episodes,1987 distinct windows,1940 valid video-FM updates. Sample/task/episode order matches both original v8 augmented controls. Every arm starts independent originalC0; no v10/smoke trained weights inherited.

|Step|Clean action validation FM|Augmented action validation FM|Augmented Theia1-cosine|Clean Theia readout1-cosine|
|---:|---:|---:|---:|---:|
|0|0.00189449|0.07706744|0.99319788|0.99348294|
|1000|0.00348304|0.03811608|0.63107918|0.65866550|
|2000|0.00329536|0.02931073|0.54110340|0.55597962|

Same20 fixed validation windows/10 posttraining-disjoint episodes. At2000, clean/augmented action losses are+2.16%/+0.61% against augmentation-only and+0.09%/+0.57% against self-consistency. There is no offline action-loss advantage. Target cosine still improves; three points do not prove plateau or justify extending unchanged training. The fixed2000 endpoint remains selected; no switch to1000 based on results.

All trainable parameters/optimizer next-update restoration matched exactly and all-loss/augmentation restore passed. Native4-step8-action inference repeated exactly with expected routing. The separate CPU endpoint finite/source gate6868174 was still running at last check; it alone submits the primary40-case development evaluation. No new success rate is available.

Checkpoint SHA256:9728660271aa8500375c8b343d1b54e847f713e36e7fec9bb8a3204506c0c8dd

Weights are in authorized team checkpoint storage, original path is a symlink. Existing v3/v4/v5 results and v8 controls remain untouched. C0 sawlibero_all; posttraining uses onlyLIBERO-10.

Theia feature cache reuse is real: all7934 required full-schedule/validation payloads existed before full admission. Observed update times do not include isolated cold teacher encoding. Historical isolated generation cost is unavailable, not zero. Actual training3795seconds includes node staging, loading, I/O, validation and restore; CPU-only1000 readout116seconds and cached-reference11seconds are separate.

Completedv10(4885)+v11smoke(699)+v11training(3795)=9379GPU-seconds. Remaining primary evaluation cap3600 and supplemental readout cap900 keep worst-case total13879seconds(3.8553hours), below18000; remaining jobs are not completed cost. Supplementary protocol fixed before new outcomes: checkpoints0/1000/2000, all20 validation windows, no training/rollout/teacher encoder; it waits until after the primary GPU evaluation.

Primary matching controls remain v8 augmentation_only/self-consistency, both with identical RGB augmentation/action-video objectives. Different teacher/target space/projector/loss/cache cost must be disclosed; this is not a pure single-loss causal comparison. The global OOD-near-clean goal is unproven.
