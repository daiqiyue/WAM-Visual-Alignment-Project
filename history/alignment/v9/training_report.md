# v9 paired2000 training complete; control evaluation running

Training job6863653 COMPLETED/0:0,7363 allocated H100 GPU-seconds. Both independently initializedC0 models finished2000 optimizer updates; all exact next-update parameter/loss restoration and native4-Euler sampling checks passed. The full paired80-trial comparison is pending; the completed augmentation-only control is now reported in control_completed_findings.md.

|Final validation metric|Coverage augmentation only|Coverage + memory consistency|Difference|Lower task means/10|
|---|---:|---:|---:|---:|
|action_loss|0.00245474|0.00256520|+4.50%|1|
|augmented_action_loss|0.03971787|0.03928724|-1.08%|6|
|alignment_loss|0.08536789|0.07449033|-12.74%|10|

All6 actual validation points at0/1000/2000 are retained. Each measurement uses the same20 fixed windows from10 episode-disjoint validation episodes; both sample identities and augmentation metadata match at every paired stage. Full2000 training sample/augmentation sequences also match. No missing point was interpolated.

Per arm:308 eligible LIBERO-10 train episodes,1987 distinct windows,1940 videoFM updates. Augmentation counts are exactly shared:1002 original-v8,191 Gaussian blur,224 glass,213 fog,190 zoom,180 motion. Corrupted versions/noise samples are not independent demonstrations. C0 was released afterlibero_all exposure; our posttraining usesLIBERO-10 only.

Memory relative MSE is against each model's own detached clean-student target, not a common frozen semantic teacher. Its12.74% reduction across10/10 task means shows training-distribution discrepancy reduction, not semantic accuracy or robust control. CleanFM is4.50% worse and only1/10 task means is lower; augmentedFM is1.08% better and6/10 lower. The offline evidence remains mixed. Neither3 sparse validation stages nor loss descent establishes a plateau.

Original head/readout, LoRA ranks, LR, loss weights, normalization, time/position precision, nativefuture-noise tokens and4-step/horizon8 policy protocol were retained. The changed factor versusv8 is RGB augmentation coverage; this is not a new S-VAM/AGRA/Robust-WAM reproduction. There is no online visual teacher or augmentation.

Completed smoke+training stages:699+7363=8062GPU-seconds/2.2394GPUh. Ongoing evaluation is separate and its final actual cost remains pending. Adding the predeclared5400-second evaluation allocation gives13462seconds/3.7394h maximum, under18000. Oldv8 costs25505seconds remain separately recorded; CPU bookkeeping is notGPU work. Full-control actual latency/memory/cost remain unavailable until execution.

CPU full curves6863842 COMPLETED19seconds/0:0 and visually inspected. Final checkpoint/optimizer/source audit6863824 COMPLETED87CPU-seconds/0:0; the fixed80-case evaluation6865025 is now actuallyRUNNING, with CPU summary6865026 pending. The evaluation plan 743b11895a181e7428c2388468f4d41ab482226297f9c36c81a113ca902c9369 freezes75 source files and both2000 checkpoints. No duplicate submission or early control-based checkpoint selection. Reserved140-case list andv3 final remain unused/unchanged.

[Validation curves](figures/validation_loss_completed2000.png) · [Raw training curves](figures/training_loss_completed2000.png) · [All paired validation stages](analysis/paired_validation.md).

Checkpoint, metadata, raw measurements and earlier partial snapshots remain preserved. Actual team-shared model paths are reached through outputs/full_data2000_attempt0; no public upload. Evidence:evidence/training_complete_review.json.

Next action:finish the already running locked development comparison, then interpret raw paired successes in both directions. No additional training/Theia/S-VAM extension or new formal seed is triggered by these losses. The objective of credibleOOD performance close toclean remains unproven.

Closed-loop startup verified: augmentation-only clean_case000 completed successfully at264steps.33 finite action chunks, correct reset/RNG/source contract, and oldv8 identical initial state/input; video stored in shared assets. This is not an aggregate success rate or alignment benefit. Remaining fixed cases continue in6865025; see evaluation/evidence/live_progress.json.

Completed augmentation-only control:clean9/10,OOD15/30 (lighting7/10,background4/10,sensor4/10), versus oldsame-budget augmentation-only9/10 and17/30.40 paired starts/inputs and all execution checks passed in CPU6865571/11seconds. This is one gain/three losses, not a coverage improvement in this fixed subset; it does not determine the still-running consistency-loss effect. Independent evidence:control_completed_findings.md and evaluation/evidence/control40_snapshot/.
