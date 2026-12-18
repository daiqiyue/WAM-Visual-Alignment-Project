## 2026-11-19T22:04:58.157448+00:00 Latest allocation state after zero-update CUDA failure

Future7178526 failed0policyupdates/34allocatedGPU seconds in the pre-stagingCUDAprobe (`device_count=1`, `cuda_is_available=False`, CUDAunknowninitializationerror). Originallog/probe/UUID/Slurmterminalproof preserved in runtime_recovery/original_zero_update_failure_7178526. Rootcause unresolved; no methodchange or hardwarecausalclaim. NoC0/checkpointloaded, noSharedoutput/claim created.

Replacementfuture7178610 is actuallyRUNNING on a different allocation, with the same frozen diagnosticamendment/script and an allocation-only exclusion of the observedfailure node. Current7178525 passedCUDAarithmetic and194.97secondC0staging, nowfreshC0loading; healthy none7177286continues(total3145at22:04UTC). Actualcurrent/futurefullC0coldrestore and15kguardremainuncompleted. IndependentCPU7176964 nowwaitsafterok7177286:7178525:7178610; downstreamcleanchain remainsqueued,0newrollouts/0newscores. Do not restart livejobs dueobservationtimeout.

## 2026-11-19T22:02:51.742588+00:00 Diagnostic-only recovery, original science plan unchanged

CPU7178352 passed4real-update reproducer/equivalence tests: at fixed step15000 the complete near target is invalid, the auxiliary correctly masks to zero, and the old nonzero-gradient debug assertion falsely aborts. CPU7178524 passed3execution/provenance tests. Originalcurrent7177160/future7176963 stoppedbeforefirstmilestone;4872loggeddiscardedupdates/8317allocatedGPUseconds and possibleunlogged-stepuncertainty preserved in runtime_recovery/masked_diagnostic_review/original_disposition.json. No checkpoint deleted. Healthynone7177286continuesunchanged.

Replacements7178525/7178526 are actualsubmittedandCPU-gated, with independenthashedexecutionplan1654649cc92ffd06da016bc17b3141aef8e0f374e857a3b7d7e3a4921466840e. Original151coresources, masks/losses/optimizer/C0/data/20000budget remainunchanged. FreshC0/coldown16verification isrequiredagain. ActualfullnewGPUrepair/training notyetcompleted; no newrollouts. CPU7176964dependency updatedtoall3validhandles. The downstreamclean60chain is genuinelyqueued but cannot runonpartialmodels. No newOODjobs.

[Live actual state](STATUS.md) · [Execution amendment](runtime_recovery/masked_execution_plan.json) · [Original interrupted jobs](runtime_recovery/masked_diagnostic_review/original_disposition.json) · [New evaluation](../v110_key_selected_evaluation/README.md).

# Matched native action-key alignment main experiment

Human explicitly resumed the goal. Source/data/storage/Slurm CPU admission is job7176786; main GPU jobs are not submitted until its actual pass receipt.

Three methods none/current/future independently use the same releasedC0 lineage, native784current+future-noise memory, original actionDiT/QVLoRA/videoLoRA/eight residual readers. Teacher loss supervises the actual frozen key projections from the same actionFM pass. Real future teacher observations only enter loss. It is not a new action head or a full-scratch action-head experiment.

Each method continues its own strictly verified16-update prefix to a total20000, not20016; new retained updates19984. Constant LR1e-5 and lambda0.0028814234069235284 match qualification. Clean LIBERO10 only:308train/71validation episodes; releaseC0 sawlibero_all. Forecast20000 covers17788unique windows, all308episodes and stages, but is not achieved training coverage.

Full142validation atactualC0 and2500/5000/10000/15000/20000; fixed20-window shortvalidation at other1000multiples. Four fullFP32AdamW/RNG milestones5k/10k/15k/20k; select the lowest fullcleanvalidation actionFM among these four, tieearlier. No OOD/control result in checkpointselection. Resource-yield fullstate is excluded fromselection, and explicitresume requires priorjob authoritativelyterminal. Never restart due observationtimeout.

H100x1/8CPU/96G/10h each, ece/coe-gpu/coe-ice, three requested1800GPUrunminutes within1920 and16hpartition cap. Actualjob success is not guaranteed by16-step throughput. Capacity gate reserves3.503GB for15checkpointbounds,logs and futureevaluation; Shared≤400GB, no deletion ofunique oldresults. Checkpoints/assets go toShared; code/logreports toPersonal. Original failed32 branch is not continued.

After realtraining and independentCPU verification, run strictselected-checkpoint deployment andclean controls before original exposed LIBERO10/Long visual developmentOOD subset. No v3final rerun or fullbenchmark claim. New OODgain currentlyunmeasured.

Read jobs.json and current status, not old hold snapshots. plan.json appears only after CPUadmission. All updates/validation/checkpoint receipts are retained; teacher costs separate validation, realupdates, coldrestore probes andallocation history. Historicalqualification timing split remainsunavailable.

Latest scheduler observation 2026-11-19T20:41:31.845977+00:00: none element7176963_0/raw7177018 RUNNING in weight preparation; current/future pending user GPU-runminute quota. Extra main updates still0. CPUverifier7176964 waits dependency. See live_progress.json; do not resubmit existing tasks.
