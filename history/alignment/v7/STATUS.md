# v7 status

Code compiled. Three-arm64-update GPU smoke job6854579 was verified RUNNING.
Initialization parity, gradients, sampler and restore results remain pending
until the per-arm status/evidence files prove completion. No control result.
Do not resubmit a live job because observation times out. Preserve failures.

Update:6854579 terminated after the baseline completed64 updates. Baseline native
sampler parity is exact0; next-update restore is exact0; four-step inference passed.
Its validation actionFM was.00189449 at0,.00189056 at32,.00188319 at64.
DINOv2 failed before its first optimizer update because the inherited gradient
diagnostic selected a frozen parameter. Theia had not started. The failure and
source snapshots remain intact. V7 adapts only that diagnostic to select a
trainable head parameter; v6 source and training arithmetic are unchanged.
Teacher-only retry6854699 is submitted,64 updates per teacher, max30 H100 minutes.
No new clean/OOD score is available yet. Check the actual Slurm handle/status.

Update:6854699 completed both teacher64-update arms, actual sampling and exact
next-update restoration. The3 initial action digests match. Correctness gate
passed. Independent matched2000-update baseline/DINOv2/Theia job6854798 is
submitted (one H100, max3hours), each from C0 without smoke-weight inheritance.
The40-case old development list per model (10clean/30Plus, all10tasks) is locked
in evidence/pilot2000_plan.json. Evaluation remains planned/not submitted.

Evaluation implementation compiled. CPU gate6854921 is queued afterany training
job6854798; it checks all three completed2000-update statuses, exact restore,
sampling and frozen source hashes before locking checkpoint hashes and submitting
the fixed120 development trials. Training failure submits no control evaluation.
Resource ceilings: training3H100-hours; conditional evaluation4H100-hours.
The latter is a maximum allocation for120 full-horizon trials, not actual usage.
Snapshot: training was verified RUNNING at25m45s, baseline at least910 updates.
The four frozen training source hashes remain unchanged. No OOD results yet.

Progress update: full-data warm_baseline completed2000 updates, exact next-update
restore and four-step sampling checks passed. Coverage308 episodes/1987 distinct
windows (2000 optimizer updates are not2000 unique demonstrations). Validation
actionFM:0=.00189449,1000=.00190095,2000=.00193745; no loss improvement is claimed.
Warm_dinov2 was observed training beyond110 updates; warm_theia follows it.
Per-case/category/paired audit and video gallery tooling is prepared; a CPU summary
job is automatically queued after any evaluation exit, preserving partial/missing
results. This does not constitute a completed evaluation.

Next milestone: warm_dinov2 completed2000 updates and exact restore. Fixed20-window
validation actionFM at0/1000/2000 was.00189449/.00189675/.00197119; alignment
1-cosine was.997054/.545684/.422420. Teacher alignment improved, while action
validation did not; neither is a closed-loop robustness result. Warm_theia is
actively training (at least310/2000). Job6854798 remains live; gate6854921 waits.
CPU evaluation/report import preflight6855281 passed, evidence entry_preflight.json.

Training complete: all3 arms reached2000 updates, exact restore and inference
checks passed. All covered308 episodes/1987 unique windows. Final validation
actionFM: baseline.00193745,DINOv2.00197119,Theia.00195108; auxiliary1-cosine:
DINOv2.422420,Theia.544714 (different teachers are not directly rankable).
Training allocation epilog:2h31m46s on oneH100. Points:training_validation_points.csv.
Gate6854921 passed; evaluation6855543 is RUNNING, CPU final summary6855544 queued.
Baseline clean completed10/10 successes; OOD and teacher evaluations remain
incomplete. Partial CPU summary6855580 also submitted, no new GPU trials.
Held-out metadata audit found one task/light stratum has zero unexposed variants
after known historical protocols; see evidence/heldout_availability_audit.json.
No new independent-final protocol is falsely claimed locked or executed.

Completed update (2026-11-07): evaluation6855543 and CPU summary6855544 finished.
120/120 valid trials,80/80 initial-state/input pairs verified. Baseline clean10/10,
Plus15/30; DINOv2/Theia each clean9/10,Plus16/30. Both gain task1 sensor noise and
lose task9 clean. Background4/10 and lighting8/10 for all arms. No credible
general robustness gain or closing of the clean/OOD gap. Evaluation5138GPU-sec.
Figures use actual raw measurements; physical assets remain in shared storage.
Entry: completed_findings.md. No automatic Theia/S-VAM continuation. Next planned
test: matched augmented-memory consistency, correctness and throughput smoke first.
