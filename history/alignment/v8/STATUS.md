# v8 status

最新完整结果：v8两组4000步与80/80新开发rollout全部完成。4k对照clean10/10、OOD15/30；一致性clean10/10、OOD16/30，仅2收益1退化；方法自身2k→4k OOD19→16，未见续训净改善。40/40模型间起点及80/80跨阶段配对通过，29次策略失败均为真实520上限，无基础设施错误/重跑。CPU6862107完成9秒、6862398完成14秒，英文图已生成。增量实际13969 GPU秒/3.8803h；v8两阶段累计25505秒/7.0847h，旧费用不重置。报告alignment/v8/continuation/completed_findings.md。目标未达；下一项仅为alignment/v9的扰动覆盖配对试验，CPU原语已实现并通过真实运行的合成输入不变性检查；真实训练图像检查、GPU smoke/训练/评测均未运行。旧v3/v4/v5与2k结果保留。以下为历史快照。

最新完整训练阶段：两组总4000步均完成，Slurm6859750 COMPLETED/0:0，实际9832 GPU秒。CPU6860016完成80秒并核验有限checkpoint/optimizer、33训练源码快照、共同初始化、精确16步前缀、相同采样与308训练episodes/3926不同windows，无验证泄漏；两模型精确恢复和native采样检查通过。全部7阶段/模型匹配验证与14点曲线已完成。4000点method相对control：cleanFM+0.066%、augFM-3.19%、memoryMSE-16.04%，不是控制收益证明。固定80条新开发评测6862106已实际RUNNING；CPU6862107等待其终态，新成功率尚无。报告alignment/v8/continuation/training4000_findings.md。140预留案例未运行，旧结果不变；以下为历史快照。

最新同预算3500验证：consistency相对control，clean动作FM+1.20%（2/10任务更低），增强动作FM-4.11%（9/10更低），memoryMSE-15.18%（10/10更低）。固定20窗口/10独立验证episodes身份/顺序配对，离线证据仍混合；各自student目标不等于公共冻结语义教师，未据此选择checkpoint或宣称控制收益。CPU6861825完成15秒，13个实际验证点和独立快照已保存。入口alignment/v8/continuation/paired3500_findings.md；第一组4k完成，第二组仍RUNNING向4k推进，新4k rollout尚未运行。以下历史快照保持原样。

最新同预算3000验证：control vs consistency的cleanFM0.00293338 vs0.00294021（+0.23%，3/10任务较低），augFM0.02697459 vs0.02672122（-0.94%，7/10较低），memoryMSE0.10671807 vs0.09028210（-15.40%，10/10较低）。固定20窗口/10独立验证episodes逐项身份和顺序匹配；动作验证差异仍小且混合，不是控制收益证明。CPU6861520完成19秒，12个实际验证点与独立图已保存。报告alignment/v8/continuation/paired3000_findings.md；第二组仍RUNNING向4000推进，暂无新4k rollout。以下为历史快照。

最新同预算验证：两组2500点均已实测并逐窗口身份/顺序配对。同增强对照 vs memory一致性：cleanFM0.00306442 vs0.00303028（-1.11%），augFM0.02787251 vs0.02827410（+1.44%），memoryMSE0.10926682 vs0.09218572（-15.63%，10/10任务较低）。离线指标混合，不能推断控制收益；每组memory参照为自身clean student，并非公共冻结语义教师。CPU6861204完成17秒，保存独立曲线；分析入口alignment/v8/continuation/paired2500_findings.md。既有6859750第二组继续RUNNING，第一组4k完成；新4k rollout尚未运行。固定阶段全部保留，CPU6861152将在训练终态后汇总，不新增GPU。下文保留历史快照。

最新阶段进展：v8同增强对照已完成总4000步，精确下一次更新恢复（参数/loss差0）及native采样重复检查通过；验证cleanFM0.00303322、augFM0.02378035、memoryMSE0.10376687，相对2k下降5.96%、18.38%、7.90%。第二组独立恢复自己的原始2k checkpoint继续运行，前16步样本/loss/梯度精确复现已通过。总作业6859750仍RUNNING，不能记为两组全部完成；新4k rollout尚未运行。CPU6860932完成11秒，保存独立4k/2k曲线快照；不作不等预算方法排名。报告入口alignment/v8/continuation/control4000_findings.md（根目录路径）。旧正式结果不变，下文保留历史快照。

Actual3000 control validation now completed: cleanFM.00293338,augmentedFM
.02697459,memoryMSE.10671807;2500→3000 decreases4.28%,3.22%,2.33% on the fixed
20-window/10-episode validation. CleanFM is still54.84% above initialC0. No
matching3000 method point or new rollout exists; added-loss benefit is not inferred.
CPU6860408 completed17seconds,8 actual points; continuation/control3000_findings.md.

Actual2500 validation milestone: same augmentation-only control improves relative
to2000 by5.00% cleanFM,4.33% augmentedFM,3.02% monitored memoryMSE; task episode
improvements6/10,7/10,10/10. New raw point and CPU6860155 curves completed; no
new rollout and no matching2500 method point. CleanFM is still61.75% above C0
initialization; do not infer convergence, control recovery or added alignment gain.
Source/curves:continuation/control2500_findings.md. Target4000/cases unchanged.

Actual continuation execution update: first arm observed at least2360/4000;
its first16 new samples/losses/gradient norms reproduce the verified smoke exactly.
CPU entry preflight6859941 completed with exact native renderer/trial/runtime
bindings and noCUDA. A live RUNNING-job gate test actually rejected premature
evaluation before torch import. CPU6860016 is pending afterany6859750 to check
payloads, prefix, sources and budget before any80-case control admission; final
loss report6860017 waits independently. New output namespace:continuation/.
Partial loss report6860032 completed17CPU-seconds, snapshot2339/2000 logged steps,
latest validation still2000; no new validation result or OOD score is claimed.
Entry:continuation/README.md; actual curves:continuation/learning_progress.md.

LATEST ACTUAL JOB:6859750 verified RUNNING on allocatedH100 compute-node,
max11700seconds, each arm restoring its ORIGINAL2000 snapshot toward fixed4000.
This is2000 NEW updates/arm; neither4000 training nor new80-case control is complete.
Plan identity21d03597058ee8e78eb6f8e4660aff66792be1604664eb8aacc19f19223c42be.
Same training recipe/cases; no smoke-weight inheritance. Planned5000 continuation
was NOT RUN: measured warm tails2.1356/2.1702s make its cost forecast16501s exceed
the11700s training cap. Uniform4000 forecast11334s fits; all80 cases remain fixed.
New incremental ceiling17704s (604actual smoke+11700training+5400conditional eval),
still under5h; previous2000-cohort11536s remains separately recorded.

Smoke6859398 scheduler state is TIMEOUT,exit0:0,604s, NOT COMPLETED. Both16-update
components, exact next-update restoration, inference and validation/RNG/mode tests
were written before the nominal deadline. CPU6859672 COMPLETED and verifies
intact2016 payloads, finite tensors/optimizer, all29 source snapshots, initialization,
coverage and matched sampling. These completed components are reused explicitly;
the enclosing timeout is not relabelled or hidden and no GPU repeat was launched.
Evidence/decision:budget_revision_after_smoke.md,
evidence/continuation_smoke_CPU_verification.json,continuation4000_plan.json,
continuation4000_jobs.json. Original5000 plan/report/smoke logs remain preserved.
Earlier snapshots below retain their historical observation times.

LATEST COMPLETED COHORT:2000-step80/80 trials, all40 matched initial-state/input
pairs and80 reused-reference comparisons verified. Augmentation-only clean9/10,
OOD17/30; consistency9/10,19/30. Added-loss gains3 andlosses1; categories
control/consistency:lighting8/9,background5/6,sensor4/4 outof10 each. One-seed
exposed-development signal only, not goal achievement. All10 contact sheets/30
clips completed; four flip sheets AI-inspected, no human review. Report:
completed_findings.md; figure:figures/completed_success_rate.png.
Evaluation6858300 COMPLETED exit0:0,3650 allocated GPU-seconds; total2000-cohort
GPU cost11536s=3.2044h. CPU6858301 and6858573 completed. Old outcomes/checkpoints
and unused140-case heldout protocol remain unchanged.

NEXT ACTUAL JOB:6859398 verified RUNNING on oneH100 compute-node,
max600seconds. Selected matched adequacy plan identity
f2f1dd54bb4314ae00dd87f8394605c5e7f1f25ba54387e82e9709c04dfe442a.
This is only2000→2016 resume smoke per arm, NOT completed training or rollout.
Full own-prefix2000→5000 continuation remains NOT SUBMITTED until actual smoke
restore/native inference/extra-validation RNG checks pass. New incremental cohort
ceiling17700GPU-seconds (4.9167h) is separate from prior11536s; no old budget is
rewritten. No architecture/teacher/LR/loss change. Current decisions/evidence:
evidence/continuation_decision.json,continuation5000_plan.json,continuation_jobs.json.
Earlier snapshots below are retained as history.

Conditional continuation ENTRY only is implemented in continue_adequacy.py and
continue_adequacy.sbatch. No selected continuation plan exists and no new GPU job
has been submitted. Stdlib-only checks passed: absent decision rejected before
torch import; oversized walltime, login-node execution even with a job ID, and
multiple-GPU budget mismatch rejected in mocked allocation fixtures. All26
current frozen sources remain unchanged. Evidence:continuation_runner_CPU_guard.json.
If later selected, each arm restores its OWN locked2000-step optimizer/RNG/data
coverage, first tests2000→2016 in separate outputs, then independently resumes
the ORIGINAL2000 snapshot to5000; smoke weights are not inherited. A future GPU
smoke must test the extra-validation metric repeat, RNG/mode restoration and
exact next update before full admission. These GPU tests are NOT RUN yet.
No teacher/layer/head/LR/loss recipe changes; current80-case evaluation remains
the prerequisite for a scientific continuation decision. Current last count79/80.

Read-only resource feasibility updated while6858300 remains live: coe-gpu
partitionMaxTime16h; relevant coe-gpu/coe-iceQOS and user ece association have no
explicit shorterMaxWall field. Current job account/QOS/H100 allocation verified.
Actual2000-update median times1.43624/1.45157seconds imply11396GPU-seconds
(3.166h) for a hypothetical paired additional3000 updates under the recorded
1.2x+1000s cost rule. No new training selected/submitted and current v8 budget is
unchanged. Any later cohort needs complete current results/audits first and an
explicit separate bounded plan; cost feasibility is not benefit evidence.
Source/effective caps:evidence/conditional_continuation_cost.json.

Completed matched CLEAN phase: both augmentation_only and memory_consistency9/10,
all10 success labels identical, shared failureclean_case009(benchmark9/dataset2).
The CPU audit verified10/10 exact initial-state/input pairs, action shapes,
counter/cache reset and per-chunk RNG rules. Executed first8-action RMS difference
is nonzero but not a demonstrated task benefit. Preserved snapshot:
clean_phase_paired_cases_complete.csv,evidence/clean_phase_complete.json.
Overall summary remains PARTIAL50/80 at this audit; methodOOD is pending in the
same live6858300 job. No checkpoint/recipe/case change, no additional GPU job.

New CPU executed-data evidence: both arms visit all308 train episodes and924/924
episode-thirds;151 episodes have a sampled final10% window.1940 full-future
videoFM updates match executed masks. No missing trajectory-third explanation
is supported; coverage is not mastery. Dataset task numbers map to benchmark
numbers as[4,6,9,2,7,0,8,1,3,5]. All10 task instructions match exactly; no training
input mismatch is established. Raw historical indices remain unchanged, with
explicit canonical columns only in NEW analysis tables. In particular the mug
clean failure is benchmark9/dataset2. Fixed validation still covers only10 of71
eligible episodes at25%/75% times, not final-phase mastery. Evidence:
temporal_coverage_findings.md,task_index_mapping.csv,
matched_validation_by_benchmark_task.csv,evidence/temporal_training_coverage.json.
No GPU or rollout was added for this analysis.

Completed first-arm development milestone: augmentation_only40/40 valid;
memory_consistency has started its40-case cohort in the SAME live6858300 job.
CPU reference comparison verified40/40 exact initial-state and input pairs with
preserved v7 warm_baseline. Augmentation-only clean9/10,OOD17/30,lighting8/10,
background5/10,sensor4/10; old reference10/10,15/30,8/10,4/10,3/10.
All changes: gains plus_case005(task1 sensor) and plus_case007(task2 background),
loss clean_case009(task9). No new old-reference rollout. This is the augmentation
training contrast, NOT evidence of added consistency-loss benefit. OOD gains
6.67pp while clean loses10pp; goal not achieved. Matched v8-v8 results pending.
Fixed first-arm evidence:augmentation_reference_findings.md,
augmentation_reference_pairs_complete.csv,evidence/augmentation_reference_complete.json.
Earlier partial counts below retain their historical observation times.

CPU follow-up6858573 is queued afterok6858301: fixed-step contact sheets from
existing videos only, no rollout/GPU. Rules locked before the consistency arm's
first trial: all v8 gains AND losses plus deterministic common-success/failure
examples per OOD category. Identity136a9f9225281e06132744bb735b40a31cfc6436be3ada2eef0968d034f32f39.
No human review or completed contact-sheet generation is claimed. All26 frozen
control-plan source hashes rechecked unchanged after the documentation updates.

Latest verified phase (2026-11-07): BOTH independent common-C0 arms COMPLETED
2000 optimizer updates in job6857263,7227 allocated H100 GPU-seconds. Exact
next-update restore and native sampling/repeat checks passed for both. Coverage
308 episodes/1987 distinct windows per arm; all2000 sample identities/order match,
with1940 valid native videoFM updates each. Actual alignment coefficients are
0/.1; raw common CLI argument .1 in both protocols is retained without rewriting
history. Every executed update verifies the effective mode-specific coefficient.

Final matched validation control/consistency: cleanFM.003225568/.003292317
(+2.069% method), augmentedFM.029134449/.029145563 (+.038%), memory relativeMSE
.112673426/.095150016 (-15.552%). Memory improves10/10 task episodes, cleanFM
1/10 and augmentedFM6/10. Twenty windows are only10 independent episodes.
No plateau or robustness benefit is established. All0/1000/2000 raw comparisons:
matched_validation_by_task.csv,evidence/matched_validation_complete.json.
Immutable final figures:figures/validation_loss_both2000.png and
figures/training_loss_both2000.png; CPU training summary6857268 completed.

Correctness gate6857264 PASSED and submitted locked80-trial development evaluation
6858300, verified RUNNING on allocated H100 compute-node; CPU summary6858301
waits. Two models x(10clean+30Plus), all10tasks, same exposed v7 development list.
Plan identity17df4ba2060eb30392873227f1b91144d8a606c67f85b4259bd06f5e2caa29a5.
At last review augmentation_only had20/40 valid trials; its complete clean subset
was9/10. The method had not started. This is NOT a completed paired OOD result.
No new training was launched; Theia/S-VAM expansion remains deferred.140 reserved
held-out cases remain unused. Actual pre-control v8 cost7886GPU-seconds; adding
the5400-second evaluation cap totals at most13286, below18000 budget.
Earlier phase snapshots below are preserved as history.

Matched1000 update: both arms now have actual20-window/10-episode validation.
Control vs consistency: cleanFM.00347420/.00356694 (+2.67% method), augmentedFM
.03800539/.03737374 (-1.66%), within-model clean/aug memory relativeMSE
.12142323/.10779598 (-11.22%). Per-task improvement counts: clean2/10,
augmented5/10,memory10/10. This is not a fixed-teacher semantic score and is
not evidence of OOD task success. Keep locked2000/80-trial protocol unchanged.
Full raw comparison:matched_midpoint_by_task.csv,evidence/matched_midpoint.json.
Method1000 checkpoint pinned before rolling replacement; CPU verification6857974
completed. Payload step1000/mode/seed verified; SHA256
a97ebd232532892fb9f1e85c6a95eaaf1e17f4eb31b3d34d9c309e8ae505b621.
CPU paired-curve report6857980 completed17seconds. Immutable figure snapshots:
figures/validation_loss_control2000_method1000.png and companion raw-training plot.
Earlier phase snapshots below are retained as history.

The method's own clean memory changes during optimization, so the memory metric
is a within-model relative clean/augmented discrepancy, not fixed-teacher semantic
accuracy. Its reduction occurs10/10 fixed task episodes; augmented actionFM improves
only5/10 versus matched control and cleanFM only2/10. Twenty windows are two per
episode, not20 independent demonstrations. Source/config and2000-step checkpoint
selection remain locked. Actual OOD/clean rollout results remain unavailable.

Old-reference read-only pairing audit: v7 warm_baseline clean/Plus initial physics
andproprio exactly match30/30 after native ten-step warmup. Gap decomposition:
baseline50pp; teachers36.7pp, composed of10pp clean decline and3.3pp OOD gain.
Smaller gap alone is not goal achievement. Source noise branch acts onagentview,
but4/10 sensor cases have different raw wrist hashes acrosspackages; magnitude
andreason remain unestablished. No interface/normalization/policy source changed.
Evidence:v7_cross_suite_initial_pairing.json,v7_gap_decomposition.json; details:
previous_video_findings.md.

Latest phase: augmentation_only COMPLETED2000, exact next-update restore0 and
actual4-step sampling/repeat checks passed. Final cleanFM.00322557,augFM.02913445,
monitored memoryMSE.11267343. Coverage308episodes/1987windows. Per-arm timer3433s
excludes shared Slurm setup; full allocated cost awaits job completion.
Memory_consistency is actually training, fresh common C0/native parity0 verified.
Both initial metadata/digests match; its first10 updates reproduce its independent
smoke exactly. No inheritance from the trained control. Main cohort/evaluation
remains incomplete, with0new closed-loop trials. Updated curves:training_report.md.

Latest completed milestone: augmentation-only1000-step validation and immutable
checkpoint CPU verification passed. CleanFM.00189449→.00347420 (+83.4%);
augmentedFM.0770674→.0380054 (-50.7%); monitored memoryMSE.132325→.121423.
Per fixed episode/task: cleanFM worsens10/10,augmentedFM improves9/10. These are
proxy metrics, not success rates. Actual training passed1240/2000 first-arm
updates; all308 eligible train episodes have now been covered. Method arm not
started yet. Training6857263 is live; completed conditional rollout count remains0.
Latest curve:figures/validation_loss.png; entry:training_report.md.
Earlier snapshots below are preserved as history.

Implementation prepared; CPU checks pending.64-update paired GPU smoke planned,
not submitted or completed. No v8 OOD/clean rollout result and no larger pilot.
Theia/S-VAM old checkpoints and all v3-v7 results remain preserved.

Update: four CPU checks passed (local RNG, deterministic nonmutating RGB-only
augmentation, exact relative-MSE gradients/target stop-gradient, identity loss0).
Plan/source identity locked:fa6465c96e21b08b8f608d6374b6a20276de3203b53bb4093ebeded1794731d3.
GPU smoke6857134 submitted,64 updates/arm,oneH100,max1800GPU-seconds,no rollouts.
Submission is not completion. The first restricted submission exited1 and the
authoritative queue was empty before the successful submission; no duplicate job.
Actual job/model states take precedence over the initial planned snapshot above.
Slurm6857134 verified RUNNING on compute-node (accountece,coe-gpu,H100).
No completed update or rollout score is inferred from that live allocation.

Completed update:6857134 finished both64-update arms,589 allocated GPU-seconds.
Both pass exact native initialization parity, future initial-noise equality,
stop-gradient/action-memory gradient checks, exact next-update restoration and
actual4-step sampling. Final clean validationFM: augmentation_only.00192060,
memory_consistency.00193475; augmentedFM:.0762486/.0761447; memory relativeMSE:
.132291/.132203. These tiny smoke changes are not evidence of control benefit.
Raw/summary:evidence/smoke_summary.json. Median updates1.438/1.456seconds.

Gradient diagnostic6857217 submitted afterok smoke: fixed validation windows
0,40,84,126 (tasks0/3/6/9), common C0, no optimizer, no rollout, max900GPU-seconds.
It checks auxiliary/main gradient norms and cosine by videoLoRA, memorybridge,
nativeactionLoRA. A H17 ratio alone must not set parameter-level loss weight.
The2000-update paired pilot remains planned, not submitted pending this evidence.

CPU reservation6857155 completed:140 future evaluation cases locked,20clean and
120OOD;116OOD use variant names absent from known historical protocols,4reuse
exposed lighting variants at new initialization indices7/8. No policy executed.
Identity5f75a69ae1507c03add28307b322123534300bbed696cb0ddb013f45bd234b4f.
Source/state/BDDL hashes retained, selection independent of success outcomes.
CPU entry imports6857191 passed. No v3 final or new held-out score was viewed.

Gradient6857217 COMPLETED,70 allocated GPU-seconds,4/4 fixed windows,0 updates.
At weight.1 representation auxiliary/main gradient norm ratio ranges4.41%-70.65%,
median11.72%; first-sampleH17 activation ratio.2% is not parameter update strength.
Native actionLoRA gets no direct auxiliary gradient, as intended. Keep the preset
weight.1, no sweep or other change. Raw groups:gradient_by_group.csv; decision:
evidence/pilot_weight_and_budget_decision.json.

CPU gate6857246 passed. Independent matched2000-update job6857263 was verified
RUNNING on compute-node, starting both arms fromC0, not smoke weights.
Max10800 GPU-seconds; measured estimate7944seconds. Fixed40 old-development cases
permodel locked before v8 rollout outcomes. CPU gate6857264 waits afterany:
completed training/restore/sampling only admits80 trials, evaluation cap tightened
to5400GPU-seconds. Reserved140 held-out cases are NOT used. CPU loss report6857268
also waits afterany and preserves partial results. Cumulative v8 worstcase:
589+70+10800+5400=16859GPU-seconds (<5hours). No v8 clean/OOD success rate yet.

Pilot prefix check: augmentation_only has actual committed updates (at least10).
Its first10 updates exactly reproduce all11 selected loss/sample/gradient fields
from the independent smoke; full initialization metadata is identical. Evidence:
evidence/pilot_prefix_reproduction.json. This supports common-C0/deterministic
startup, not robustness. All live training source hashes still match the locked
pilot plan. No job was restarted because its initial loading took several minutes.

Reference reuse preflight verified all40 preserved v7 baseline trials, checkpoint
hash, reset/seed metadata and exact case-list equality;0 new rollouts. Future CPU
summary compares v8-v8 consistency separately from v7-v8 augmentation and compute
changes. Files:compare_reference.py,evidence/reference_preflight.json. New paired
outcomes remain unavailable until the conditional development evaluation runs.

Wall-clock probe: at least110/2000 actual augmentation-only updates observed;
37 updates in61.13seconds between fixed probes gives1.65seconds/update including
outer data loading, versus~1.46seconds logged inside update. This remains
consistent with the bounded pilot estimate; it is not a completion guarantee.
Evidence:evidence/pilot_wallclock_probes.jsonl. The same Slurm handle6857263
was verified RUNNING; no duplicate training or baseline rollout was submitted.

First scheduled shared checkpoint is present/readable (98,339,789bytes); its
physical shared path/hash is recorded in evidence/first_shared_pilot_checkpoint.json.
At the302-update coverage snapshot,287/308 eligible training episodes and302
different windows had been used; every logged episode belongs to the frozen train
split. This is partial coverage, not all308 already completed. The second arm
has not yet started. Latest verified status reached at least340/2000 first-arm
updates. Fixed1000-step validation and closed-loop outcomes remain pending.

CPU video review6857400 completed (28CPU-seconds,0newrollouts/GPU). All v7 flipped
cases and deterministic common-background success/failure were extracted into
12 video contact sheets; AI visual inspection, no human-review claim. Findings:
previous_video_findings.md. The stove-background example performs its first stage
but fails later; this is not proof of a particular perception/representation cause.

Official source audit confirms Sensor Noise affects agentview_image using motion/
Gaussian/zoom blur,fog,glass blur, not additive Gaussian noise. V7 dev counts:
1Gaussian blur,3zoom blur,5fog,1glass blur. Its one sensor gain is the task1 zoom
blur case. V8 uses independent additive noise/photometric changes in both views,
so this is generic augmentation, not exact coverage of that benchmark operation
family/camera scope. No current training/evaluation source was changed. Finish
the locked comparison before deciding on a separate matched corruption recipe.
Evidence:sensor_coverage_audit.json and v7_sensor_success_by_type.csv.

Midpoint details:evidence/first_midpoint_validation.json and
midpoint_validation_by_task.csv. Twenty windows belong to10 fixed independent
validation episodes (two correlated windows each), not20 independent demos.
The1000-step checkpoint was hard-linked before rolling replacement; local CPU
verification exited143 without a reason, preserved in midpoint_local_verification_exit.json.
Allocated CPU job6857491 completed payload step/mode/seed verification in61seconds,
hash83d272f02bff5f310a0ea8866ce15011f021b328d9c4425d475eae8188e31113.
Final2000 remains the locked rollout checkpoint; the midpoint is diagnostic only.
CPU partial curve report6857475 completed13seconds. No current policy source,
loss weight, teacher, LR,augmentation or evaluation case was changed.

Reserved-state CPU check6857547 completed25seconds: all40 raw states (20 per
environment package across10tasks) are finite and have no exact numeric match to
the task's recorded prior initialization indices or its other reserved index.
This proves raw-state novelty against those evaluated indices only, not exclusion
from C0/pretraining demonstrations or post-warmup simulator independence. No heldout
policy ran and no reserved protocol changed. Evidence:reserved_state_numeric_audit.json.

The midpoint preservation helper now also requires the rolling file mtime after
the validation marker before creating a new lock, avoiding a marker-before-save
race. Existing independently verified1000 payload is unchanged; no policy source
or current training arithmetic was modified.

Completion evidence:evidence/first_arm_completed.json; initialization pair:
evidence/full_data_initialization_pair.json; method startup reproduction:
evidence/method_prefix_reproduction.json. Late1000→2000 control validation changes:
cleanFM-7.16%,augmentedFM-23.34%,monitored memoryMSE-7.21%. CleanFM remains above
initial C0; these curves establish neither a plateau nor successful control.
CPU partial curve update6857762 submitted; final CPU6857268 still waits for both.
