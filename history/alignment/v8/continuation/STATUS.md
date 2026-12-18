# Continuation pipeline status

最新完整结果：v8两组4000步与80/80新开发rollout全部完成。4k对照clean10/10、OOD15/30；一致性clean10/10、OOD16/30，仅2收益1退化；方法自身2k→4k OOD19→16，未见续训净改善。40/40模型间起点及80/80跨阶段配对通过，29次策略失败均为真实520上限，无基础设施错误/重跑。CPU6862107完成9秒、6862398完成14秒，英文图已生成。增量实际13969 GPU秒/3.8803h；v8两阶段累计25505秒/7.0847h，旧费用不重置。报告alignment/v8/continuation/completed_findings.md。目标未达；下一项仅为alignment/v9的扰动覆盖配对试验，CPU原语已实现并通过真实运行的合成输入不变性检查；真实训练图像检查、GPU smoke/训练/评测均未运行。旧v3/v4/v5与2k结果保留。以下为历史快照。

Live evaluation observation:6862106 is verifiedRUNNING; native evaluator has recorded8/80 completed trials. Whole-cohort CPU pairing audit and success-rate summary remain pending. First preorderedclean_case000 has exact initial physics/inputs versus old2000 and reset/all-chunk seed checks passed; scope is one case, not all80. Source42 hashes and current YAML plan fields verified.

最新完整训练阶段：两组总4000步均完成，Slurm6859750 COMPLETED/0:0，实际9832 GPU秒。CPU6860016完成80秒并核验有限checkpoint/optimizer、33训练源码快照、共同初始化、精确16步前缀、相同采样与308训练episodes/3926不同windows，无验证泄漏；两模型精确恢复和native采样检查通过。全部7阶段/模型匹配验证与14点曲线已完成。4000点method相对control：cleanFM+0.066%、augFM-3.19%、memoryMSE-16.04%，不是控制收益证明。固定80条新开发评测6862106已实际RUNNING；CPU6862107等待其终态，新成功率尚无。报告alignment/v8/continuation/training4000_findings.md。140预留案例未运行，旧结果不变；以下为历史快照。

最新同预算3500验证：consistency相对control，clean动作FM+1.20%（2/10任务更低），增强动作FM-4.11%（9/10更低），memoryMSE-15.18%（10/10更低）。固定20窗口/10独立验证episodes身份/顺序配对，离线证据仍混合；各自student目标不等于公共冻结语义教师，未据此选择checkpoint或宣称控制收益。CPU6861825完成15秒，13个实际验证点和独立快照已保存。入口alignment/v8/continuation/paired3500_findings.md；第一组4k完成，第二组仍RUNNING向4k推进，新4k rollout尚未运行。以下历史快照保持原样。

最新同预算3000验证：control vs consistency的cleanFM0.00293338 vs0.00294021（+0.23%，3/10任务较低），augFM0.02697459 vs0.02672122（-0.94%，7/10较低），memoryMSE0.10671807 vs0.09028210（-15.40%，10/10较低）。固定20窗口/10独立验证episodes逐项身份和顺序匹配；动作验证差异仍小且混合，不是控制收益证明。CPU6861520完成19秒，12个实际验证点与独立图已保存。报告alignment/v8/continuation/paired3000_findings.md；第二组仍RUNNING向4000推进，暂无新4k rollout。以下为历史快照。

最新同预算验证：两组2500点均已实测并逐窗口身份/顺序配对。同增强对照 vs memory一致性：cleanFM0.00306442 vs0.00303028（-1.11%），augFM0.02787251 vs0.02827410（+1.44%），memoryMSE0.10926682 vs0.09218572（-15.63%，10/10任务较低）。离线指标混合，不能推断控制收益；每组memory参照为自身clean student，并非公共冻结语义教师。CPU6861204完成17秒，保存独立曲线；分析入口alignment/v8/continuation/paired2500_findings.md。既有6859750第二组继续RUNNING，第一组4k完成；新4k rollout尚未运行。固定阶段全部保留，CPU6861152将在训练终态后汇总，不新增GPU。下文保留历史快照。

最新阶段进展：v8同增强对照已完成总4000步，精确下一次更新恢复（参数/loss差0）及native采样重复检查通过；验证cleanFM0.00303322、augFM0.02378035、memoryMSE0.10376687，相对2k下降5.96%、18.38%、7.90%。第二组独立恢复自己的原始2k checkpoint继续运行，前16步样本/loss/梯度精确复现已通过。总作业6859750仍RUNNING，不能记为两组全部完成；新4k rollout尚未运行。CPU6860932完成11秒，保存独立4k/2k曲线快照；不作不等预算方法排名。报告入口alignment/v8/continuation/control4000_findings.md（根目录路径）。旧正式结果不变，下文保留历史快照。

CPU follow-up completed: clean_validation_drift_findings.md and companion CSV retain all10 tasks with explicit audited dataset/benchmark mapping. CleanFM at3500 exceeds initialC0 in10/10 task episodes; benchmark9 contributes45.36% of the signed initial-to3500 increase and86.42% of the signed3000-to3500 rebound. This is2 windows/task, not a closed-loop diagnosis or causal result. No new teacher, training, or rollout launched. Existing6859750 remains verifiedRUNNING;4000 endpoint and80 cases unchanged.

最新核对：3500对照验证cleanFM0.00311083（较3000反弹6.05%），augFM0.02508459、memoryMSE0.10553204继续下降。CPU6860625已完成14秒，独立曲线快照已保存。5k随机头与clean完成为0/4；Theia最新warm-start仅2k，S-VAM新头仅64步。两分支暂不延训。完整核对入口：alignment/v8/continuation/status_review_20261107.md（根目录路径）。当前4k续训仍运行，暂无新rollout成功率；下文保留历史快照。

New3000 control validation completed: cleanFM.00293338,augmentedFM.02697459,
memoryMSE.10671807. Relative2500→3000 reductions4.28%,3.22%,2.33%; improved
task episodes7/10,8/10,10/10. CleanFM remains54.84% above initialC0. Method
matching3000 is not yet run and no new success rate exists. CPU6860408 completed
17seconds with8 measured points and snapshot3046/2000 logged steps. Sources:
control3000_findings.md,evidence/control3000_validation.json; independent figure:
figures/validation_loss_controlval3000_methodval2000.png. Target4000 unchanged.

New actual milestone: augmentation-only2500 validation completed on the same20
windows/10 episodes.2000→2500 cleanFM.00322557→.00306442(-5.00%), augmentedFM
.02913445→.02787251(-4.33%), monitored memoryMSE.11267343→.10926682(-3.02%).
Improved task episodes6/10,7/10,10/10. CleanFM remains61.75% above initialC0;
this is late offline improvement, not convergence or control recovery. Method
matching2500 is not yet run, so no unequal-budget ranking is made.
CPU curve refresh6860155 completed11seconds, seven actual measured points total.
Details:control2500_findings.md,evidence/control2500_validation.json. Immutable
curve:figures/validation_loss_controlval2500_methodval2000.png. No new rollout.

Training6859750: RUNNING, target4000 per arm; not complete. The first arm has
actual updates beyond2000 and its first16 samples/loss/gradient fields reproduce
the verified recovery smoke exactly. Second arm starts independently afterward.

CPU import preflight6859941: COMPLETED/PASSED, no CUDA initialization. Actual
RUNNING-job gate test: PASSED, no premature evaluation protocol or GPU submission.

CPU gate6860016 and final loss report6860017: PENDING dependency afterany6859750.
Partial loss report6860032: COMPLETED,17 CPU-seconds. Actual log snapshot2339/2000,
latest validation2000 for both; six inherited real validation measurements, no
new validation point or imputation. Curves:learning_progress.md. Independent
snapshot:figures/training_loss_control2339_method2000.png. New4000 policy
rollout: NOT SUBMITTED/NOT RUN. No new success rate exists.

The old2000-stage80 valid outcomes remain clean9/10 per arm,OOD17/30 versus19/30.
They are not4000 results and do not prove the project goal. No heldout case is run.

Current resource ceiling:604 actual recovery GPU-seconds+11700 training cap+
5400 conditional evaluation cap=17704; actual old2000 cohort11536 remains separate.
Sources/roles:README.md,evidence/pipeline_jobs.json. Missing/failed results remain
unavailable and are not replaced with policy-failure zeros.
