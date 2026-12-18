更新UTC 2026-11-11T01:28:07.387847+00:00：衰减主训练6944189确认RUNNING，实际1774/5000步，暂无新成功率；后续严格恢复、40开发、142验证及曲线／全案例录像任务仍接入。七设置×40案例CPU汇总及图AI审阅完成。新增只读池化诊断GPU6944863／CPU6944864已完整终审（345 GPU秒），40对／320逐层相关记录均无负组间总交叉项，不支持以时间／视角抵消为由改池化接口；不另开该猜测的训练，不把已做过的v12–v15读出对齐重新命名重跑。[诊断结论](/path/to/Conv_AI/alignment/v25/pooling_audit1/completed_findings.md)。原有OOD收益目标仍未达到。以下为历史状态。

更新UTC 2026-11-11T01:22:15.247031+00:00：衰减方案6944189仍RUNNING，实际1533/5000步。前1000步13个逐步字段及1000步验证21个共同标量与父方案完全一致；这不是额外的全342参数1000步恢复证明。七个同数据设置×全40案例的CPU汇总6944756完成、图已实际AI查看；共同失败仅对该表为019/022/028/029，DANN0.3已解决旧共同暗光027。新只读池化诊断6944863为RUNNING，CPU6944864等待／未终审；零训练更新、零rollout，不自动开新方法。[汇总](/path/to/Conv_AI/alignment/v25/cross_method_review/evidence/report.md)。以下保留有时间戳的历史状态。

# Current inverse-decay status

CheckedUTC 2026-11-11T01:04:02.912835+00:00. Actual freshC0 full5000 GPU6944189 RUNNING,793 logged retained updates; not complete. It was admitted by immutable conditional decisionCPU6943788 only after both fixed1x/3x complete40 reports failed replication priority. New success rate unavailable.

Actual early16+late-schedule16 GPU6943289 completed573s/CPU6943290 passed; early16 all342 params/twooptim/RNG exact to parent admittedCPU6943526. Late16 usesC0/data1–16 withscheduled2501–2516 coefficients, not a2500-trained model. Combined-zero qualification reused explicitly from6940678/6940679. Native40 contractCPU6943502,142 validationcontractCPU6943637 passed.

Active full admission6944190, native40 dispatch6944197, primary1x pair dispatch6944198, full142 dispatch6944203, final curves6944543, all40-video dispatch6944544. These are dependency-connected, NOT completed. No other teacher, head, LR, data or execution change.

Original failed/unexecuted provenance arm6943454 preserved; executed decision_revision1 keeps immutable eligibility separate from mutable execution receipt. Old fixed models and results unchanged. No final/reserved or multiseed experiment. No GPU-hour soft cap; actualSlurm/hard quotas apply. Overall goal remains active.
