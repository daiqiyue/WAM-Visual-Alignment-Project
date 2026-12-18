# v25 当前状态 · 已退出研究主线

2026-11-11 按用户要求撤下针对评测扰动设计的训练路线。本版本相关策略权重已删除。v14 的光度增强对照权重作为历史参考保留。v28 和 v31 原为只读诊断，无新增策略权重。历史结果、日志、录像和冻结源码快照保留用于审计。

[清理范围与实际执行记录](/path/to/Conv_AI/alignment/cleanup_20261111/README.md) · [当前视觉编码器对齐入口](/path/to/Conv_AI/alignment/VISUAL_ENCODER_ALIGNMENT.md)

以下保留旧状态快照。

---

UTC 2026-11-11T03:22:20.759990+00:00：v25逆衰减完整完成5000训练、恢复、40开发、142验证、图表与全40固定抽帧AI查看，得到负结果：clean9/10、OOD23/30，匹配Aug9/10、24/30，Uniform10/10、23/30。相对固定DANN仅OOD+1但clean−1，不扩seed/续训该分支；11710 GPU秒含完整验证，旧参考不重计。独立v26协方差6945763仍RUNNING（3154/5000步），其新闭环尚未运行。整体目标active未达，旧正式与140预留不动。 [完整负结果](/path/to/Conv_AI/alignment/v25/decay1x/completed_findings.md)。以下保留历史状态。

UTC 2026-11-11T02:58:32.889477+00:00：v25逆衰减已实际完成5000及CPU6944190恢复终审（7785GPU秒）；全部5000输入匹配三对照的CPU6947030通过，三张完整loss图已AI查看。固定40开发GPU6946962–6946965与142窗口GPU6946975正RUNNING，成功率尚未产生。v26协方差6945763仍RUNNING（2209/5000步）；2000步CPU6947070与两图AI查看完成，背景FM较Aug低10.45%、较Uniform低0.121%，不是控制收益。整体目标未达，旧正式／140预留不动。

当前UTC 2026-11-11T02:27:51.384204+00:00：两项独立C0训练均RUNNING，v25衰减6944189实际4173/5000步，v26协方差6945763实际989/5000步。协方差完整142窗口／71episode验证已完成CPU6946239资格检查，图表／全40录像契约CPU6946286也已通过；实际GPU补测、闭环与图表仍待固定5000训练终审后执行，不能算完成。后续依赖已接入。暂无两方法新成功率，既有固定DANN22/30仍低于增强24/30和Uniform23/30，整体目标未达，旧正式／140预留不动。

更新UTC 2026-11-11T01:28:07.387847+00:00：衰减主训练6944189确认RUNNING，实际1774/5000步，暂无新成功率；后续严格恢复、40开发、142验证及曲线／全案例录像任务仍接入。七设置×40案例CPU汇总及图AI审阅完成。新增只读池化诊断GPU6944863／CPU6944864已完整终审（345 GPU秒），40对／320逐层相关记录均无负组间总交叉项，不支持以时间／视角抵消为由改池化接口；不另开该猜测的训练，不把已做过的v12–v15读出对齐重新命名重跑。[诊断结论](/path/to/Conv_AI/alignment/v25/pooling_audit1/completed_findings.md)。原有OOD收益目标仍未达到。以下为历史状态。

更新UTC 2026-11-11T01:22:15.247031+00:00：衰减方案6944189仍RUNNING，实际1533/5000步。前1000步13个逐步字段及1000步验证21个共同标量与父方案完全一致；这不是额外的全342参数1000步恢复证明。七个同数据设置×全40案例的CPU汇总6944756完成、图已实际AI查看；共同失败仅对该表为019/022/028/029，DANN0.3已解决旧共同暗光027。新只读池化诊断6944863为RUNNING，CPU6944864等待／未终审；零训练更新、零rollout，不自动开新方法。[汇总](/path/to/Conv_AI/alignment/v25/cross_method_review/evidence/report.md)。以下保留有时间戳的历史状态。

# Current v25 status

Checked UTC: 2026-11-11T01:04:02.912835+00:00. Overall OOD improvement goal ACTIVE and unachieved.

Both fixed1x/3x models completed5000, strict342/two-optimizer/RNG/next-update restoration,40 native development cases each, and142 windows/71 independent validation episodes. Both clean10/10 and OOD22/30, versus matched Aug9/10,24/30 and Uniform10/10,23/30. Zero infrastructure errors,8 true policy failures per DANN setting. Both fail the preregistered replication-priority rule; no new multi-seed expansion for them.

Coefficient3x relative1x gains plus_case013/027 and loses005/025, net0. Complete142-window clean/background/optical/video FM all exceed Uniform for both settings. Earlier20-window advantages did not all generalize. Sparse all40 four-model image sheets actually AI-reviewed; receipt in strength3x/analysis/evidence/actual_AI_reviews_6944244.json. Human reviews0, full playback0.

New inverse-decay schedule passed actual early16/late-schedule16 qualification573 GPU seconds, plus exact early16 full-state comparison. It has NOW started independent-C0 full5000, H1006944189 RUNNING with 793 logged updates. Same classifier/task/data/action head/LRs; only GRL feature schedule changes. Full admission6944190, native40 dispatch6944197, primary1x pair6944198, full142 dispatch6944203, final-curves6944543 and video dispatch6944544 are connected, not completed. No new decay success rate.

The old3x CPU video dispatcher6941035 failed on a controller-expired completed dependency. Verified completed reports and submitted the unchanged CPU analysis as6944244; completed277 seconds. No policy rerun, altered model or lost result.

Completed fixed1x/3x GPU cohorts:11483+11861=23344 seconds, excluding reused controls and previous data generation. New decay qualification573 seconds is separate; active full allocation is incomplete. User removed GPU-hour soft cap; actualSlurm and hard filesystem quotas still apply. All bulk data/evidence/checkpoints remain shared, code personal.

Entry: fixed_coefficient_findings.md, evidence/current_state.json, decay1x/STATUS.md. Old documents archived under document_history/20261111T010402Z; old state JSON archived in evidence/state_history. All old v3/v4/checkpoint/protocol/hash evidence retained; no reserved140 or v3final evaluation.
