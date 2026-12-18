# v26 当前状态 · 已退出研究主线

2026-11-11 按用户要求撤下针对评测扰动设计的训练路线。本版本相关策略权重已删除。v14 的光度增强对照权重作为历史参考保留。v28 和 v31 原为只读诊断，无新增策略权重。历史结果、日志、录像和冻结源码快照保留用于审计。

[清理范围与实际执行记录](/path/to/Conv_AI/alignment/cleanup_20261111/README.md) · [当前视觉编码器对齐入口](/path/to/Conv_AI/alignment/VISUAL_ENCODER_ALIGNMENT.md)

以下保留旧状态快照。

---

UTC 2026-11-11T04:17:12.972994+00:00：v26协方差固定5000已实际完成并通过CPU6945764终审（7770GPU秒），336参数/optimizer/RNG恢复与native动作重复通过；全部5000输入CPU6948525匹配三对照，三张终点图已实际AI查看。40开发GPU6948533–6948536与142窗口GPU6948538正RUNNING，暂无新成功率；全40抽帧与九设置汇总等待严格结果。8个已完成设置320条只读核对/图查看已完成，均未超过Aug的24/30。旧正式/预留不动，整体目标active未达。 [真实5000训练](/path/to/Conv_AI/alignment/v26/training5000_findings.md)。以下保留历史记录。

UTC 2026-11-11T03:46:38.274804+00:00：v26协方差6945763确认RUNNING（4121/5000）；3500步CPU6947842与两图AI查看完成，clean能量已先降后回升至初始附近。新增固定7端点只读补查GPU6947801/CPU6947802完整终审（714GPU秒、零训练/rollout）：2500协方差能量高于Uniform5.83%，不支持以早期能量下降为由新增“防坍缩”训练。原计划5000→40开发/142验证保持，暂无Cov新成功率。v25三个DANN设置均负，旧结果与预留不动，整体目标active未达。 [匹配诊断结果](/path/to/Conv_AI/alignment/v26/energy_audit1/completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T03:22:20.759990+00:00：v25逆衰减完整完成5000训练、恢复、40开发、142验证、图表与全40固定抽帧AI查看，得到负结果：clean9/10、OOD23/30，匹配Aug9/10、24/30，Uniform10/10、23/30。相对固定DANN仅OOD+1但clean−1，不扩seed/续训该分支；11710 GPU秒含完整验证，旧参考不重计。独立v26协方差6945763仍RUNNING（3154/5000步），其新闭环尚未运行。整体目标active未达，旧正式与140预留不动。 [完整负结果](/path/to/Conv_AI/alignment/v25/decay1x/completed_findings.md)。以下保留历史状态。

UTC 2026-11-11T02:58:32.889477+00:00：v25逆衰减已实际完成5000及CPU6944190恢复终审（7785GPU秒）；全部5000输入匹配三对照的CPU6947030通过，三张完整loss图已AI查看。固定40开发GPU6946962–6946965与142窗口GPU6946975正RUNNING，成功率尚未产生。v26协方差6945763仍RUNNING（2209/5000步）；2000步CPU6947070与两图AI查看完成，背景FM较Aug低10.45%、较Uniform低0.121%，不是控制收益。整体目标未达，旧正式／140预留不动。

UTC 2026-11-11T02:35:13.139651+00:00：v25衰减4470/5000、v26协方差1274/5000均由Slurm确认RUNNING。本轮真实1000步CPU分析6946454与两图AI查看完成；协方差背景action FM比同1000步Aug低4.94%、比Uniform高0.24%，其余公共指标也未见明显优于Uniform。不是成功率，未据此改训练/挑checkpoint。完整5000→严格恢复→40开发/142验证队列不变，暂无两方法新闭环成绩，目标仍active未达。

# Current v26 status

当前UTC 2026-11-11T02:27:51.384204+00:00：两项独立C0训练均RUNNING，v25衰减6944189实际4173/5000步，v26协方差6945763实际989/5000步。协方差完整142窗口／71episode验证已完成CPU6946239资格检查，图表／全40录像契约CPU6946286也已通过；实际GPU补测、闭环与图表仍待固定5000训练终审后执行，不能算完成。后续依赖已接入。暂无两方法新成功率，既有固定DANN22/30仍低于增强24/30和Uniform23/30，整体目标未达，旧正式／140预留不动。

CPU math6945392 and actual H100 zero16/positive16 GPU6945480/CPU6945481 completed (454 GPU seconds);336-parameter/optimizer/RNG/native-action parity and restoration passed. Full6945763 remains an independent fresh-C0 run, not smoke continuation. Native40 revision2 CPU6945811 passed; dispatch6945860 remains dependency queued. All earlier CPU failures and old sources retained.

Full142 common-metric contract CPU6946239 completed43s;313 common scalar fixture comparisons exact and injected common-field mismatch detected. Five covariance-specific aggregates are explicitly excluded as unmeasured in142 endpoint. CPU dispatch6946319 waits for full admission6945764. CPU reporting contract6946286 completed8s; finalcurves6946320 and video dispatcher6946321 queued. No actual new plots/video reviews are yet claimed.

Training308 episodes/1987 windows;71 episode-disjoint validation episodes. Current coverage and measured validation steps: evidence/current_state.json. Original native action/future tokens and all old checkpoints/protocols/hashes remain unchanged. New fixed5000 evaluation is adaptive exposed development, not final/unseen evaluation. Goal remains active/unachieved.
