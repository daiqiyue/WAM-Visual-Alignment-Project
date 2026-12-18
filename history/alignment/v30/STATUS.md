# v30 当前状态 · 已退出研究主线

2026-11-11 按用户要求撤下针对评测扰动设计的训练路线。本版本相关策略权重已删除。v14 的光度增强对照权重作为历史参考保留。v28 和 v31 原为只读诊断，无新增策略权重。历史结果、日志、录像和冻结源码快照保留用于审计。

[清理范围与实际执行记录](/path/to/Conv_AI/alignment/cleanup_20261111/README.md) · [当前视觉编码器对齐入口](/path/to/Conv_AI/alignment/VISUAL_ENCODER_ALIGNMENT.md)

以下保留旧状态快照。

---

UTC 2026-11-11T16:01:16.004713+00:00：v30固定5000／40新增开发／142验证及全部40案例四模型稀疏抽帧AI审阅完成；clean10/10、OOD22/30，弱于增强24/30和Memory23/30，主比较1获益3损失。0人类审阅／完整播放，全部8批逐案例回执与哈希保留；不扩展v30。累计13472 GPU秒。下一项只补当前采样动作目标的训练窗梯度强度／方向诊断，未开始新训练。旧正式3278／140预留不动，目标active未达。入口：[v30完成报告](/path/to/Conv_AI/alignment/v30/completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T15:48:48.677282+00:00：v30全部40新增开发rollout CPU6959605/48秒终审完成，clean10/10、OOD22/30（光照9/10、背景6/10、传感器7/10），弱于匹配增强24/30和Memory23/30；相对v29仅025获益1例。主比较1获益3损失净−2，净正任务0，扩展筛选未通过。全部40起点/四分片336恢复通过，8策略失败保留，基础设施错误0；CPU6959617状态COMPLETED、全部录像AI审阅未完，不续训/多seed/改参。累计13472 GPU秒含142验证；报告格式失败最小复现保留并修正，无模型/结果影响。旧正式3278/140预留不动，目标active未达。入口：[闭环结果](/path/to/Conv_AI/alignment/v30/control_completed_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:39:01.041435+00:00：v30独立142窗口/71episode验证GPU6959611完成594秒、CPU6959612完成34秒终审，原20共同313标量精确一致，0新增训练/rollout。BG动作FM比增强低3.00%，比Memory高2.36%；clean比Memory高2.55%，没有一致离线优势；新增16项采样聚合在142明确未测。闭环未终审进度39/40、分片[10, 10, 10, 9]，新成功率为空。固定CPU6959605与录像6959617继续，不改参/重跑，目标active未达。入口：[142完成报告](/path/to/Conv_AI/alignment/v30/validation142_completed_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:35:33.088628+00:00：verified wait。固定40评测按真实status已记录30/40条，分片[9, 10, 6, 5]；这些是未终审进度，不是有效成功率。原metadata glob不遍历clean/plus共享asset别名，先前0只代表该文件遍历计数；旧回执保留，已改为status.completed_trials与解析别名，未改策略/评测代码。CPU6959605/6959612及录像6959617仍须实际终审，目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:32:09.773976+00:00：verified wait。已完成5000训练/终审保持；固定40 GPU6959601–04与142 GPU6959611仍由实际sacct核对，分片已保存metadata数[0, 0, 0, 0]，只作为未终审进度，不是成功率。CPU6959605/6959612及录像6959617仍需实际终审；不重复提交或重启，新成功率为空，目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:30:04.272384+00:00：v30实际5000更新完成，原GPU6957373/9235秒与CPU6957374/19秒终审通过，336参数/optimizer/RNG/下一步精确恢复，训练后native采样前向逐位一致。全5000数据与三个对照精确匹配308episodes/1987窗口，R1 CPU6957479/51秒完成3图实际AI查看；终点BG/光学FM比增强低4.46%/0.60%，比Memory高0.26%/3.42%，仍无一致优势。固定40 GPU6959601–04和142 GPU6959611实际RUNNING，新成功率为空；全部40视频CPU6959617等终审。没有重启/续训/改参，目标active未达，正式3278不重跑/预留140未运行。入口：[训练完成与曲线](/path/to/Conv_AI/alignment/v30/training_completed_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:23:59.089166+00:00：verified wait。原GPU6957373实际RUNNING、日志5000/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:22:47.536364+00:00：verified wait。原GPU6957373实际RUNNING、日志4982/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:21:50.924666+00:00：verified wait。原GPU6957373实际RUNNING、日志4950/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:20:30.952704+00:00：verified wait。原GPU6957373实际RUNNING、日志4904/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:19:23.038892+00:00：verified wait。原GPU6957373实际RUNNING、日志4866/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:18:28.146579+00:00：verified wait。原GPU6957373实际RUNNING、日志4834/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:17:33.445797+00:00：verified wait。原GPU6957373实际RUNNING、日志4805/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:16:37.601245+00:00：verified wait。原GPU6957373实际RUNNING、日志4774/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:15:44.421800+00:00：verified wait。原GPU6957373实际RUNNING、日志4743/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:15:22.359161+00:00：verified wait。原GPU6957373实际RUNNING、日志4731/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:14:28.517616+00:00：verified wait。原GPU6957373实际RUNNING、日志4700/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:14:13.351326+00:00：verified wait。原GPU6957373实际RUNNING、日志4692/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:13:04.889075+00:00：verified wait。原GPU6957373实际RUNNING、日志4653/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:12:50.120548+00:00：verified wait。原GPU6957373实际RUNNING、日志4645/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:11:51.141900+00:00：verified wait。原GPU6957373实际RUNNING、日志4611/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:11:30.671315+00:00：verified wait。原GPU6957373实际RUNNING、日志4599/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:10:33.440478+00:00：verified wait。原GPU6957373实际RUNNING、日志4567/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:10:17.546984+00:00：verified wait。原GPU6957373实际RUNNING、日志4557/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:09:20.932676+00:00：verified wait。原GPU6957373实际RUNNING、日志4525/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:09:06.985272+00:00：verified wait。原GPU6957373实际RUNNING、日志4517/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:08:09.771772+00:00：verified wait。原GPU6957373实际RUNNING、日志4484/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:07:54.143526+00:00：verified wait。原GPU6957373实际RUNNING、日志4475/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:06:54.387669+00:00：verified wait。原GPU6957373实际RUNNING、日志4441/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:06:36.056507+00:00：verified wait。原GPU6957373实际RUNNING、日志4431/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:05:40.268539+00:00：verified wait。原GPU6957373实际RUNNING、日志4401/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:05:28.408325+00:00：verified wait。原GPU6957373实际RUNNING、日志4395/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:04:33.003982+00:00：verified wait。原GPU6957373实际RUNNING、日志4363/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:04:21.702866+00:00：verified wait。原GPU6957373实际RUNNING、日志4357/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:03:25.302699+00:00：verified wait。原GPU6957373实际RUNNING、日志4325/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:02:52.545391+00:00：verified wait。原GPU6957373实际RUNNING、日志4308/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:01:57.872038+00:00：verified wait。原GPU6957373实际RUNNING、日志4277/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:01:47.015505+00:00：verified wait。原GPU6957373实际RUNNING、日志4271/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:00:53.198175+00:00：verified wait。原GPU6957373实际RUNNING、日志4241/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:00:39.955554+00:00：CPU复用旧报告/源码核实v27仅完整解冻原动作专家163,073,544参数，视频仍为LoRA；其负结果不等于完整Cosmos视频主干微调无效，也不证明后者有益。0新增模型前向/训练/rollout，不自动新开候选。当前原GPU6957373实际RUNNING、4233/5000；固定40开发/142验证仍等终审，新成功率为空，目标active未达。入口：[训练范围说明](/path/to/Conv_AI/alignment/v30/training_scope_evidence_note.md)、[当前状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:59:31.670256+00:00：verified wait。原GPU6957373实际RUNNING、日志4194/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:58:14.742411+00:00：verified wait。原GPU6957373实际RUNNING、日志4156/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:58:04.007808+00:00：verified wait。原GPU6957373实际RUNNING、日志4149/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:57:09.422927+00:00：verified wait。原GPU6957373实际RUNNING、日志4118/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:56:59.893772+00:00：verified wait。原GPU6957373实际RUNNING、日志4113/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:56:06.091422+00:00：verified wait。原GPU6957373实际RUNNING、日志4082/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:55:29.685206+00:00：verified wait。原GPU6957373实际RUNNING、日志4061/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:54:35.747724+00:00：verified wait。原GPU6957373实际RUNNING、日志4031/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:54:25.086671+00:00：verified wait。原GPU6957373实际RUNNING、日志4025/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:53:30.126953+00:00：verified wait。原GPU6957373实际RUNNING、日志3994/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:53:19.950121+00:00：verified wait。原GPU6957373实际RUNNING、日志3988/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:52:27.076558+00:00：verified wait。原GPU6957373实际RUNNING、日志3958/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:52:15.211574+00:00：verified wait。原GPU6957373实际RUNNING、日志3951/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:51:16.033322+00:00：verified wait。原GPU6957373实际RUNNING、日志3917/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:51:05.941453+00:00：verified wait。原GPU6957373实际RUNNING、日志3912/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:49:28.005598+00:00：verified wait。原GPU6957373实际RUNNING、日志3856/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:49:18.025904+00:00：verified wait。原GPU6957373实际RUNNING、日志3850/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:47:52.851464+00:00：verified wait。原GPU6957373实际RUNNING、日志3802/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:47:41.294621+00:00：verified wait。原GPU6957373实际RUNNING、日志3795/5000；原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。3500实测与两图审阅已完成，新成功率为空；目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:45:27.499172+00:00：verified wait。同一GPU6957373实际RUNNING，日志3720/5000；原全量终审6957374及40开发/142验证/CPU图表/录像依赖仍PENDING，未重复提交。3500实测与两图审阅已完成，新成功率仍为空，目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:42:59.670355+00:00：v30原GPU6957373仍RUNNING，实际日志3636/5000。3500验证/四设置相同前缀CPU6958878完成23秒，308episode/1987窗口，两图实际AI查看。相对增强BG/光学FM低3.55%/0.97%，clean/video高0.20%/0.19%；相对Memory BG/光学高1.70%/1.82%，没有一致离线优势或新控制成功率。2500→3500辅助photo小幅升0.90%，BG/光学下降，目标随策略变化。原3500观察自然退出0，不是训练结束；无需新监控或重启。固定5000→40开发/142验证继续，配置不改，目标active未达，历史3278不重跑/预留140未运行。入口：[3500实测](/path/to/Conv_AI/alignment/v30/milestone3500_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:32:44.621196+00:00：verified wait。原GPU6957373实际RUNNING、日志3304/5000，既有只读PID3218680/session45725经ps确认存活，继续观察3500验证；没有重复提交或方法改动。科学验证仍到2500，新成功率为空。上轮CPU旧梯度证据复用已完成，当前目标active未达。入口：[当前状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:31:24.216547+00:00：v30原GPU6957373仍RUNNING，实际3258/5000更新，未改训练。已CPU核实并复用v23/v25已完成梯度终审：旧Memory背景近正交/光学轻度负相关，不支持普遍严重冲突；DANN后期辅助比例增大，不能因早期小盲目加权。新采样目标方向仍未测，不把旧数值外推；暂不重复GPU审计或新开候选。旧只读观察PID3034332退出143、原因未知；GPU正常，已确认新只读PID3218680/session45725观察3500，无重复GPU训练。实际科学验证仍到2500，新闭环成绩为空；固定5000→40开发/142验证继续，正式3278已完成不重跑，预留140未运行，目标active未达。入口：[已有梯度证据复用](/path/to/Conv_AI/alignment/v30/existing_gradient_evidence_review.md)、[当前状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:17:13.263644+00:00：verified wait。原GPU6957373实际RUNNING，日志2776/5000；同一只读PID3034332/session53435经ps确认存活，继续等待3500验证。现有测量[0, 500, 1000, 2000, 2500]，没有新控制成绩、不改参数、不重复提交。目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:12:42.318794+00:00：v30原GPU6957373仍RUNNING，实际日志2621/5000。2500验证/四设置相同前缀完成（CPU6958410/9秒），308episode/1987窗口，两图实际AI查看。相对增强背景/光学FM低1.55%/0.22%，clean/video高0.18%/0.24%；相对Memory背景高10.15%，仍无一致离线优势或新控制成绩。原2500观察自然完成，下一3500观察PID3034332/session53435经ps确认运行。固定5000/40开发/142验证不变，目标active未达，旧正式/140预留不动。入口：[2500实测](/path/to/Conv_AI/alignment/v30/milestone2500_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

