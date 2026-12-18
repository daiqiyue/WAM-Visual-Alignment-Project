当前状态（2026-11-10T03:53:51.453266+00:00）：v20已全部完成并终审，40新＋40旧有效开发rollout、0基础设施错误。**固定C0目标：clean10/10、OOD18/30（光照9、背景4、传感器5）；匹配Memory：9/10、21/30（9、6、6）。** OOD一增四损、净−3，不满足预先seed复核门槛，不扩这条分支。

两端点142窗口/71episode验证也实际完成，原20基线313/新模型398项标量全部精确复现。新目标clean表示更近C0，但背景距离更远；这与本次结果相符，不是单一表示机制的因果证明。

- 完整报告：[completed_findings.md](/path/to/Conv_AI/alignment/v20/retry1/completed_findings.md)；[逐案配对](/path/to/Conv_AI/alignment/v20/retry1/evaluation/paired_cases.csv)；[142窗口报告](/path/to/Conv_AI/alignment/v20/retry1/diagnostics/validation71/comparison_actual142/report.md)。
- OOD新增成功plus_case002，新增损失plus_case007/020/025/026；clean新增成功clean_case009。所有真实520失败保留、无改善性重跑。单seed已暴露40案例，不是完整LIBERO-Plus或新正式测试。
- 全部40组/80段既有录像固定截图已提取（CPU6914974/122秒），**目前只实际AI看过clean000..004共5张**；35张待按编号继续，不能称全模型或完整视频已审阅。人类0、完整播放0。
- 当前没有运行/排队的v20 GPU；下一项是读完35张实际截图，再结合全部曲线和旧v14/v15背景/readout负结果，选择一个受控变量。尚无新方法或训练提交。
- 实际费用：模型队列13,739＋验证原生缓存1,001＋两模型142补测962＝**15,702 GPU秒（4.36 GPU小时）**，旧模型费用不重复计入。CPU依赖失败及恢复记录保留，方法源和指标未改。
- 当前checkpoint与源码/协议均保持冻结，所有权重和资产共享盘、代码和个人小日志scratch。用户GPU小时软上限取消，实际Slurm/硬容量仍约束，其他项目作业未改。
- C0先前见过libero_all；后训练308个LIBERO-10 episode/1987窗口；71验证episode只读。v3正式结果不补跑不改写、暴露后不再调参，140预留仍not run。
- 既有Memory三seed开发clean29/30、OOD61/90，对照29/30、55/90，仍只是有限收益；当前新目标没有使OOD接近clean。**总体目标未达到，继续项目。**
- 权威继续入口：[continuation.json](/path/to/Conv_AI/alignment/v20/continuation.json)。原20与142统计分开，loss下降不能代替控制收益。

此前状态已保留：[文档历史](/path/to/Conv_AI/alignment/v20/documentation_history/before_completed_negative_v20_20261110T035351Z/STATUS.md)。
