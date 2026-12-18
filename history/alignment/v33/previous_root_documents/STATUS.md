# 当前方向更新 · 2026-11-11

按用户要求，针对评测扰动设计的训练路线已撤下。相关 215 个独立 checkpoint 及其硬链接、快捷链接已实际删除，去重分配空间约 50.05 GiB。受影响的当前训练实现和提交脚本已删除。历史结果、录像及已有冻结源码快照保留。

当前主线为干净 LIBERO-10 上的视觉编码器对齐，复用 Cosmos／DiT4DiT、原动作专家、多层读取器及冻结 Theia／DINO 教师。纯 Theia-H8/H17 与无对齐对照、原 v3 正式模型均保留。Theia-H17 已完成 2,000 步，clean 10/10、OOD 16/30，对照为 10/10、15/30，额外控制收益证据有限。

本次清理已完成，新训练与新 rollout 均为 0。研究目标沿用此前的暂停状态。下文旧运行状态和下一步计划作为历史记录阅读。

[当前视觉对齐入口](/path/to/Conv_AI/alignment/VISUAL_ENCODER_ALIGNMENT.md) · [删除记录与逐文件哈希](/path/to/Conv_AI/alignment/cleanup_20261111/README.md)

---

UTC 2026-11-11T18:38:28.383559+00:00：v32原GPU6961324仍RUNNING，实际日志3674/5000；3500验证与三个对照全前缀校验通过（CPU6963414/27秒），308episode/1987窗口、背景与官方光学各1750次，三张新增图实际AI查看。目标MSE从2500到3500：clean −3.62%、背景 −20.76%、光学 −4.60%、photometric +0.81%，不证明全面平台化或闭环收益；公共FM相对增强略有改善，但背景/光学比Memory高3.20%/2.58%，尚无一致优势。原CPU3500观察正常完成1625秒；固定5000完整终审、40开发rollout、142验证、终点曲线及全40四模型视频按原依赖等待，新成功率为空。不改参/重启/选早期点/扩seed，旧正式3278/140预留不动，目标active未达。CPU健康统计曾误读null，错误已留档并修正，97次未计算video loss保持null、不补0，训练不受影响。入口：[3500实测](/path/to/Conv_AI/alignment/v32/milestone3500_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v32/current_state.json)。状态镜像原件已完整备份，仅同步运行字段，实验设置保留。以下保留历史快照。

UTC 2026-11-11T18:08:30.485157+00:00：v32原GPU6961324仍RUNNING，实际日志2691/5000；2500验证/三个对照全前缀完成（CPU6962887/16秒），308episode/1987窗口，三张新增图实际AI查看。目标MSE从2000下降0.7–21.8%，光学本段近乎不变，不能据此称收敛；公共FM相对增强有得有失，背景比Memory高11.26%，尚无一致优势或新控制成绩。原CPU2500观察正常完成752秒；下一3500观察CPU6962956确认RUNNING。固定5000/40/142/全40视频不变，不改参/重启/选早期点，旧正式3278/140预留不动，目标active未达。入口：[2500实测](/path/to/Conv_AI/alignment/v32/milestone2500_findings.md)。以下保留历史快照。

UTC 2026-11-11T17:51:57.397219+00:00：v32原GPU6961324仍RUNNING，实际日志2154/5000；2000验证/三个对照全前缀完成（CPU6962632/30秒），全部308episode/1987合格窗口已访问，三张新增图实际AI查看。目标MSE从1000继续下降12.3–24.5%，共同FM相对增强有得有失、背景比Memory高11.98%，没有一致优势或新控制结果。原CPU2000观察正常完成1565秒；下一2500观察CPU6962665确认RUNNING。固定5000/40/142/全40视频不变，不改参/重启/选早期点，旧正式3278/140预留不动，目标active未达。入口：[2000实测](/path/to/Conv_AI/alignment/v32/milestone2000_findings.md)。以下保留历史快照。

UTC 2026-11-11T17:24:04.428978+00:00：v32原GPU6961324仍RUNNING，实际日志1243/5000；1000验证与三个对照相同前缀CPU6962077/18秒完成，308episode/999窗口，三张新增图实际AI查看。目标MSE从500继续下降11.2–17.6%，公共FM相对增强略高0.2–0.7%、相对Memory有得有失，暂无新成功率。工具观察进程退出143已留档，GPU未受影响；现用Slurm CPU6962167监测实际2000，确认RUNNING。固定5000/40/142/全40视频不变，不改参/重启/选早期点，旧正式3278/140预留不动，目标active未达。入口：[1000实测](/path/to/Conv_AI/alignment/v32/milestone1000_findings.md)。以下保留历史快照。

UTC 2026-11-11T17:04:47.900592+00:00：v32原GPU6961324仍RUNNING，实际日志609/5000；500验证/三个对照相同前缀已完成（CPU6961732/17秒），308episode/500窗口，三张图实际AI查看。目标验证MSE相对C0各域下降7.5–36.7%，但共同动作FM仍弱于Memory、相对增强差异很小，暂无额外OOD证据。固定5000/40/142与全40视频不变；1000观察PID1457213/session90838确认存活，不改参/重启/选早期点，新rollout0，目标active未达，旧正式3278/140预留不动。入口：[500步实测](/path/to/Conv_AI/alignment/v32/milestone500_findings.md)。以下保留历史快照。

UTC 2026-11-11T16:47:59.616745+00:00：v32独立零16/正16与全部336/optimizer/RNG/下一更新恢复实际通过（421 GPU秒，CPU6961064/10秒）；原生更新后前向逐位一致。独立C0固定5000 GPU6961324已实际记录79步，前16训练字段/初始验证精确复现正16。40开发/142验证及全曲线CPU合同已实际通过，但待5000终审；新rollout0/成功率为空，不把排队算完成。保留v30负结果10/10、22/30；旧正式3278/140预留不动，目标active未达。入口：[资格与主训练实测](/path/to/Conv_AI/alignment/v32/qualification_completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T16:34:18.141221+00:00：v32新示范动作终点目标20窗机制GPU6960894/329秒及CPU6960895/1秒实际通过，GT动作只进loss、全部参数与RNG等不变，0训练更新/rollout。CPU6961039/3秒冻结训练协议；独立C0零16/正16与恢复GPU6961040运行，终审6961064等待（原仅待运行终审6961041参数修正已留档）。未提交5000/新闭环，无新成功率。v30负结果10/10、22/30保留；旧正式3278/140预留不动，目标active未达。入口：[机制完成报告](/path/to/Conv_AI/alignment/v32/mechanism_completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T16:25:24.810981+00:00：v32示范动作终点目标资格原型已实现，CPU6960887预检运行；GPU6960894仅在CPU成功后测原20训练窗，终审6960895依赖等待。唯一变化是辅助loss目标，GT动作只进loss，原动作接口/视觉路由/λ/LR不改。0新训练模型/更新/rollout；未提交5000。v31实际完成732GPU秒，无普遍梯度消失/严重冲突证据；v30负结果10/10、22/30保留。旧正式3278/140预留不动，目标active未达。以下保留历史快照。

UTC 2026-11-11T16:22:35.666189+00:00：v31两个端点×20训练窗只读梯度诊断全部终审通过，400组比较、1张图实际AI查看，0新训练/rollout，732 GPU秒。终点共享视觉参数辅助/动作+视频范数背景12.11%、光学3.97%，cosine+0.410/+0.226；仅动作参照约14.29%/11.88%，不支持普遍消失或严重冲突。不盲目放大全局λ/PCGrad。下一项仅做示范动作终点目标的资格原型，尚未训练；旧正式3278/140预留不动，目标active未达。入口：[v31完成报告](/path/to/Conv_AI/alignment/v31/completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T16:09:49.362072+00:00：v31 CPU6960421实际通过122秒；C0/v30终点只读GPU任务['6960515', '6960516']已提交，CPU终审6960517依赖等待。固定20训练窗×2端点，不更新参数、不新增rollout，不改教师/头/LR/λ，尚无新指标。v30已完成负结果10/10、22/30保留，目标active未达，旧正式3278/140预留不动。以下保留历史快照。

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

UTC 2026-11-11T13:58:26.284673+00:00：v30原GPU6957373仍RUNNING，实际日志2157/5000。2000验证/四设置前缀与全部308episode/1987合格窗口核对完成（CPU6958215/26秒），两图实际AI查看。相对增强背景/光学FM低0.65%/0.62%，clean/video高0.20%/0.26%；相对Memory背景高10.81%，仍无一致离线优势或新控制成绩。原2000观察自然完成，下一2500观察PID2840852/session44862已确认运行。固定5000/40开发/142验证不变；目标active未达，旧正式/140预留不动。入口：[2000实测](/path/to/Conv_AI/alignment/v30/milestone2000_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T13:45:15.143471+00:00：verified wait。原GPU6957373实际RUNNING，更新1724/5000；同一只读PID2562016/session53924经ps确认继续运行，等待实际2000验证。现有验证[0, 500, 1000]，没有新控制成绩或新方法变更，不因观察等待重启。目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T13:35:57.123928+00:00：verified wait。原GPU6957373实际RUNNING，日志1413/5000；原只读观察PID2562016/工具session53924经ps确认存活，继续等待实际2000验证。当前仅有[0,500,1000]测量，无新成功率，不重复提交训练或监控；目标active未达。状态路径格式错误已独立修正，不影响GPU或观察进程。入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T13:27:56.040976+00:00：v30原GPU6957373仍RUNNING，实际日志1149/5000。1000验证/四设置前缀核对完成（CPU6957821/6秒），308episode/999窗口，两图实际AI查看。相对增强clean/videoFM高0.12%/0.66%，背景/光学仅低0.27%/0.14%；相对Memory背景高5.17%，仍无一致离线优势或新控制成功率。全40案例四模型录像CPU协议6957802/15秒完成，后续只复用旧录像/原计划40新录像，当前未抽帧。固定5000/40开发/142验证不变，目标active未达，旧正式/140预留不动。入口：[1000实测](/path/to/Conv_AI/alignment/v30/milestone1000_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T13:12:39.643686+00:00：v30原GPU6957373持续RUNNING，实际日志639/5000。500验证、四设置相同输入前缀与308episode/500窗口核对完成（CPU6957683/16秒），两图实际AI查看。相对增强clean/背景/光学FM低0.17%/0.45%/1.25%，但相对Uniform三项均高约0.7%，暂无一致优势或新闭环成功率。固定5000及40开发/142验证不变，不调参/换checkpoint。目标active未达，旧正式3278/140预留不动。入口：[500步实测](/path/to/Conv_AI/alignment/v30/milestone500_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T12:55:42.735099+00:00：v30实际20窗口机制、独立零16/正16及全部336参数/optimizer/RNG恢复均CPU通过（325+357 GPU秒）；原采样前向逐位一致。独立C0全5000 GPU6957373 RUNNING，实际日志92/5000，前16训练字段精确复现正16。固定40开发/142验证CPU协议已通过，等待5000终审，新成功率为空。CPU绘图漏导入失败8秒保留，独立R1协议23秒完成，未绘图。v29完成负结果10/10、21/30不扩展；目标active未达，旧正式/140预留不动。入口：[资格完成实测](/path/to/Conv_AI/alignment/v30/qualification_completed_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)、[v29完成报告](/path/to/Conv_AI/alignment/v29/completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T12:40:37.234146+00:00：v30只改变辅助梯度路由，主动作FM仍训练原action LoRA，336训练参数/教师/层/LR/λ/采样不变。CPU6957312实际通过；GPU6957335正在20窗口0更新检查。独立零16/正16与5000及40开发/142验证仅条件依赖已连接，尚未训练/评测，新成功率为空。v29已完成负结果10/10、21/30不扩展；目标active未达，旧正式/140预留保持不动。入口：[v30计划](alignment/v30/README.md)、[真实状态](alignment/v30/current_state.json)、[v29完成报告](/path/to/Conv_AI/alignment/v29/completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T12:32:33.697463+00:00：v29已完成5,000更新、40新增开发rollout与142独立验证，CPU终审通过，全部40案例图实际AI查看。clean10/10、OOD21/30，弱于匹配增强24/30与Memory23/30；相对增强OOD无获益、3损失，扩展筛选失败，不延长v29。新增GPU共13,615秒。下一项只验证辅助梯度路由，教师/头/LR/λ/数据不变，尚未训练。目标active未达，旧正式/140预留不动。入口：[完成报告](/path/to/Conv_AI/alignment/v29/completed_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v29/current_state.json)。以下保留历史快照。

UTC 2026-11-11T12:09:59.028396+00:00：v29固定5000真实完成，GPU6954382/9483秒与CPU6954383终审通过，全部336参数/optimizer/RNG恢复及更新后native采样逐位一致；checkpoint eea3b46f8be0。四GPU40开发6956814–17及142验证6956819实际运行，尚无完整终审成功率。原CPU绘图samples结构错误保留，独立R1 6956882/66秒完成三图实际AI查看。保持固定方法/旧正式/140预留，目标active未达。入口：[训练完成实测](/path/to/Conv_AI/alignment/v29/training_completed_findings.md)、[当前状态](/path/to/Conv_AI/alignment/v29/current_state.json)。以下保留历史快照。

UTC 2026-11-11T11:16:58.496246+00:00：v29原GPU6954382 RUNNING，实际日志3628/5000；3500验证、同数据前缀与两张CPU图实际AI查看完成（6956223/22秒）。相对增强BG动作FM低4.73%，相对Uniform BG/光学高0.45%/1.81%，仍无新闭环成功率。保持固定5000→40开发/142验证及全部录像；无重启/额外候选，旧正式/140预留不动，目标active未达。入口：[3500实测](/path/to/Conv_AI/alignment/v29/milestone3500_findings.md)、[当前状态](/path/to/Conv_AI/alignment/v29/current_state.json)。以下保留历史快照。

UTC 2026-11-11T10:47:29.236413+00:00：v29原GPU6954382 RUNNING，实际日志2650/5000；2500验证/同数据前缀与两张CPU图实际AI查看完成（6955831/11秒）。相对增强BG动作FM低3.06%，相对Uniform BG/光学高8.46%/1.06%，结果混合，尚无新闭环成功率。前2500实际覆盖308episode/1987窗口。固定5000→40开发/142验证及全部录像继续，无重启/新候选；旧正式/140预留不动，目标active未达。入口：[2500实测](/path/to/Conv_AI/alignment/v29/milestone2500_findings.md)、[当前状态](/path/to/Conv_AI/alignment/v29/current_state.json)。以下保留历史快照。

UTC 2026-11-11T10:31:51.080477+00:00：v29原GPU6954382实际RUNNING，日志2143/5000；2000验证、全部前缀输入核对和两张CPU图实际AI查看完成（CPU6955568/28秒）。相对增强clean/BG/optical动作FM低0.91%/1.72%/1.10%，相对Uniform背景高9.61%，没有一致离线优势或新闭环成绩。继续固定5000→40开发/142公共验证及全录像，不增加新候选或选早期checkpoint。旧正式/140预留不动，目标active未达。入口：[2000实测](/path/to/Conv_AI/alignment/v29/milestone2000_findings.md)、[当前状态](/path/to/Conv_AI/alignment/v29/current_state.json)。以下保留历史快照。

UTC 2026-11-11T10:01:45.237531+00:00：v29原GPU6954382仍RUNNING，实际日志1151/5000，1000验证与两张CPU图已实际AI查看。相对增强三域动作FM仅低约0.36–0.45%，相对Uniform背景高4.98%，暂无新闭环成绩或可信收益。已完成20旧窗口梯度分组只读计算；首块实际动作分析CPU6954951通过、6954979依赖连接，不新增rollout。固定5000和后续40开发/142验证继续，目标active未达，旧正式/140预留不动。入口：[本轮实测](/path/to/Conv_AI/alignment/v29/milestone1000_findings.md)、[当前状态](/path/to/Conv_AI/alignment/v29/current_state.json)。以下保留历史快照。

UTC 2026-11-11T09:44:35.767640+00:00：v29机制与零16/正16/恢复已实际CPU终审（316+523 GPU秒）；独立C0固定5000 GPU6954382实际RUNNING，日志586/5000，验证点[0, 500]。固定40开发、142离线与CPU曲线/全部录像均已资格通过并接好依赖，但新增rollout0、成功率为空。训练336范围/原生动作协议不改，采样输出目标直接影响action LoRA且增加训练成本，不能称纯视觉因果或原论文复现。GPU软上限取消，遵守Slurm与硬配额；旧正式/140预留不动，目标active未达。入口：[实际资格与链路](/path/to/Conv_AI/alignment/v29/qualification_completed_findings.md)、[当前状态](/path/to/Conv_AI/alignment/v29/current_state.json)。以下保留历史快照。

UTC 2026-11-11T09:09:43.090835+00:00：v29采样动作一致性机制已实际通过：GPU6953872/CPU6953873，316GPU秒、0更新，原4步前向/位置/完整后处理精确一致，20/20训练窗三组辅助梯度非零。训练专用标定λ0.33791；资格GPU6954138/CPU6954139正在执行独立零16与正16，5000及rollout未运行。保留原336训练范围、教师模型/动作头/层/LR/执行协议；目标改变及额外训练计算单独报告，尚无OOD收益。入口：[当前状态](/path/to/Conv_AI/alignment/v29/current_state.json)、[方法](/path/to/Conv_AI/alignment/v29/method_fidelity.md)。以下保留历史快照。

UTC 2026-11-11T08:25:13.322050+00:00：v28独立CPU诊断已完成24条已有命令回放，1,563参考状态逐步精确，24初态/终点一致，3张目标时间图实际AI查看，0新GPU/训练/策略评测。三个背景失败并非同一阶段：任务7/9未建立目标物双指接触，任务6有杯子放置与巧克力目标分歧；不是已证明的感知或未来表示因果。缺库失败168CPU秒及修订保留；总790CPU秒。下一步仅实现原4步采样动作一致性的资格原型，教师/头/层/LR不变，未提交新训练，目标active未达。入口：[完成报告](/path/to/Conv_AI/alignment/v28/completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T08:09:53.954109+00:00：v28首次CPU6953102因CPU缺少MagickWand搜索路径，在0物理步时失败（168CPU秒、0GPU）；失败源码/计划/日志保留。独立revision1复用既有库路径，资格6953193/终审6953194已提交未完成，24案例/指标/严格状态要求不变，0新策略采样。入口：[当前状态](/path/to/Conv_AI/alignment/v28/current_state.json)、[修订说明](/path/to/Conv_AI/alignment/v28/revision1/README.md)。以下保留历史快照。

UTC 2026-11-11T08:05:00.791850+00:00：v28独立CPU阶段诊断已锁定24条已有动作序列，资格6953102实际RUNNING、终审6953103等待；主阶段尚未运行，0新GPU/训练/策略采样。先逐步核对历史物理状态，再分析接近/接触/放置；不将回放重复计分。上一轮v27完整负结果保留，目标active未达，正式/140预留不动。入口：[当前状态](/path/to/Conv_AI/alignment/v28/current_state.json)、[计划](/path/to/Conv_AI/alignment/v28/README.md)。以下保留历史快照。

UTC 2026-11-11T07:48:27.581649+00:00：v27已全部完成：两组5,000更新、80新增开发rollout、两组142验证通过CPU终审，40固定视频图实际AI查看。Full Aug clean9/10、OOD20/30；Full Memory clean10/10、OOD19/30，弱于旧Aug24/30和旧Memory23/30。主配对2获益3损失，预定扩展筛选不通过；全部负结果/失败/曲线保留。CPU首块执行动作更稳定仍未改善闭环，不据此改训练。目标active未达，旧正式/140预留不动，不提交新训练；下一步用已有轨迹排查后期阶段。入口：[完成报告](/path/to/Conv_AI/alignment/v27/completed_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v27/current_state.json)。以下保留历史快照。

UTC 2026-11-11T07:09:31.258391+00:00：v27两组独立C0训练各5,000实际更新已完成（GPU各7907秒），CPU6949441终审与精确恢复通过；CPU6949541全5,000输入核对308episodes/1987窗口，四张终点图已实际AI查看。80开发rollout和两组142验证已提交，新的成功率仍为空。Memory自身clean一致性改善不等于控制收益；固定端点，不追加训练，旧正式/140预留不动，目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v27/current_state.json)、[训练完成报告](/path/to/Conv_AI/alignment/v27/training_completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T06:27:21.797667+00:00：v27两组主训练继续RUNNING（日志3638/3631步）。3,500点动作/视频与对齐/读出CPU6950961/6950962完成21/20秒，四图已实际AI查看。两组clean从2,500回落，不能把之前回升定成持续退化；新Memory相对完整增强背景FM低13.30%、光学低0.51%、clean高3.36%，仍不是OOD收益。全部原始点、相同308episodes/1987窗口保留，仍固定5,000->80开发/142验证；新成功率为空，原正式/140预留不动，目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v27/current_state.json)、[3500实测](/path/to/Conv_AI/alignment/v27/monitoring1/evidence/milestone03500/midpoint_findings_zh.md)、[曲线](/path/to/Conv_AI/alignment/v27/monitoring1/evidence/milestone03500/validation_common.png)。以下保留历史快照。

UTC 2026-11-11T06:14:17.804215+00:00：v27两组主训练RUNNING（实际日志3137/3130步）。新增纯CPU6950723完成25秒、两图实际AI查看：2,500点Memory相对完整增强的三域memory差异低41–50%，动作attention读出差异低9–16%，但clean/光学动作FM仍更差，尚无新闭环收益。这是自身moving-clean目标的域一致性诊断，不是S-VAM蒸馏/固定教师准确率；current/future、视角、逐层/cosine拆分unavailable且未补造。没有新增GPU测量/训练/rollout，保持固定5,000及后续80开发/142验证，旧正式/140预留不动，目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v27/current_state.json)、[对齐/读出曲线](/path/to/Conv_AI/alignment/v27/alignment_metrics1/evidence/milestone02500/alignment_and_readout.png)、[解释](/path/to/Conv_AI/alignment/v27/alignment_metrics1/evidence/milestone02500/learning_progress.md)。以下保留历史快照。

UTC 2026-11-11T06:04:12.984542+00:00：v27两组主训练仍RUNNING（实际日志2740/2733步）。2,500步CPU6950556完成25秒、两图已实际AI查看；Memory相对完整增强cleanFM高8.42%、光学高7.52%、背景低1.82%，clean自1,000持续回升。2,000步全部20窗口的CPU分解确认两组各5/10数据任务回升，其余下降，不能说普遍恶化。所有原始点/案例保留，继续固定5,000与80开发/142验证，不自动续10k或调教师/clip/LR；新成功率为空。旧正式/140预留不动，目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v27/current_state.json)、[2500实测](/path/to/Conv_AI/alignment/v27/monitoring1/evidence/milestone02500/midpoint_findings_zh.md)、[曲线](/path/to/Conv_AI/alignment/v27/monitoring1/evidence/milestone02500/validation_common.png)。以下保留历史快照。

UTC 2026-11-11T05:53:52.375178+00:00：v27两组5,000主训练继续RUNNING（实际日志2346/2338步）。2,000固定验证/输入前缀CPU6950340已完成52秒，两图已实际AI查看；全部308训练episodes与1,987独立窗口已覆盖。新完整动作范围内Memory相对增强cleanFM高5.77%、光学高11.50%、背景低1.23%；两组clean由1,000步回升，不能延用早期全面改善描述。保留全部原始点，仍跑预先固定5,000与80开发/142验证；新成功率为空，不以早期点替换端点或自动续10k/调clip、LR、教师。目标active未达，旧正式/140预留不动。入口：[真实状态](/path/to/Conv_AI/alignment/v27/current_state.json)、[2000步实测](/path/to/Conv_AI/alignment/v27/monitoring1/evidence/milestone02000/midpoint_findings_zh.md)、[曲线](/path/to/Conv_AI/alignment/v27/monitoring1/evidence/milestone02000/validation_common.png)。以下为历史快照。

UTC 2026-11-11T05:32:05.300859+00:00：v27完整动作增强/Memory两组仍RUNNING（日志1497/1490步）。实际500和1000步CPU曲线、4张图AI审阅完成：1000步新组内Memory背景FM较增强低5.44%，光学高1.73%，clean几乎相同，尚非OOD收益。额外C0只读梯度GPU6949664/CPU6949665完成498GPU秒、0更新/rollout：40配对前向loss与共同336梯度精确一致，新基础参数贡献平方梯度约99.9%，解释global clip变化但非学习率/错误结论。图已实际AI查看，不改主训练或clip。80开发/142验证链路仍等待5,000终审，新成功率为空；v3正式/140预留不动，目标active未达。入口：[当前状态](/path/to/Conv_AI/alignment/v27/current_state.json)、[1000步实测](/path/to/Conv_AI/alignment/v27/monitoring1/evidence/milestone01000/midpoint_findings_zh.md)、[只读诊断](/path/to/Conv_AI/alignment/v27/gradient_probe1/completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T04:58:36.026111+00:00：v27修订1的CPU/GPU资格全部实际通过，原336参数/优化器/RNG/采样精确回归，完整动作583张量及247份FP32主权重恢复通过。两个独立C0的5,000训练6949439/6949440正在RUNNING（当前日志203/203步），80开发/142验证/图表抽帧依赖已接好，新成功率为空。动作架构和BF16协议未改；原163,073,544个基础参数解冻，配同范围无对齐对照。首次错误参数量断言导致3作业各200秒、0更新，源码/失败保留。v26完整负结果10/10 clean、21/30 OOD不扩展。目标active未达，旧正式/140预留不动。入口：[真实状态](/path/to/Conv_AI/alignment/v27/current_state.json)、[已完成资格](/path/to/Conv_AI/alignment/v27/smoke_completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T04:39:15.459357+00:00：v26已完整完成5,000训练、40开发、142验证、九设置汇总和全40固定抽帧AI审阅。Cov clean10/10、OOD21/30，弱于Aug9/10、24/30和Uniform10/10、23/30，不扩展该负结果。v27动作专家冻结范围实验CPU6949116已提交；完整BF16基础参数训练配无对齐增强/Uniform对照，GPU训练与新成功率尚无。目标active未达，旧正式和140预留不动。入口：[v26完整结果](/path/to/Conv_AI/alignment/v26/completed_findings.md)、[v27计划](/path/to/Conv_AI/alignment/v27/README.md)。以下保留历史快照。

UTC 2026-11-11T04:17:12.972994+00:00：v26协方差固定5000已实际完成并通过CPU6945764终审（7770GPU秒），336参数/optimizer/RNG恢复与native动作重复通过；全部5000输入CPU6948525匹配三对照，三张终点图已实际AI查看。40开发GPU6948533–6948536与142窗口GPU6948538正RUNNING，暂无新成功率；全40抽帧与九设置汇总等待严格结果。8个已完成设置320条只读核对/图查看已完成，均未超过Aug的24/30。旧正式/预留不动，整体目标active未达。 [真实5000训练](/path/to/Conv_AI/alignment/v26/training5000_findings.md)。以下保留历史记录。

UTC 2026-11-11T03:46:38.274804+00:00：v26协方差6945763确认RUNNING（4121/5000）；3500步CPU6947842与两图AI查看完成，clean能量已先降后回升至初始附近。新增固定7端点只读补查GPU6947801/CPU6947802完整终审（714GPU秒、零训练/rollout）：2500协方差能量高于Uniform5.83%，不支持以早期能量下降为由新增“防坍缩”训练。原计划5000→40开发/142验证保持，暂无Cov新成功率。v25三个DANN设置均负，旧结果与预留不动，整体目标active未达。 [匹配诊断结果](/path/to/Conv_AI/alignment/v26/energy_audit1/completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T03:22:20.759990+00:00：v25逆衰减完整完成5000训练、恢复、40开发、142验证、图表与全40固定抽帧AI查看，得到负结果：clean9/10、OOD23/30，匹配Aug9/10、24/30，Uniform10/10、23/30。相对固定DANN仅OOD+1但clean−1，不扩seed/续训该分支；11710 GPU秒含完整验证，旧参考不重计。独立v26协方差6945763仍RUNNING（3154/5000步），其新闭环尚未运行。整体目标active未达，旧正式与140预留不动。 [完整负结果](/path/to/Conv_AI/alignment/v25/decay1x/completed_findings.md)。以下保留历史状态。

UTC 2026-11-11T02:58:32.889477+00:00：v25逆衰减已实际完成5000及CPU6944190恢复终审（7785GPU秒）；全部5000输入匹配三对照的CPU6947030通过，三张完整loss图已AI查看。固定40开发GPU6946962–6946965与142窗口GPU6946975正RUNNING，成功率尚未产生。v26协方差6945763仍RUNNING（2209/5000步）；2000步CPU6947070与两图AI查看完成，背景FM较Aug低10.45%、较Uniform低0.121%，不是控制收益。整体目标未达，旧正式／140预留不动。

UTC 2026-11-11T02:35:13.139651+00:00：v25衰减4470/5000、v26协方差1274/5000均由Slurm确认RUNNING。本轮真实1000步CPU分析6946454与两图AI查看完成；协方差背景action FM比同1000步Aug低4.94%、比Uniform高0.24%，其余公共指标也未见明显优于Uniform。不是成功率，未据此改训练/挑checkpoint。完整5000→严格恢复→40开发/142验证队列不变，暂无两方法新闭环成绩，目标仍active未达。

当前UTC 2026-11-11T02:27:51.384204+00:00：两项独立C0训练均RUNNING，v25衰减6944189实际4173/5000步，v26协方差6945763实际989/5000步。协方差完整142窗口／71episode验证已完成CPU6946239资格检查，图表／全40录像契约CPU6946286也已通过；实际GPU补测、闭环与图表仍待固定5000训练终审后执行，不能算完成。后续依赖已接入。暂无两方法新成功率，既有固定DANN22/30仍低于增强24/30和Uniform23/30，整体目标未达，旧正式／140预留不动。 [当前证据](/path/to/Conv_AI/alignment/v26/evidence/current_state.json)、[完整链路记录](/path/to/Conv_AI/alignment/v26/pipeline_connected_findings.md)。以下保留历史快照。

当前UTC 2026-11-11T02:13:50.079521+00:00：两种独立C0实验正在并行，v25衰减6944189实际3599/5000步；新v26协方差6945763实际429/5000步。新方法真实zero16/positive16及336参数恢复终审已完成（454 GPU秒），native40预检修订2通过并已接入full终审后调度；142验证／本方法图表仍未接入，不算完成。暂无这两种方法新成功率。旧固定DANN仍22/30低于匹配增强24/30，目标未达，原正式／140预留不动。[实际新方法报告](/path/to/Conv_AI/alignment/v26/smoke_completed_findings.md)、[当前状态](/path/to/Conv_AI/alignment/v26/evidence/current_state.json)。以下保留历史快照。

更新UTC 2026-11-11T01:28:07.387847+00:00：衰减主训练6944189确认RUNNING，实际1774/5000步，暂无新成功率；后续严格恢复、40开发、142验证及曲线／全案例录像任务仍接入。七设置×40案例CPU汇总及图AI审阅完成。新增只读池化诊断GPU6944863／CPU6944864已完整终审（345 GPU秒），40对／320逐层相关记录均无负组间总交叉项，不支持以时间／视角抵消为由改池化接口；不另开该猜测的训练，不把已做过的v12–v15读出对齐重新命名重跑。[诊断结论](/path/to/Conv_AI/alignment/v25/pooling_audit1/completed_findings.md)。原有OOD收益目标仍未达到。以下为历史状态。

更新UTC 2026-11-11T01:22:15.247031+00:00：衰减方案6944189仍RUNNING，实际1533/5000步。前1000步13个逐步字段及1000步验证21个共同标量与父方案完全一致；这不是额外的全342参数1000步恢复证明。七个同数据设置×全40案例的CPU汇总6944756完成、图已实际AI查看；共同失败仅对该表为019/022/028/029，DANN0.3已解决旧共同暗光027。新只读池化诊断6944863为RUNNING，CPU6944864等待／未终审；零训练更新、零rollout，不自动开新方法。[汇总](/path/to/Conv_AI/alignment/v25/cross_method_review/evidence/report.md)。以下保留有时间戳的历史状态。

v25两种固定对齐强度均已完整完成5000步、40开发rollout及142窗口验证：clean均10/10、OOD均22/30，低于匹配增强24/30和Uniform23/30，无可信净收益。全部40案例四模型抽帧已实际AI审阅，成败交换不改变负结论。新衰减方案已通过资格测试，独立C0的GPU6944189正RUNNING（793步）；恢复→40开发→142验证→曲线／录像已连接，尚无其新成功率。GPU小时软上限取消，仍遵守Slurm与硬配额。旧正式／140预留不动。入口：[已完成结果](/path/to/Conv_AI/alignment/v25/fixed_coefficient_findings.md)、[当前状态](/path/to/Conv_AI/alignment/v25/STATUS.md)。以下保留历史快照。

v25原权重40条新开发评测已全部终审：clean10/10、OOD22/30，低于增强24/30和Uniform23/30，未过扩seed门槛。全部71验证episode/142窗口也通过，背景FM比Uniform高17.82%。3倍权重仍独立训练；下一项仅权重逆衰减，CPU已通过、GPU16+16正确性测试已提交，full5000尚未运行。旧正式／140预留不动。[当前状态](/path/to/Conv_AI/alignment/v25/STATUS.md)；[真实闭环结果](/path/to/Conv_AI/alignment/v25/evaluation/evidence/report.md)。以下保留历史快照。

v25原权重已实际完成5000并通过CPU6940026终审，342参数／双optimizer／RNG恢复及分类器移除后的动作一致性通过（7715 GPU秒）。40条开发评测6942786–6942789运行／排队，3倍权重仍独立训练；暂无新成功率。原权重终点背景验证FM比Uniform高26.80%，不选更早checkpoint或盲目续训。71episode扩展验证和预定只读梯度补测已提交。旧正式结果／140预留不动，整体目标仍active。[当前状态](/path/to/Conv_AI/alignment/v25/STATUS.md)；[真实训练曲线与报告](/path/to/Conv_AI/alignment/v25/training5000_findings.md)。以下保留历史快照。

v25最新实测：两组独立C0训练仍RUNNING（4030／2132步，固定目标各5000）。原权重3500、3倍2000验证快照及四图AI查看已完成；后者BG/光学FM较同2000步Uniform低11.42%/13.73%，clean高4.87%，不能当成功率。71episode/142window终点补测已CPU资格通过，80条新开发rollout仍待各自训练终审。旧结果、v3final及140预留不动。[当前状态](/path/to/Conv_AI/alignment/v25/STATUS.md)。以下保留历史快照。

v25当前两组C0独立5,000步训练仍由Slurm确认RUNNING（已记录3127／1276步）。已完成原权重2500／3倍1000验证快照、5张实际AI审阅图及同1000步逐窗口比较：3倍背景FM较原权重低6.59%（13/20窗口、7/10episode均值），video略高0.52%。这是离线损失，不是OOD成功率；80新开发rollout仍待训练后执行。原结果／v3final／140预留不动，目标仍active。[最新实际状态](/path/to/Conv_AI/alignment/v25/evidence/current_state.json)、[同预算比较](/path/to/Conv_AI/alignment/v25/monitoring/evidence/coefficient_pair01000_revision1/report.md)。以下保留历史快照。

当前 v25：原／3倍权重两个域对抗模型均在H100从共同C0独立训练5,000步；已实测2724／906步。直接联合计算图的零系数回归和正3倍16步smoke均终审通过（452GPU秒），原／强分支计划各40固定开发rollout，尚无新成功率。原权重2,000点已覆盖全部308episode／1,987windows；背景／光学验证FM较增强基线低12.1%／7.0%，不能当控制收益。目标仍active，v3final／140预留不使用。入口：[当前证据](/path/to/Conv_AI/alignment/v25/evidence/current_state.json)、[曲线](/path/to/Conv_AI/alignment/v25/monitoring/evidence/milestone02000/learning_progress.md)、[单因素对照](/path/to/Conv_AI/alignment/v25/strength3x/README.md)。以下保留历史快照。

v25 域对抗对齐已完成真实 H100 的零系数精确基线回归和正系数双16步 smoke，342参数／双优化器／RNG恢复、分类器移除后的原生动作一致性均通过（831 GPU秒）。独立C0的5,000步作业6940025已实际记录77步，首16步与smoke精确一致；完成终审后自动进行固定40开发评测。暂无新成功率，目标仍active。此前修正后的条件式观察诊断已完成；旧结果和预留测试不动。入口：[v25当前状态](/path/to/Conv_AI/alignment/v25/evidence/current_state.json)、[真实smoke](/path/to/Conv_AI/alignment/v25/smoke_completed_findings.md)。以下保留历史快照。

当前补充诊断已完整完成：语义可见性错误经独立重放验证并修复，20条轨迹审计后仅补跑4条受影响分支，全部终审及AI抽帧查看。条件式干净背景输入下，Uniform为7/10→8/10，Velocity为6/10→8/10；这是有特权的模拟器观察诊断，不是新方法收益。旧结果保留。v25域对抗对齐目前仅CPU数学验证通过，真实Cosmos smoke与训练尚未运行；整体目标仍active。[修正诊断](/path/to/Conv_AI/alignment/v24/semantic_visibility_fix3/completed_findings.md)。以下保留历史快照。

v24新增诊断的40条条件闭环已完成且全部固定抽帧已实际AI查看；发现task2/8四条canonical分支遗漏原灶台红色状态，故纯背景汇总解释暂缓。CPU最小复现和狭义语义site透明度修正均通过，GPU6939118／CPU6939119正在资格验证。旧native动作复现、全部正式结果和训练checkpoint未受影响、未覆盖。下一步先做20轨迹像素影响审计，仅补跑实际输入变化的canonical分支，不按成败筛选。[修正入口](/path/to/Conv_AI/alignment/v24/semantic_visibility_fix1/README.md)。以下保留历史快照。

v24访问状态闭环首任务已实际完成：两模型native／canonical共4条全部成功；native每个剩余raw动作块及执行命令复现旧数据，129前缀状态和全部RNG配对、336参数不变；CPU终审和四图AI查看均通过。较少结束步数不等于成功率提升。其余36条已按既定门槛扩展，GPU6938652–6938657运行／排队，CPU6938658／6938659等待；完整结果未出，无新训练或正式成绩。[实测报告](/path/to/Conv_AI/alignment/v24/visited_state_intervention1/evidence/smoke_findings.md)；[真实状态](/path/to/Conv_AI/alignment/v24/visited_state_intervention1/evidence/current_state.json)。以下保留历史快照。

v24同状态观察资格已实际通过：GPU6938303／CPU6938304，三条完整305物理状态相同、三时刻双相机canonical RGB与独立Plus-base逐字节相同；图已AI查看，全部排错合计396 GPU秒。随后两个锁定模型的task0各一对第128步闭环干预已提交（GPU6938482／6938483，CPU6938484），尚无新增控制结果。先验证native分支精确复现旧动作，才能扩到其余九任务；不改训练或旧评测。[资格实测](/path/to/Conv_AI/alignment/v24/replay_clean_qualification6/evidence/findings.md)；[当前闭环入口](/path/to/Conv_AI/alignment/v24/visited_state_intervention1/README.md)。以下保留历史快照。

v24同状态诊断探针继续排错：完整304步控制重放已复现原终止；新双渲染探针需保持native传感器采样时刻与GL上下文，旧策略／评测未改。相应CPU检查均通过，GPU6938227／CPU6938228正在验证；前四次失败与314 GPU秒保留。尚无新增策略训练、控制成绩或机器人渲染资格。[当前入口](/path/to/Conv_AI/alignment/v24/replay_clean_qualification5/README.md)。以下保留历史快照。

v24同状态渲染资格的首次启动因缺少已有ImageMagick环境变量失败（GPU6937917，163秒，机器人动作0）；失败记录保留，CPU等待作业已取消。修正环境的独立重试已提交GPU6938065／CPU6938066，原案例、动作与判据不变，尚未通过机器人资格，无新策略训练／控制成绩。[当前入口](/path/to/Conv_AI/alignment/v24/replay_clean_qualification2/README.md)。以下保留历史快照。

v24访问状态诊断的单案例资格已启动：GPU6937917、CPU终审6937918；固定task0/plus001两次重放原304步动作，对比完整305状态与同状态clean渲染。CPU微型接触复制已通过，机器人资格尚未确认；无新策略或训练。[运行入口](/path/to/Conv_AI/alignment/v24/replay_clean_qualification1/README.md)。以下保留历史快照。

v24两阶段native动作补测已实际完成：三模型240预测、输出/RNG等价及参数不变检查全部通过；三张图已AI查看，新增408 GPU秒，无训练/rollout。背景前期/后期误差较Uniform低19.6%/14.2%，但旧闭环仍21/30对23/30；目标尚未达到。下一项核实保存动作重放与同状态clean观察。[完整诊断](/path/to/Conv_AI/alignment/v24/native_stage_quality1/evidence/findings.md)。以下保留历史快照。

v24不同任务阶段的只读诊断：CPU6937432已实际通过，固定20窗口／10验证episode、四类当前输入约18MB；H100作业6937472运行中，CPU评分6937473等待。三模型共240预测，尚无补测指标；无新策略训练或闭环。原v24负结果保持。[诊断状态](/path/to/Conv_AI/alignment/v24/native_stage_quality1/evidence/current_state.json)。以下保留历史快照。

v24后续只读诊断已锁定并提交CPU资格作业6937432：三套最终模型、10独立验证episode的25%／75%窗口、四类当前输入，共240动作预测。GPU补测尚未提交，新策略训练／闭环为0；原v24负结果完整保留。[补测入口](/path/to/Conv_AI/alignment/v24/native_stage_quality1/README.md)。以下保留历史快照。

v24已完整完成并得到负结果：新方法clean10/10、OOD21/30；匹配Uniform10/10、23/30，增强9/10、24/30。相对Uniform 1新增成功／3新增失败，未通过扩seed门槛。40新增＋80参考、全40固定视频抽帧和所有曲线／控制图已终审或AI查看。整体目标仍active；下一步先核查实际native动作采样的一致性，不将离线loss改善当控制收益。[完整结果](/path/to/Conv_AI/alignment/v24/completed_findings.md)。以下保留历史快照。

v24固定5,000训练与严格恢复终审已完成（GPU6935672／CPU6935673）；全部5000输入与两个控制匹配。背景／光学验证动作FM较均匀Memory低约12.35%／4.19%，clean基本持平，video略高；尚不能推断闭环收益。40条原固定开发评测和完整曲线进入后续队列。[5,000实测](/path/to/Conv_AI/alignment/v24/recovery1/evidence/milestone5000_learning_progress.md)。以下保留历史快照。

v24恢复后已实际完成3,500步验证与不可变checkpoint；前3,500输入与两控制逐项一致，208条旧日志精确重算通过。相对均匀Memory，背景／光学action FM约低12.7%／4.6%，clean／video略高；仍无新闭环成绩。主训练继续固定5,000。[3,500实测](/path/to/Conv_AI/alignment/v24/recovery1/evidence/milestone3500_learning_progress.md)；[真实状态](/path/to/Conv_AI/alignment/v24/STATUS.md)。以下保留历史快照。

v24实际硬配额故障已恢复：原GPU6933988于约2,958步因personal300GiB硬配额失败（5100 GPU秒），旧数据完整保留。新GPU6935672从2,750完整参数／optimizer／RNG／coverage恢复，正在精确重放旧日志并继续固定5,000。活动结果与日志转共享盘；方法和40案例不变，新闭环仍0。[恢复证据](/path/to/Conv_AI/alignment/v24/recovery1/README.md)；[真实状态](/path/to/Conv_AI/alignment/v24/STATUS.md)。以下保留历史快照。

v24已实际完成2,500步中期验证与共享checkpoint：相对均匀Memory，背景／光学action FM低约11.0%／3.8%，clean基本持平，video略高。五个raw验证点保留，前2,500输入与两控制精确一致；无新闭环成绩。继续固定5,000。[中期实测](/path/to/Conv_AI/alignment/v24/monitoring/milestone2500_learning_progress.md)；[实时状态](/path/to/Conv_AI/alignment/v24/STATUS.md)。以下保留历史快照。

v24已完成2,000步原始验证与共享checkpoint；实际训练sample集合已覆盖全部1,987合格窗口／308episode，且前2,000输入与两控制精确一致。背景／光学action FM比均匀对照低约10.4%／5.2%，clean接近、video FM略高；尚无新闭环成绩。主训练继续固定5,000。[2,000步实测](/path/to/Conv_AI/alignment/v24/monitoring/milestone2000_learning_progress.md)；[真实状态](/path/to/Conv_AI/alignment/v24/STATUS.md)。以下保留历史快照。

v24已实际取得1,000步验证与checkpoint，中期图保留全部1,050个训练raw点及0/500/1000验证点并已AI查看。相对均匀对齐，clean／背景／光学动作FM略低，video FM略高；不能据此宣称OOD收益。主训练6933988继续固定5,000，新闭环仍0。[中期实测与图表](/path/to/Conv_AI/alignment/v24/monitoring/milestone1000_learning_progress.md)；[实时状态](/path/to/Conv_AI/alignment/v24/STATUS.md)。以下保留历史快照。

v24首500步已核验：训练输入／增强／video可用性与两控制完全一致，已覆盖308训练episode和500个窗口；实际500验证与共享checkpoint均已保存。背景／光学动作FM略低、clean略高，不等于OOD收益。主训练6933988继续固定5,000，当前真实进度见[STATUS](/path/to/Conv_AI/alignment/v24/STATUS.md)；新闭环仍为0。[首500步实测](/path/to/Conv_AI/alignment/v24/monitoring/first500_learning_progress.md)。全40案例的绘图／抽帧规则已在新结果前锁定并CPU资格通过。以下保留历史快照。

当前v24：CPU与真实H100双16步smoke及恢复终审均通过；独立C0的5,000更新主训练6933988运行中，终审6933989等待。40条固定开发评测的CPU资格6934000已提交、dispatch6934001等待训练终审；尚无新成功率。smoke实际517 GPU秒，只计一次。入口：[当前状态](/path/to/Conv_AI/alignment/v24/STATUS.md)、[实际smoke](/path/to/Conv_AI/alignment/v24/smoke_completed_findings.md)、[方法](/path/to/Conv_AI/alignment/v24/README.md)。GPU小时软上限取消；遵守实际Slurm，旧结果保留，整体目标仍active。以下为历史快照。

当前v24已开始：CPU正确性通过，真实H100 smoke作业6933595运行中（零新增项基线精确回归→独立C0新增动作速度一致性16步），CPU终审6933596等待；5,000主训练和新增闭环尚未运行。GPU小时软上限已取消，仍遵守实际Slurm。入口：[v24状态](/path/to/Conv_AI/alignment/v24/STATUS.md)、[方法与计划](/path/to/Conv_AI/alignment/v24/README.md)。v23完整负结果保留，整体目标仍active。以下为保留历史记录。

v23已全部完成并终审，结果负向：clean9/10、OOD18/30（光照8/10、背景5/10、传感器5/10）；均匀Memory10/10、23/30，无对齐增强9/10、24/30。相对均匀无OOD新增成功、5新增失败，clean另少1成功；两项预先扩seed门槛均未通过。当前加权／时间再均衡配置不续训或扩seed，整体目标仍active，尚未接近clean。

[完整负结果及账本](/path/to/Conv_AI/alignment/v23/completed_findings.md)；[实时证据状态](/path/to/Conv_AI/alignment/v23/current_state.json)；[逐案例表](/path/to/Conv_AI/alignment/v23/evaluation/by_case.csv)。全部40新增rollout＋80参考终审有效，基础设施错误0，13失败全部真实520步。

5,000独立C0训练及336参数／optimizer／RNG／原生动作恢复通过；308训练episode／1987窗口全覆盖、71验证episode无交叉。142窗口的原20窗口313项scalar全部精确复现。完整学习曲线、最终只读梯度、控制图与修正版142图均AI查看；全部40三模型固定抽帧已实际分8批AI审阅，445可用帧格／600请求格。人类0，完整视频播放0；原图、原源码与失败记录均保留。

本轮新增GPU总11803秒（3.2786小时），smoke407＋train7930＋40闭环2244＋142验证354＋只读诊断868；旧参考不重计。GPU软小时上限已取消，仍遵守真实Slurm与文件系统限制。

下一项先检查同噪声／同时间的clean-aug动作输出一致性接口，保留native head、C0和数据，下一策略训练尚未启动。不重开已失败的权重配置，不使用v3final或140预留调参。
