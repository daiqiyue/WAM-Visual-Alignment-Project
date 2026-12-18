# v22 执行续接入口

2026-11-10 09:17 UTC 快照：原GPU6923618正在独立C0固定5000训练，实际约1030步。不要重启或继承16步smoke。训练源、教师、λ0.1、LR、数据顺序、336个参数和全部方法定义已冻结，不能修改。

实际状态先读`current_state.json`，不要把`smoke_jobs.json`提交时的旧not_submitted字段当作当前进度。原v21全套已完成且审阅，不补跑v3final、v21旧对照或预留140案例。

| 阶段 | 作业 | 此快照实际状态 |
|---|---|---|
| 两阶段真实GPU smoke | 6923083 | COMPLETED519秒，CPU6923084已接纳 |
| 独立C0固定5000 | 6923618 | RUNNING；真实更新看updates.jsonl |
| 全量保存/恢复/覆盖审计 | 6923619 | PENDING，等待原训练终态 |
| 40案例评测代码与80旧参考CPU审计 | 6924204 | COMPLETED27秒，通过 |
| 40新评测条件调度 | 6924205 | PENDING，仅实际全量终审通过后提交4个GPU |
| 142验证代码CPU资格 | 6924288 | COMPLETED30秒，通过 |
| 单个142新endpoint条件调度 | 6924312 | PENDING，实际全量终审通过后提交1个GPU |
| 原始部分曲线CPU | 6924227 | COMPLETED16秒，三图实际AI查看 |
| 最终5000曲线CPU | 6924313 | PENDING，实际全量终审通过后执行 |

检查命令（CPU读日志，不在登录节点计算GPU）：

```bash
env PYTHONPATH=alignment python3 -m v22.monitoring.update_state
sacct -j 6923618,6923619,6924205,6924312,6924313 --format=JobID,JobName,State,Elapsed,ExitCode
```

训练输出为`outputs/action_gradient_weighted5000_attempt0/native_official_memory/seed0`，更新日志只读取完整换行行；status每10步刷新可能稍滞后。固定验证为0/500/1000/2000/2500/3500/5000，共20窗口。5000终点才进入后续评测，不能按开发loss选早期checkpoint。

评测新GPU/CPU ID由`evaluation/jobs.json`实际条件调度后写出；没有文件代表尚未提交，不能虚构作业号。142同理看`validation71/jobs.json`。每个GPU只读实际分配的一张H100，stage只清理该job明确拥有的临时C0副本；不要修改其他项目作业或CUDA_VISIBLE_DEVICES。

新评测源哈希为09a2b6974c61a4477248768f84df709401eb2852de4e54d16cb7d769148de3f4；142协议为c6001e6e15dace20eb1fd966f7276fd1078f22d4935fb2b3943eeb8b9965e1d2。冻结文件不能静默修补；确有错误，保存原错误并用新修订协议隔离。原native评测循环保持；在第一次策略动作前的canonical guard若拒绝，归基础设施错误，保留记录，不能作为策略失败或根据成绩重跑。

四个评测GPU全通过后，CPU严格报告接纳40新＋80旧；读取`evaluation/summary.json`、逐案例CSV、全部增损。四个shard的延迟中位数不能再次取中位当作全体中位数。520真实策略失败保留。CPU未接纳前不宣布新成功率。

142新补测必须逐项复现训练中原20窗口的所有scalar，并证明全部336参数、RNG、模块mode/hook没被验证改变；这项只读验证不加载optimizer，optimizer精确恢复由前面的完整训练终审单独检查。新142均值不要拼进旧20窗口曲线。142的moving目标误差与固定C0诊断分开，不以离线loss代替控制收益。

最终曲线由CPU6924313写`monitoring/curves_CPU_6924313`，图在共享asset目录。实际查看图后写独立AI审阅sidecar（原summary中的pending字段是历史导出时状态）；不编造人类或全视频审阅。

补充实测：CPU6924831完成17秒，已导出1651步训练前缀与0/500/1000步验证点；三图已实际AI查看，sidecar在该曲线目录。1000步相对均匀Memory的clean动作loss +0.56%、光学−0.03%、程序化背景−0.26%，尚无额外控制收益证据。最高梯度尖峰step1093在两个旧对照也出现，检查在`monitoring/prefix1651_outlier_audit`，没有因此改变训练。

全40案例×3模型固定抽帧与结果图协议已经冻结并通过CPU6924652（实际22秒、四类别现有录像真实解码）。CPU6924673/6924674分别等待原控制/142调度后，读取实际生成的严格报告/验证接纳job ID，再提交CPU读者。不会新增GPU、策略、renderer或rollout。详细入口为`analysis/README.md`；未来完成后必须实际查看图与全部40张表，再写AI审阅sidecar，不把排队或抽帧脚本当作已审阅结果。

实际前2000更新覆盖已在CPU从日志核实：全部308个合格训练episode、1987个不同窗口；与原142验证窗口的71个episode零交集，2000样本顺序精确匹配冻结清单。记录为`monitoring/coverage_actual2000.json`。这是后训练拆分，不代表C0预训练没有见过相同数据；不能把更新、重复噪声或重叠窗口当成独立示范数。

只读CPU监控已运行，exec session为23066，记录在`monitoring/active_observer.json`和`watch_GPU6923618_20261110T100037Z.jsonl`。它每45秒查询同一Slurm作业并刷新当前状态，不提交或重启训练。不要再创建重复监控；如exec handle过期或查询暂时失败，重新查原GPU6923618的sacct，而不是把监控结束当作训练结束。该监控最长90分钟，GPU实际终态后自行退出；其代码修订只处理空状态解析，不改变任何实验源。

实际3500验证/locked文件已写出，记录`monitoring/milestone3500.json`。相对均匀Memory的clean动作loss +0.064%、背景−0.136%、官方光学+0.624%，仍很接近。自己的2500→3500 clean动作loss下降5.76%、背景下降15.88%，并未据此宣称平台期、选择早期checkpoint或自动延长5000预算。仍无新闭环成功率。

补充跨suite输入核对已完成，入口`monitoring/input_comparability_findings.md`：全部30个OOD与同task clean的已保存状态向量/proprio/指令完全一致。10个Sensor腕部hash有6同/4异，4异均Kitchen，但官方step/reset只显式腐蚀external。CPU6926558实际COMPLETED14秒，解码全部10对旧视频首帧并已实际AI查看：无明显腕部视角/对象位置变化，raw异组decodedMAE0.612/255、raw同组0.498/255，压缩近似不能恢复真实像素差或根因。没有因此改变camera增强、案例或renderer，也不继续为此重复GPU渲染；mjModel/动力学常量是否完全一致未据状态向量单独证明。无人类/完整视频审阅。

下一阶段先看真实配对结果与增损录像。对照背景增强clean9/10、OOD24/30；均匀Memory10/10、23/30。两项加权方法的复核优先门槛都要求OOD净增至少2、至少2个净正任务、clean不退；仅优先规则，不是显著性结论。旧40例已经多次暴露，不把它称为新的未见测试。不自动加seed、续训或扩大调参；整体目标尚未达到。
