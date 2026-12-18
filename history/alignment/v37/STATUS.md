新增复用诊断（2026-11-15T18:10:20.663529+00:00）：全部10个clean任务的双组固定帧拼图已AI查看；同长度前200步夹爪切换scratch119次、warm31次。成功任务也有高切换，原始阈值前置信度未保存，不能据此认定归一化错误或失败根因。0训练/0新rollout。[完整证据](diagnostics/clean_review_v1/findings.md)。修复后的v44两组16更新已获得GPU并正在运行，尚未通过恢复资格。

# Completed：20k 模型和固定 40 条开发闭环

训练、独立恢复/来源核验和全部 40 条新 rollout 均已完成。clean 5/10、光照 4/10、背景 0/10、传感器 1/10，OOD 5/30。复用 warm_reference 同案例 clean10/10、OOD17/30；架构/初始化不同，不构成对齐效果。新评测分配 1.66833 GPUh，真实策略失败保留，没有成绩驱动重跑。

[完整闭环结果](evaluation_findings.md) · [40 条新 +40 条参考逐案例](results/rollouts.csv) · [完成证据](evaluation_completion.json)。v42 的 50k 时长检查独立记录，不改本阶段结果。

以下保留历史快照。

---

# 原完整随机动作头20k已完成并独立核验

固定142窗FM0.087657，308 episodes/17788不同窗口。15k→20k降14.79%，62/71验证episodes改善；训练充分性仍未证明。固定40开发评测首分片7085513已RUNNING，完整成功率未汇总。只依据clean证据，另用v42独立入口准入原配置50k；原v37 checkpoint/评测/源码不改写。

[v42审阅与真实归档修复](../v42/README.md) · [20k核验](endpoint_20000_verified.json)

以下保留历史快照。

---

# v37 最新：10k已完成并核验，15k训练已运行

10k端点7078911 COMPLETED 0:0，7057 GPU秒；独立CPU7078912核对锁定/latest的全部参数、优化器、RNG、实际10000更新覆盖和原生动作采样通过。308个训练episodes、9452个不同窗口。相同142验证FM：5000=.134578774，10000=.111954215，−16.8114%，中途非单调，未证明平台或闭环收益。15k的7078913已实际RUNNING，20k等待其核验。

[实际全程曲线](learning_progress.md) · [10k完整核验](endpoint_10000_verified.json) · [实测里程碑](milestone10000.json) · [后续执行器](continuation_status.json)

另经独立决策启动v38 Theia同架构匹配训练，不继承本分支参数，不改变本分支冻结计划或自动执行范围。Theia原来仅500步，不能拿另一条warm架构20k结果代替它。当前先到5k作同142窗口审阅；见[匹配方法](../v38/README.md)。本分支20k后40开发案例仍按原协议执行。

以下保留此前阶段进度，运行状态只描述当时。

---

# v37 实际状态

原5000 checkpoint CPU核对completed，来源/源码/初始化/优化器/RNG与历史锁定值匹配，308 train/71 validation episodes无交叉。

GPU恢复资格7078666 COMPLETED 0:0，468分配GPU秒：16次主更新，另两次下一更新恢复探针不计入主更新。全部参数、优化器、RNG、损失精确复现，原生四步采样8×7动作块重复一致。独立CPU核验7078861 COMPLETED 0:0，101 CPU分配秒；锁定/latest和实际累计5016个更新的窗口覆盖全部通过。

主训练7078911已RUNNING，直接恢复原5000文件，实际日志已超过5000。前16条更新逐字段精确复现资格运行，证明没有从资格5016开始或跳过窗口。[实际更新](outputs/baseline10000_attempt0/multilayer_baseline/seed0/updates.jsonl) · [首16步核验](outputs/baseline10000_attempt0/multilayer_baseline/seed0/qualification_prefix_exact.json)。

固定10000/15000/20000端点尚未完成。独立CPU核验7078912/14/16与后两段GPU7078913/15等待前段afterok成功；pending不能算完成。第一段status中的step是累计更新计数，新增主更新为step−5000。

完整142窗口原5000动作FM验证0.134579；独立资格5016为0.154365。16步后未改善，且资格不是主曲线，不能把它当平台或收益。原20窗口后期改善的证据保留，两种验证范围不混接。

不加入新教师、不改原架构或学习率、不使用Plus图像/扰动。v36另160条开发评测已完成并保留，v37新闭环尚未运行。共享目录最近240.15GB/400GB，每次checkpoint保存前核查。

[冻结计划](training_plan.json) · [独立5016核验](endpoint_5016_verified.json) · [作业](jobs.json) · [v36已完成结果](../v36/closedloop_review.md)


## 本轮新增实测与已启动后续流程

部署检查7079402 COMPLETED 0:0，262 GPU秒、0更新/0rollout：原生动作与实际Policy逐位相同，IPC逐位相同，完整head参数未变，counter/cache/RNG重置通过。旧5000学习曲线CPU7079568 COMPLETED 0:0、104 CPU秒，原始5000更新与20/142窗口两种验证范围分别展示：[学习曲线](learning_progress.md)。

同一142窗口的6000验证已测，动作FM从0.134578774降到0.129024709，−4.127%；只是一个新增验证点，不代表收敛或控制改善。[原始证据](milestone6000.json)。

40条新开发案例及40条旧20k只读参考已固定，完整初始状态、任务/类别和参考SHA对应核对通过。CPU执行器7079734已真实RUNNING，会等待20k完整核验后先10例、再30例并汇总。新闭环仍not run；不新增教师/策略训练、不重跑旧正式结果。[冻结流程](continuation_plan.json) · [实时观察](continuation_status.json) · [固定案例](closedloop_protocol.md)。
