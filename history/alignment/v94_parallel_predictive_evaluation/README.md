## 2026-11-19T03:34:27.349425+00:00 三组固定5000训练及独立CPU核验完成；clean评测作业已启动

三组共15000保留更新，均308clean训练episodes/4877不同窗口，共同初始化一致，最终完整FP32 optimizer/RNG checkpoint及GPU读回通过。GPU7164001/7164002/7164003均COMPLETED0:0；独立CPU7164004完成六checkpoint压缩/解压SHA、来源与覆盖验证。完整142窗口/71独立验证episodes动作FM初始0.004338924，最终none0.004306004/current0.004289339/future0.004304935；尚无新控制收益。训练合计7.3922 H100分配小时，含加载/验证/IO/扫描/保存，不是纯更新耗时。CPU7166032实际完成三张PNG/PDF学习图，已查看，原始标量与实际点保留。

容量CPU7164498已通过：Shared 397,051,189,248B，加评测/日志预留2.15GB仍低于400GB。clean GPU7164499/7164500/7164501已在原H100节点启动，当前staging/startup；实际5000部署/renderer/IPC仍待回执，0新增已计分rollout。汇总CPU7164746等待。OOD未提交，先审阅clean；未追加训练或重跑旧结果，整体OOD接近clean目标尚未达到。[训练、曲线与限制](/path/to/Conv_AI/alignment/v94_parallel_predictive_evaluation/learning_all5000/findings.md) · [独立CPU主回执](/path/to/Conv_AI/alignment/v93_parallel_predictive_main/completed.json)。

# v94：新独立预测读取策略的固定5000部署与开发检查

当前：执行代码已实现并冻结；真实CPU契约与并发容量测试完成。三组训练仍RUNNING，容量准入和三个clean作业PENDING依赖。**实际GPU部署、renderer资格、IPC、新clean/OOD成功率均未完成，不能以排队算完成。** 本阶段没有提交新训练或增加训练步数。

## 固定协议

只读取v93三组全新C0、共同初始化、固定5000完整checkpoint；必须先有三组训练全部完成和独立CPU核验，不能加载1000分析点或寻找latest。原始784 memory、原动作位置/归一化/八步重规划保留；独立32状态读取支路在执行时保留。冻结V-JEPA2及监督头只用于训练，执行移除。不是从头完整action head。

主训练前已锁定的140案例/模型来自旧已暴露LIBERO10/Long开发子集：20clean、光照40、背景纹理40、传感器40；policy seed7，初始化7/8。不称完整LIBERO-Plus或未见final，不改v3/v4/旧正式结果，不按新OOD选checkpoint。

执行优先级：三个模型各20clean，共60条；先审阅是否保住原clean能力，再决定能否准入同一锁定清单剩余360条OOD。`OOD_admission.json`默认不存在，代码拒绝提前运行OOD。不能因结果不佳换任务、checkpoint或把真实超时失败算基础设施问题。

## 已执行与待执行

- CPU7164277：实际140案例/hash/任务和扰动计数已通过；仅元数据/源码契约，不是GPU推理验证。原回执CPU_completed.json保留。
- CPU7164473：真实并发子进程竞争、第二写者拒绝、超容量拒绝、失败写者保留租约、symlink不重复计费已通过。[实际回执](execution_CPU_verified.json)。
- CPU7164498：afterok主训练独立CPU7164004和上述CPU测试，重新实测整个Team Shared容量后准入；当前PENDING。
- clean GPU7164499/7164500/7164501：none/current/future，均依赖容量准入。请求已验证类别的H100节点，每项先做同allocation四次严格零动作reset，再真实恢复5000权重、移除loss-only头动作一致和IPC，再开始实际20条clean。当前PENDING，0新增完成rollout。
- OOD：not run，未提交，无新成功率。不会自动续训。

完整GPU部署仍可能暴露代码或环境问题；CPU通过不替代该项。基础设施失败独立归档，未完成trial须先核查实际进程和租约再恢复，不静默重跑。已完成的真实step-limit失败不重跑。

## 容量和来源

训练和旧checkpoint全部保留。所有新模型/图像/录像资产在Shared；个人scratch仅代码、小型报告和日志。训练结束后整体再扫描，新增评测资产上限2.1GB，加日志保守预留2.15GB，整个Team Shared不超过400,000,000,000B。每trial预留224MB、最多四个同时写入，跨进程锁；失败租约不按时间自动回收。扫描只用于容量准入，不再每条trial遍历整个Team目录。若其他工作在Shared新增大文件，应先重新扫描准入，不能假定本次预留能约束其他写者。

执行计划SHA `f411fa8cdbc21ee542d535373fbf9cfb02f73ead23a8a8c05e97e9f3ab2d24b3`；所有已知依赖99个来源固定。主评测协议SHA `3da63ce374306af5913140790583274f393c64ddffb6f9ef1616f57967f105db`。

[执行计划](execution_plan.json) · [实际作业与提交回执](jobs.json) · [1000步真实验证分析](learning_at1000/findings.md) · [主训练](../v93_parallel_predictive_main/README.md)。
