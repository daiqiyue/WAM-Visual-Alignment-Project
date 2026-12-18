# 新候选全数据训练与闭环协议（未准入训练）

仅改变外部相机绝对Theia对齐loss的空间权重，原C0 native动作基座/动作LoRA/视频LoRA/八层残差读取/H17/教师/LR/损失系数保持。当前与压缩未来组共享外部motion图，腕部全1；不改变原RGB输入，不添加未来信息到动作输入。

通过全部资格和真实Policy/IPC部署检查、代理审阅曲线后，独立从C0训练20k，不继承任何16/512小样本权重。四段5k/10k/15k/20k，每段需独立CPU完整恢复与episode覆盖审计后继续；LR1e-5、batch1/accum1、动作+视频FM及Theia0.1保持。吞吐/资源实测记录，不另加GPU小时软限，遵守Slurm和400GB共享硬限。

308训练episodes、71独立验证episodes/142固定窗口。20k预计覆盖17788不同窗口，按绝对更新索引原sampler取样。每1000步固定离线验证、保留所有原始点，最终checkpoint预锁20k，不能看OOD选择。

闭环固定旧140开发案例：20clean+120OOD（光照/背景/传感器各40）。复用已经验证的无对齐和均匀Theia20k共280条控制，初始物理状态/RGB/随机规则配对，之后轨迹可以自然分歧。新候选先完成20条基础设施检查后无论成功多少都执行其余120条；真实step-limit失败不得重跑。

主要比较motion与均匀Theia，同时必须报告更强无对齐控制，不能只因超越Theia而声称超越baseline。只是一seed、已暴露的Long视觉开发子集，七类环境兼容检查不代表七类策略成绩，不能称完整LIBERO-Plus。三seed/未见final及更长预算不自动执行。

[不可改写训练执行协议](main_execution_plan.json) · [资格门槛](main_gate_rule.json) · [评测执行协议](evaluation_execution_plan.json) · [CPU覆盖与控制来源核验](main_preflight_completed.json)。
