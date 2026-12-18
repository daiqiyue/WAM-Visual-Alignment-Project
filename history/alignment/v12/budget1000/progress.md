# Current: all60 results valid; GPU job TIMEOUT after commits

See [completed_findings.md](completed_findings.md) for the authoritative completed-result audit. The execution snapshot below is historical.

# v12：固定1000步匹配对照，真实闭环评测进行中

原2000步计划因新节点实测吞吐不足，在预先指定的1000步checkpoint及验证完整保存后按预算停止。Slurm6869745是CANCELLED，分配2587秒（batch/extern2590秒）；不能写成完成2000。1000步权重、优化器和原日志保留。停止/选例决定在读取新验证数值或任何新rollout前按费用作出，原decision.json与哈希保留。

当前比较Video-memory consistency与Action visual-readout consistency，均seed0、1000次更新，独立原始C0初始化，相同head/bridge/LoRA、LR1e-5、0.5clean+0.5aug动作FM、clean视频FM、相对MSE系数0.1与原v8增强。改变对齐空间也改变实际梯度路径/强度，不能把系统差异仅说成层位的因果效果。C0见过libero_all；后训练只有固定LIBERO-10划分。

CPU6870147完成87秒：两模型均308训练episodes/999窗口，同一初始C0/head哈希、相同参数形状、有限权重及优化器；固定20验证窗口/10独立episodes逐项身份相同。旧memory权重确实保存在step_01000_validation_locked.pt，新方法在step_01000_locked.pt，没有重训控制模型或读取2000权重冒充1000。两个checkpoint哈希在control1000_plan.json。

1000步验证：memory clean FM0.00356694、aug FM0.03737374；readout clean FM0.00349078、aug FM0.03306067，均值分别低2.13%和11.54%。不过按10个episode配对，clean仅3/10改善、aug仅4/10改善；描述性episode重采样95%区间分别[-21.03%,+34.91%]和[-32.37%,+12.10%]，均包含0。少数episode驱动均值，不能称普遍离线改进，更不是OOD收益证明。只有0/1000两个验证点，不能判断平台期。两种auxiliary空间不同，不横向排名其MSE。

![真实验证曲线](figures/validation_matched1000.png)

闭环计划为两模型各30例：每任务clean1例、两类OOD各1例，共10clean+20OOD（光照7、背景6、传感器7），全部10任务覆盖。同一预GPU metadata-only fallback，未按成功/动作变化挑选；源协议sha 00624c19be0ae359a01883e9ce9e574c17a64b4c3d999b31b4b4577c95556f02。旧已暴露开发子集，不是完整LIBERO-Plus或新正式测试。新60条均为这两个1000步checkpoint的首次本协议评测；旧2000/4000、v3正式与140预留案例不改。

评测6870164已核实RUNNING；CPU终审6870165等待其结束。当前提交记录快照：{"memory_consistency": {"state": "running", "committed_trials": 29, "planned_trials": 30}, "action_readout_consistency": {"state": "not_run", "committed_trials": 0, "planned_trials": 30}}。已有memory模型实际CUDA恢复336个训练参数逐项完全相同，native IPC动作等价检查通过；完整两模型起点/输入、counter/cache/RNG/action trace审计待全部案例完成。新方法闭环成功率尚不可用，不根据局部结果改案例或重跑真实520步失败。

当前预算：先前v10/v1111737秒+v12烟测359秒+原部分训练2587秒+本次评测硬上限3240秒，最大17923秒（考虑batch多3秒亦低于18000）。未提高5GPU小时上限。放宽同一个pending作业的指定节点限制后在H100节点011-13-0启动，保留排除列表、资源上限和同一jobID，没有重启或更改其他项目作业。CPU绘图6870324完成10秒，验证配对CPU分析无GPU。

另一个独立CPU来源核查已完成：原始stove demo_1与训练episode6的279帧动作在明确夹爪编码转换后完全对应，但原始47D世界状态与LeRobot当前观察/RGB尚未建立精确对应。它没有产生或进入任何训练pair，不影响本轮策略。数据侧证据见../../counterfactual_data_audit/findings.md。

下一步只完成并审计这60条配对闭环，报告全部收益/退化案例、clean/OOD分组与实际费用，再决定是否值得进一步训练或换一种alignment。当前“可信OOD接近clean”目标仍未达到。没有人类审阅声明。
