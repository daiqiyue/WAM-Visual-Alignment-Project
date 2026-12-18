# 固定语义读出与教师目标的可拟合性：只读检查

读取同4个clean训练窗口、4个固定噪声/窗的完整C0实际readout输入；只保存第一条实际action memory的LayerNorm后紧凑特征和真实监督目标。全部8初始memory必须等于H17，并逐点复现已完成v76起点auxiliary。0优化器更新、0闭环；模型、原推理精度、gain、教师及head不改。

CPU求解固定FP32参数连续线性映射、零均值和范数预算下的乐观MSE参照。该参照不等于BF16真实算子的严格界，也不保证神经网络可学习；MSE不是训练的SmoothL1+cosine，更不是控制成功率。全部时刻/视角/窗口保留。四窗口多噪声及patch不是独立示范。

[GPU计划](plan.json) · [预锁CPU指标](analysis_plan.json) · [实际状态](status.json)。只在已分配H200计算，CPU谱分解由独立CPU作业执行，Shared cap400GB。原v72三组主训练不改；不自动提交任何后续训练。
