# 固定语义读出：实际目标与理想连续映射范围

完整C0、4个clean训练窗/16噪声观察；实际readout输入及auxiliary逐项复现已完成v76起点。0优化器更新、0闭环。

| 时间 | 相机 | 原BF16 MSE | 连续映射MSE | 理想连续MSE下界 | 范数约束活跃比例 |
|---|---|---:|---:|---:|---:|
| current | external | 0.530479 | 0.530482 | 0.000000 | 0.0% |
| current | wrist | 0.601119 | 0.601107 | 0.000000 | 0.0% |
| near_future | external | 0.356351 | 0.356352 | 0.000000 | 0.0% |
| near_future | wrist | 0.360234 | 0.360237 | 0.000000 | 0.0% |

Ideal continuous FP32-parameter norm-ball MSE floor, computed inFP64. Not a bound on BF16 quantized output, neural attainable features, or trained SmoothL1+cosine loss. Four training windows, not16demonstrations or1024independentexperiments; no OOD control result.

下界允许每个patch任意选择符合LayerNorm范数的输入，是乐观几何参照；有空间不证明模型能学会。
原BF16与连续参考差异不能独自证明BF16是训练问题根因。MSE不是原辅助loss，不能将此下界称为总loss平台。
全部时间/相机/窗口和patch记录保留，不据本分析自动更改教师、head、精度、gain或主训练。
