# 锁定终点的模块参数变化（CPU实测）

读取共同10k与三个15k checkpoint；336个FP32张量、8,160,256参数，全部来源SHA和已有指纹一致。对比是完整5000步后的累积轨迹差，包含主损失与AdamW的交互，不能解释为单独辅助梯度。

| 候选减对照 | 测量 | 模块 | 差值RMS | 差值/对照更新L2 |
|---|---|---|---:|---:|
| weight_001_minus_matched_native | grouped_parameters | action_query_lora | 4.41894e-05 | 0.0661495 |
| weight_001_minus_matched_native | grouped_parameters | action_value_lora | 4.60975e-05 | 0.0709527 |
| weight_001_minus_matched_native | grouped_parameters | bridge | 4.88566e-05 | 0.0890268 |
| weight_001_minus_matched_native | grouped_parameters | video_lora | 8.44643e-05 | 0.0869819 |
| weight_001_minus_matched_native | grouped_scale1_LoRA_products | action_query_lora | 2.65109e-06 | 0.0718015 |
| weight_001_minus_matched_native | grouped_scale1_LoRA_products | action_value_lora | 2.03641e-06 | 0.0754707 |
| weight_001_minus_matched_native | grouped_scale1_LoRA_products | video_lora | 4.48934e-06 | 0.0947586 |
| weight_01_minus_matched_native | grouped_parameters | action_query_lora | 0.000159653 | 0.238993 |
| weight_01_minus_matched_native | grouped_parameters | action_value_lora | 0.000352352 | 0.542336 |
| weight_01_minus_matched_native | grouped_parameters | bridge | 0.00039871 | 0.726532 |
| weight_01_minus_matched_native | grouped_parameters | video_lora | 0.000858021 | 0.883595 |
| weight_01_minus_matched_native | grouped_scale1_LoRA_products | action_query_lora | 9.19189e-06 | 0.248951 |
| weight_01_minus_matched_native | grouped_scale1_LoRA_products | action_value_lora | 1.29571e-05 | 0.480199 |
| weight_01_minus_matched_native | grouped_scale1_LoRA_products | video_lora | 4.59616e-05 | 0.970134 |
| weight_01_minus_weight_001 | grouped_parameters | action_query_lora | 0.00014917 | 0.223379 |
| weight_01_minus_weight_001 | grouped_parameters | action_value_lora | 0.000337191 | 0.516953 |
| weight_01_minus_weight_001 | grouped_parameters | bridge | 0.000370336 | 0.672463 |
| weight_01_minus_weight_001 | grouped_parameters | video_lora | 0.000794661 | 0.811963 |
| weight_01_minus_weight_001 | grouped_scale1_LoRA_products | action_query_lora | 8.58773e-06 | 0.232529 |
| weight_01_minus_weight_001 | grouped_scale1_LoRA_products | action_value_lora | 1.18729e-05 | 0.439633 |
| weight_01_minus_weight_001 | grouped_scale1_LoRA_products | video_lora | 4.23827e-05 | 0.886923 |

分母为对照15k减共同10k；因此高权重减低权重那组的分母是低权重自身更新。B@A是在FP64中计算的数学有效权重差，scale1；桥接器直接用其原始参数变化。不同模块的绝对范数不能当作重要性排名，LoRA因子范数与有效矩阵范数也不能混用。

本结果不证明BF16特征、输出动作或任务成功率变化；不改变当前固定开发评测。0新增训练/GPU/模型/仿真调用，0Shared写入，原checkpoint保持不变。

[完整逐张量数据、原始范数与来源](summary.json)。
