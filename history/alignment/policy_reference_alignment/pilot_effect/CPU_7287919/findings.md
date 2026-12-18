# 16步真实参数变化检查（CPU）

固定common10k、原生16步与两组新16步checkpoint，全部336个FP32张量/8,160,256参数的SHA及指纹通过。
仅核查已加入的约束和对齐是否影响实际注册参数；不是控制收益或充分训练证据。

| 对比 | 模块 | 不同元素数 | 参数差RMS | 参数差/原生16步更新L2 |
|---|---|---:|---:|---:|
| reference_control_minus_native16 | video_lora | 3335725/3440640 | 2.02017e-06 | 0.0658604 |
| reference_control_minus_native16 | bridge | 4242853/4244480 | 2.1585e-06 | 0.0734197 |
| reference_control_minus_native16 | action_query_lora | 196551/196608 | 2.56351e-06 | 0.0804269 |
| reference_control_minus_native16 | action_value_lora | 278471/278528 | 2.3088e-06 | 0.0697337 |
| reference_and_KV_minus_reference_control | video_lora | 3336317/3440640 | 3.07237e-06 | 0.100164 |
| reference_and_KV_minus_reference_control | bridge | 4243042/4244480 | 2.31385e-06 | 0.0787038 |
| reference_and_KV_minus_reference_control | action_query_lora | 196567/196608 | 2.67618e-06 | 0.0839619 |
| reference_and_KV_minus_reference_control | action_value_lora | 278483/278528 | 2.50427e-06 | 0.0756375 |
| reference_and_KV_minus_native16 | video_lora | 3336179/3440640 | 2.69127e-06 | 0.0877392 |
| reference_and_KV_minus_native16 | bridge | 4242721/4244480 | 1.67347e-06 | 0.056922 |
| reference_and_KV_minus_native16 | action_query_lora | 196535/196608 | 1.74049e-06 | 0.0546057 |
| reference_and_KV_minus_native16 | action_value_lora | 278463/278528 | 1.72818e-06 | 0.052197 |

这些是FP32 LoRA因子/bridge原始参数的累积轨迹差，不是有效B@A矩阵、BF16表示或动作变化。不得据此选择新参数或宣称OOD收益。固定5000及全部开发案例计划保持。
