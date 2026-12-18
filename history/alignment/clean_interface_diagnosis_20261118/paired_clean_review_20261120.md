# 32-token 接口与新动作头的 clean 排查

本次从逐案例 CSV 和 40 份对应 rollout 元数据复算结果。没有新增训练更新、GPU 作业或 rollout，也没有选择新 checkpoint。

## 同一个 checkpoint，只恢复动作头的视觉输入

| 动作 DiT 接收的视觉表示 | Clean | 固定 20 个验证窗口的动作 flow-matching loss |
|---|---:|---:|
| 学习得到的 32 个预测 token，完全代替原生 memory | 5/20（25%） | 0.057978 |
| H17 原生 784 个 token，零训练更新 | 20/20（100%） | 0.003233 |

15 个从失败变成功，分布在 8 个任务，5 个保持成功，0 个变失败。原 15 次失败均执行到 520 步上限。复核了任务、初始化 ID、随机数规则、指令、重规划长度和 checkpoint SHA。原完成记录另核验了物理初态、RGB 和 proprio 一致。每对执行不同动作以后，轨迹可以自然分歧。证据来自同一个训练 seed、20 个已暴露开发案例。[逐案例结果](../v69_native_regression/paired_clean_results.csv) · [完成核验](../v69_native_regression/completion.json) · [同窗 loss](../v68_interface_audit/findings.md)

## 视觉接口、动作头、部署各自查到了什么

- **接口。** 原生动作专家读 H17 的两个 latent 时间位置、两相机和每相机 14×14 的空间网格。替代路径从 H8/H17/H27 的当前空间位置读入，再经预测器将它们重编码成两组预测时段、两相机、每组每视角八个 token，并投影到 2048 维。它完全代替原 memory。视频前向仍含未来噪声位置。跨注意力 K/V 投影前的输入 RMS 约为原生 127.91、预测 32 路径 2.48。已有直接池化 32 诊断保留同通道坐标且 RMS 约 92.06，动作验证 loss 仍为 0.058964。接口替换导致回归的证据强，空间压缩、时间路由、表示尺度和动作头适配各自的贡献还未分离。[预测器和动作接口](../v66_arps/state.py) · [三路诊断](../v108_attention_diagnosis/interpretation.md)
- **训练。** 旧 32-token 实验载入发布动作 DiT，冻结约 1.63 亿个动作主体参数，只更新 475,136 个动作 Q/V LoRA 参数，另训练预测器、投影和视频 LoRA。20,000 次优化器更新有日志和参数变化证据。原计划要求从头训练完整动作头，这个分支没有实现该范围。之前表现好的 warm baseline 同样用动作 LoRA，但保留了原生视觉输入。全量 142 个验证窗口上，旧的无对齐／当前对齐／未来对齐三组动作 loss 约为 0.0635／0.0605／0.0618，旧 warm baseline 为 0.00429，退化在离线验证中也存在。[训练配置](../v67_arps/runtime.py) · [验证对比](../v68_interface_audit/validation_and_training_comparison.json)
- **推理。** 已有严格 checkpoint 恢复、40 段首个 8 步动作块精确复现、移除训练教师和监督头、动作归一化与位置索引、4 步采样、8 动作重规划，以及 counter、cache、RNG 重置的通过记录。有限输入上的完整视频前向 train/eval 结果也一致。这些检查没有复现足以解释整体 clean 回归的部署错误。[推理审计](../v68_interface_audit/audit_result.json)

## 同清单上的独立模型对比

| 设置 | 无对齐 clean | 当前对齐 clean | 未来对齐 clean |
|---|---:|---:|---:|
| 旧 32-token + 发布头 LoRA，20k | 5/20 | 12/20 | 10/20 |
| 保留原生 784 + 发布头 LoRA，独立 5k | 20/20 | 19/20 | 20/20 |

这两行权重、预算和读出有差异。只有前述同一 checkpoint 的恢复实验隔离了闭环动作输入的替换。[旧 32-token 逐案例](../v67_arps/results/rollouts.csv) · [原生基线逐案例](../v100_native_relation_evaluation/full_results/rollouts.csv)

后来的独立模型确实从头训练了一个 654 万参数的完整动作头。它读取 H8/H17/H27 的全部 2,352 个 token，冻结 C0，使用 clean LIBERO-10。它在同一批开发案例上 clean **18/20**、OOD **20/120**，原生无对齐 5k 基线为 **20/20**、**65/120**。全部 120 个 OOD 配对中，新头新增成功 3 个、丢失 48 个。两条 clean 失败是 `clean_t08_i08` 和 `clean_t09_i08`，均有效执行到 520 步，旧录像显示有部分正确的多阶段进展。两套模型的架构、输入和训练设置同时不同，无法用这一比较确定单个因素的贡献。完整 142 窗验证 loss 到 10k 为 0.065346，到 20k 回升至 0.070304。[完整配对](../v112_fresh_head_evaluation/full_results/matched_native_comparison.md) · [验证曲线数据](../v111_scratch_multilayer_head/validation_measured.csv) · [两条失败画面](../v112_fresh_head_evaluation/clean_video_review/findings.md)

**决定。** 停在旧 32-token 和独立新头的现有 checkpoint，原生视觉通道和发布动作专家继续作为参考。这次不增加任何训练步数。复核时这两个分支无待运行或运行中的训练作业。此前独立的原生接口实验按其已有固定预算保留。
