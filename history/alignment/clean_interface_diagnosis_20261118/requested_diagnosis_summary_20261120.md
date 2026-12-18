# 低 clean 成功率排查：本次复核

本次只读既有代码、日志、逐案例结果及 Slurm 状态；没有提交新训练、扩大训练预算或重复 rollout。旧失败 learned32 分支不续训。此前另行授权、仍在运行的 native784 三组固定预算实验不是 learned32 续训，不能混为已暂停或已完成。

主要定位：新接口完全替换了原动作头熟悉的视觉表示，而动作头只做有限 LoRA 适配。没有证据支持仅靠继续增加旧分支训练步数解决问题。

## 1. 同一权重的直接证据

重新从 paired_clean_results.csv 统计了全部 20 个唯一案例、10 个任务，checkpoint SHA 均为 908b2c731b1b68abd603928c18a9304c05d3736213ab5580c557f7b47ae89184。

| 同一 checkpoint 的动作输入 | Clean | 固定 20 验证窗口 action FM |
|---|---:|---:|
| learned32 完全替换 memory | 5/20（25%） | 0.057978 |
| 零训练更新，恢复原生 H17 / 784 tokens | 20/20（100%） | 0.003233 |

15 个案例从失败变成功，反向 0 个；起点与随机数规则配对，执行后的物理轨迹自然分歧。该结果来自一个 seed 的已暴露开发案例，不代表总体 clean 必然达到 100%。它证明的是接口恢复，不是 alignment 收益。

逐案例 CSV SHA256：97673cccce34698a026e9f4a9b77631637d579ecca21ba497bd6d21f4b40219d。

## 2. 实际接口与训练范围

原生 memory：2 个 latent 时间位置 × 2 相机 × 14 × 14 = 784 tokens，并保留原多层残差读取。视频前向本来已有 future-noise 位置。

失败接口：v66_arps/state.py 从 H8/H17/H27 选当前槽，经三层预测器生成 2 未来组 × 2 相机 × 8 queries = 32 states，512→2048 投影后完全替代原 memory，没有原生旁路。current 槽可以通过视频 attention 与 future-noise 槽交互，不能描述为整个视频没有未来位置。

v67_arps/runtime.py 明确使用 action_update='lora'。约 163.07M 动作主体参数冻结，只训练 475,136 个 Q/V LoRA 参数，另训练预测器、投影和 video LoRA。**这没有实现当时要求的完整从头训练 action head，是需要纠正的实现范围差距。** 原生好基线也用 LoRA，因此不能把 LoRA 本身单独认定为根因。

表示送入 K/V 投影前的 RMS：原生约 127.91，learned32 约 2.48。全部 8 reader × 4 采样步的归一化 attention entropy 均值：原生 0.564566，learned32 0.995111。新输入读取更接近均匀混合，但仍可能包含观察信息。直接池化 32 的 entropy 0.692562、FM 0.058964 也差；不能据此认定单独放大尺度、锐化注意力或增加 token 就是修复。空间压缩、时间路由、表示坐标与训练范围的贡献尚未逐一隔离。

## 3. 推理是否有工程错误

已有实际检查通过：20k optimizer 计数及应训练参数变化、严格 checkpoint 恢复、40 段首动作 chunk 精确重放、移除 loss-only 教师后动作一致、动作归一化与位置、4 步采样、8 动作重规划、counter/cache/RNG 重置。有限的完整视频 train/eval 检查也一致。该证据不支持部署协议错误是主要原因，不能扩大为全代码绝无错误。

独立原生接口 5k 三组的既有 clean 为 none 20/20、current 19/20、future 20/20；它们权重不同，不能当成同权重干预，也不能称为 alignment 带来的恢复。

## 4. 后续独立全参数动作头的当前事实

v111 是另一套真正从头初始化、全参数训练的 6,538,088 参数多层动作头；读取 H8/H17/H27 的全部 token。20k 训练和独立 CPU 恢复核验已完成，不能与旧 learned32/163M 发布头混称。

其完整 142 窗验证 FM：5k 0.077871、10k 0.065346、15k 0.070087、20k 0.070304。20k 比 10k 回升约 7.59%，不支持自动再加步数。该头的 clean 尚没有有效分数：两次基础设施错误均发生于任何策略动作之前，其中 H200 尝试的 RGB/proprio 完全相同，但完整模拟器状态最大差约 1.92e-14 触发严格字节检查；没有放松检查，也没有记成策略失败。恢复评测 7183545 当前 PENDING，不能报作成功率。

## 决定

保持失败 learned32 分支停止续训，不增加预算。可靠对照继续使用原生 memory；新完整动作头先取得有效 clean 部署与闭环证据，再决定是否值得做后续训练或 OOD 对比。不能用接口恢复冒充视觉对齐收益。

证据入口：consolidated_findings_20261119.md、../v68_interface_audit/findings.md、../v69_native_regression/paired_clean_results.csv、../v108_attention_diagnosis/interpretation.md、../v111_scratch_multilayer_head/validation_measured.csv、../v112_fresh_head_evaluation/early_clean/physics_recovery/failure_7183061.json。
