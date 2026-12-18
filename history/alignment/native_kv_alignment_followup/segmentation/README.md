# 同一科学协议的两段执行

授权、16步GPU资格、旧正式结果和原`execution_plan.json`均不改写。
原5000步长作业仍未开始时，仅为准备替换而被暂时挂起；实际作业链始终以
上一级`submission.json`和本目录`actual_handoff.json`为准，不能将挂起或排队算成训练。

## 为什么拆分

4小时请求持续受PACE的GPU运行分钟额度和排队优先级限制。改为同一作业号的两次
最多90分钟分配，第一段在总step12500写完整checkpoint后自重新排队，第二段恢复到15000。
真实Slurm CPU试验`7261953`已经完成两次分配，依赖审核`7261954`确认afterok只在第二次完成后生效。
这不是两组新模型，也没有减少、增加或重新编号科学更新。

## 更新与恢复

- 候选保留总5000次新更新：已有资格16次、第一段2484次、第二段2500次。
- 完全保留原更新函数、5000条有序样本、噪声种子、损失、优化器、精度、验证点与最终15k选择。
- 保存视频LoRA、八个bridge、原动作Q/V LoRA的所有FP32可训练参数、完整AdamW和Python/NumPy/Torch/CUDA RNG。
- 边界额外执行一次12501更新，记录所有参数、优化器和RNG的完整SHA后丢弃，恢复12500。
- 第二次真实GPU分配重新建模并重新加载冻结教师。首个保留的12501更新必须逐项loss及完整state SHA都等于探针；失败就停止，不能放宽为近似一致。
- 探针额外GPU调用和教师编码成本单列，不算新增训练样本或保留步数。
- 第二段完成后，独立CPU检查两份checkpoint、全部5000个有序日志与coverage，再开放原20clean/120Plus开发评测。

`segment_cpu.py`的9步连续训练与4+保存+冷建模+5步CPU夹具只检验执行实现；不是Cosmos训练或真实跨GPU恢复的替代证据。

## 固定比较范围

无对齐臂已真实通过与历史匹配对照的17步逐值前缀和非零AdamW恢复。依照既定复用规则，使用原15k终点及140个已有开发rollout；不重复分母、不称新seed。
新增对齐候选仍从v184的10k模型及AdamW出发，保留原生784-token，不是失败32-token分支续训或从头训练完整动作DiT。

样本覆盖仍为308条clean训练episodes、4880个不同窗口；与v184上一训练段的RGB窗口相同，新增的是噪声与KV监督，不能称扩大图像覆盖。
所有验证与开发结果保留；固定15k终点，不能看Plus分数选checkpoint。
无测试风格增强，无真实未来教师输入策略，无新增在线教师。

## 证据入口

- `requeue_lifecycle_verified.json`：真实CPU自重新排队与依赖行为。
- `cpu_exact_resume_verified.json`、`admission.json`：实际CPU准入，未出现前不能称通过。
- `../segmented_plan.json`：在CPU准入中生成的新执行哈希，继承全部原科学字段。
- `actual_handoff.json`：仅本实验的未开始长作业被替换，原依赖已安全改接。
- `boundary_<job>.json`：实际12500边界与被丢弃12501探针，未生成前不能称已恢复。
- `../training/GPU_<job>_attempt_*/cold_next_update_verified.json`：真实跨分配精确恢复。
- `../training_verified.json`和`../development/summary.json`：训练完成和新控制结果的独立证据。

checkpoint/rollout保存在团队Shared资产目录，代码与日志在个人工作区。额外12500恢复点约90MB计入原800MB试验资产上限；每次保存继续核查全Shared400GB硬限制。
