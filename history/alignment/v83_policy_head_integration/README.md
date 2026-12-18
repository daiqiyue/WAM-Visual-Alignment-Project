# 完整动作头真实策略接入：已GPU/CPU核验，尚未训练

UTC 2026-11-18T20:35:29.888689+00:00。GPU7161728与独立CPU7161729均COMPLETED0:0。此轮0优化器更新、0新增rollout、0新训练模型；不声称clean或OOD获得改善。

## 实际回答的问题

原32-token分支只训练action LoRA，尚未完成完整或随机初始化头训练。v82已实现保持原BF16计算的FP32主参数头；v83把它实际接入旧learned32与native784_residual8策略。保留原视频future-noise位置、现有reader、原位置/归一化/采样，反向只用固定clean训练episode190:frame12。

- 两接口各参考/随机初始化，共4条件，完整头163,548,680参数可训练。四个实际C0视频LoRA初始化哈希完全相同；原参考native头哈希也相同。
- 参考完整头的8个固定验证动作输出与接入前逐元素完全相同；随机头实际forward finite，不代表已学会控制。
- action loss真实反传至完整头、对应reader/状态预测器和视频LoRA；原video loss也反传至videoLoRA。梯度FP32且finite，参数未做训练更新。
- 4次完整可训练策略在RAM序列化；临时改动新实例head/video/reader后参数、RNG和动作精确恢复。只有step0空AdamW状态；非零momentum恢复仍未测试。
- 错误初始化/接口、优化器参数顺序和dtype均在复制前被拒绝。CPU小fixture另验证源码、缺失参数、非有限参数拒绝。

## 原始单样本梯度（仅作连通性记录，不作性能排名）

| 接口 | 初始化 | full头参数 | action→head L2 | action→video LoRA L2 | 恢复 |
|---|---|---:|---:|---:|---|
| learned32 | reference | 163548680 | 4.26953 | 0.000653176 | passed |
| learned32 | random | 163548680 | 6.79484 | 0.00176094 | passed |
| native784_residual8 | reference | 163548680 | 0.393459 | 0.00140626 | passed |
| native784_residual8 | random | 163548680 | 107.441 | 0.0658944 | passed |

4个验证窗口属于2个独立验证episodes。没有新增闭环成功率；历史7500 native匹配组clean各20/20，OOD无对齐64/120、当前66/120、未来68/120，区间跨0，原结论不变。已暴露开发子集不是完整Plus或未见final。

## 错误、修正及资源

1. 静态复核发现新probe把learned32 action_loss的(loss,states)当标量；修正诊断解包，原GPU7161584在staging取消，13GPU秒，0策略前向。CPU原测试通过。
2. GPU7161592的四个单项检查通过，但独立CPU正确拒绝重复构建间的视频LoRA初始化哈希不同。新probe遗漏全局构建前seed重置。原始来源、指标与失败CPU日志保留在attempt1_unpaired_initialization_GPU7161592。旧v72训练main.py:34/qualify.seed已显式重置，不因此判旧结果失效。
3. 修正新probe全局random/NumPy/torch/CUDA reset后，以相同条件、窗口、教师/接口配置重跑，原共同初始化校验通过，不放宽gate。

GPU总829秒（0.23028小时），含原取消13秒、共同初始化失败尝试524秒、成功292秒；不是纯网络耗时，v80/v81/v82成本另记。Shared检查{used_bytes:386007395840,cap_bytes:400000000000}通过，仅新增小型指标；没有把RAM中的约0.69–0.75GB零更新快照写入Shared。

## 下一步边界

训练仍未启动，旧失败32分支不续步。进入有限clean拟合前先固定优化器参数组，尤其保留历史learned32 state/supervision lr1e-4与video/action lr1e-5，不能把本次仅用于空状态恢复的统一lr1e-5工厂当正式单因素配方。非零优化器精确恢复与小样本拟合是下一项准入检查；不由这次实现检查推断训练充分性或OOD收益。

发布C0见过libero_all；后训练仅clean LIBERO-10，308train/71独立validation episodes，不加入Plus扰动或目标增强。目标OOD接近clean尚未达成。

[实际GPU/CPU证据](/path/to/shared/assets/cosmos_visual_alignment/v83_policy_head_integration/GPU_7161728/findings.md) · [测量JSON](/path/to/shared/assets/cosmos_visual_alignment/v83_policy_head_integration/GPU_7161728/completed.json) · [独立CPU核验](/path/to/shared/assets/cosmos_visual_alignment/v83_policy_head_integration/GPU_7161728/CPU_verified.json) · [成本与初始化审计](final_accounting_and_result_audit.json)。
