# 新完整多层动作头：clean 已完成 18/20

2026-11-20 UTC。GPU7183545 COMPLETED0:0/941 秒，独立 CPU7181588 COMPLETED0:0/7 秒。固定 final20k checkpoint，20 个预锁开发案例全部有效，成功 **18/20（90%）**。没有将基础设施错误计入分母，没有重跑有效失败，没有用闭环结果切换 checkpoint。

## 这次验证了什么

这是从头训练的 6,538,088 参数动作头，输入 H8/H17/H27 每层全部 784 tokens，共 2352 tokens；视频基座是冻结的发布 C0。训练只用 clean LIBERO-10，5000 个不同窗口覆盖全部 308 个训练 episodes，71 个验证 episodes 隔离。C0 发布前见过 libero_all。它不是旧的 learned32+发布动作头 LoRA，也不是已完成的 AGRA/S-VAM 集成。

实际 GPU 部署严格恢复 254 个 FP32 参数 tensor；8 reader × 4 采样步实际 memory 均为 2352×160、query 数为 9，8 个动作位置不移位。冻结前后物理动作精确一致，进程间动作传输精确一致，教师不存在，不在推理时重建训练特征缓存。四次 canonical reset 的 RGB/proprio/指令/完整物理状态均逐字节通过。

## 与已经完成的 clean 参照比较

| 设置 | Clean | 比较边界 |
|---|---:|---|
| 旧 learned32 + 有限动作 LoRA，无对齐20k | 5/20（25%） | 旧失败接口，保持停止续训 |
| 同一旧权重零更新恢复原生784 | 20/20（100%） | 直接接口恢复证据 |
| 原生784、无对齐继续训练5k | 20/20（100%） | 另一个已完成模型 |
| 本轮新完整多层动作头20k | **18/20（90%）** | 新随机初始化、不同宽度/冻结范围/曝光量/LR；不能说单一alignment收益 |

四组沿用相同 20 个已暴露 clean 开发案例，但不同模型不能当作控制了全部因素的因果比较。新完整头已能完成大多数任务，仍低于原生参考；一个 seed/20 案例不足以声称总体等效或显著差异。

## 两条失败全部保留

| 案例 | 任务 | 结果 |
|---|---|---|
| clean_t08_i08 | 两个 moka pots 都放到炉子上 | 520 步超时 |
| clean_t09_i08 | 黄白杯放入微波炉并关门 | 520 步超时 |

其他 18 个案例均为模拟器成功。没有新增逐视频视觉审阅，不能仅凭超时指定感知、抓取或规划根因。全部案例、实际录像路径和执行动作 hash 均在 [rollouts.csv](clean_results/rollouts.csv)。

## 实测资源

本次有效评测分配 941 GPU 秒；此前零动作 CUDA 失败16秒、H200 物理 hash 失败483秒单列保留，三次合计1440秒=0.4 GPU 小时。有效评测的941秒包含权重搬运、导入、检查、模拟器与 rollout，不是纯推理时间。

713 次 resident-policy 动作块调用：均值0.26634秒，中位数0.22790秒，经验95分位0.22906秒，最大3.71008秒；未丢弃慢点。排除 renderer/IPC/staging，非隔离性能基准；每块最多8个动作。Torch peak allocated22,026,595,840B，不等于整卡峰值。在线教师成本为0。

## 下一步已实际提交

事先规定的 OOD 门槛是18/20，本次恰好达到。AI检查真实CPU汇总、全部案例与部署契约后决定进入原先锁定的120个 OOD 开发案例，不继续加步数，不交换checkpoint，不改协议。没有编造人类或视频审阅。[检查记录](clean_review.json)。

已提交容量CPU7184128 → OOD数组7184129_[0-5%1] → 独立全量汇总CPU7184130。当前仍为 PENDING/dependency，**OOD 未运行，没有新 OOD 成绩**。容量CPU等待既有主实验完成CPU7176964，再重新全盘核对400GB硬上限及待运行v110预留；不提前占用其存储预算。所有 OOD job 等容量通过后才有资格启动，最多一个并发，原H100/8462配置。

120案例为已暴露 LIBERO-10/Long 对应视觉开发子集：40光照、40背景纹理、40图像噪声，不是完整 LIBERO-Plus 或未见 final。旧 v3 正式结果不改写。先实际取得本轮 OOD，才能判断新动作读出是否值得继续探索；当前不能宣布鲁棒性收益或项目完成。实际 AGRA/S-VAM 集成仍开放。

证据：[CPU核验汇总](clean_results/summary.json)、[逐案例CSV](clean_results/rollouts.csv)、[任务完成进度与实际部署](evaluation/fresh_head/shard0/status.json)、[固定提交清单](OOD_submission_manifest.json)、[当前作业](jobs.json)、[训练曲线](../v111_scratch_multilayer_head/learning_progress.md)。

2026-11-20 supplemental: CPU7184283completed21seconds andAIactuallyviewed fixed8frames ofbothfailuresandsame-tasksuccessreferences. Earlier no-video-review statement describes the qualification time; it is preserved. No human/fullvideo review claimed. [Bounded visual observations](clean_video_review/findings.md). Bothfailures makepartialprogress, not zeroactionfailures; exactphysicalcauseunresolved. No newrollout ortraining.
