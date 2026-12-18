# 用真实 clean 物体位移监督动作读取层

冻结读出在 10 个隔离移动示范上把八步位移误差从 4.91 cm 降到 2.91 cm。静止片段误差从 1.40 cm 升到 1.76 cm。移动样本来自入篮和抽屉，摩卡壶无有效的移动验证样本。[冻结读出](../v166_clean_object_motion_readout/verified.json)

两组都从同一原生 5k 参数和 AdamW 状态开始，使用已记录的原动作和视频训练顺序。每四次常规更新，两组额外读一个经过双相机核验的 clean 物体位移样本。只有实验组让八步位移的 Smooth L1 误差通过冻结线性读出回传至第一动作读取层的当前双相机特征。未来像素、物体身份和坐标均不进入执行策略。用干净梯度实测校准损失权重，检查未来 token 的直接辅助梯度为零，视频 LoRA 有非零梯度，并核对匹配组原动作与视频损失逐步重现。原始 784-token 接口和动作采样保持。

CPU `7202230` 已完成并锁定 5,000 个正常更新窗的原顺序。完整顺序覆盖 308 个 clean 训练示范、1,250 次额外监督窗选择，包含原锁定全部 437 个监督窗。前 512 步含 128 次运动／静止监督并覆盖 70 个有标签训练示范。H100 `7202231` 按两组各 512 步验证并做真实恢复，CPU `7202232` 独立复算。[固定清单](plan.json) · [短训回执](submission.json)

原生对照 512 次更新已全部落盘，并独立逐步复现历史的窗口、动作和视频损失。额外读取的 128 个原始 clean 样本未向对照反传。该检查没有读取候选的训练结果。[对照前缀验收](matched_prefix_verified.json)

CPU `7202268` 等待短训核验。只有实验组隔离移动误差更低且静止、完整动作和前四步动作误差均处于匹配对照的 1.05 倍内，并通过新版实际 400 GB 容量核查，才提交 5,000 次 clean 续训到 10k。旧对照复用同序列已评测的 10k 权重。`7202269` 只在新终点完整恢复后按既有 20 clean＋120 含光照、背景和传感器的 Plus 开发案例直接评分。未读最终留出。当前 GPU 长训和闭环均尚无提交或结果。[条件长训与评测回执](followup_submission.json)

## 512 步门槛与续训实测启动

H100 `7202231` 和独立 CPU `7202232` 已正常完成。移动误差为对照／对齐 0.02913924／0.02913324 m，平均改善约 0.006 mm，配对区间跨零。静止误差、完整动作误差和前四步动作误差均在提前固定的 1.05 倍门槛内。这通过续训准入，实际改善幅度不足以支持闭环结论。`7202268` 的含预留计量为 399,860,980,480 B。一次 5k→10k clean 候选续训 `7202783` 已取得 H100，`7202269` 等待实际 10k 恢复和验证结果。尚无新闭环得分。[512 步独立验收](verified.json) · [续训回执](production/submission.json) · [容量实查](production/capacity_at_admission.json)

## 7.5k clean validation

The 7.5k readback matches the 5k starting validation's exact 142 action keys and 107 displacement windows. Moving error changed from 2.915 to 2.903 cm, still error from 1.758 to 1.750 cm, and action MAE from 0.01194 to 0.01198. This measures the same candidate over its own training and supplies no matched final control or Plus claim. [Midpoint readback](production/GPU_7202783/midpoint_verified_readback.json)
# 真实 10k 端点与 clean 初片

`7202783` 完成 5,000 次更新，90,758,012 B 的终点与回执 SHA 相符，完整恢复权重、AdamW、RNG 和首段物理动作。相对候选自己的 5k 初始权重，107 个持出物体窗的移动误差 2.915→2.904 cm，静止 1.758→1.750 cm。两项配对区间均包含零。142 个动作窗 MAE 0.0119424→0.0120255。[真实端点回读](production/GPU_7202783/endpoint_validation_readback.json)

`7205449` 完成同一批 20 个 clean，候选和配对原生 10k 都是 **20/20**。已独立核对每个真实物理和相机起点、随机数、动作回执及策略权重。固定第一批 Plus `7205629` 已提交。[clean 逐例](development/clean_paired_readback.json)

第一批直接 Plus `7205629` 正常完成，独立确认 **17/20 对 18/20**。光照均 8/8、传感器均 2/4，背景 **7/8 对 8/8**。第二片 `7205811` 延续固定顺序。候选暂无完整 OOD 成绩。[20 案复核](development/verified_paired_10k_clean20_plus20.json)

第二片正常完成。固定前 40 个 Plus **24/40 对 25/40**，两例改善、三例退化。光照各 12/16，背景 **7/12 对 9/12**，传感器 **5/12 对 4/12**。第三片 `7206023` 延续预锁清单。[40 案复核](development/verified_paired_10k_clean20_plus40.json)

第三片 `7206023` 在首个动作前被严格双相机哈希检查拦截，无变化的物理初始状态和指令均保留。原控制器已退出。新 CPU `7206061` 只在验证过同案例的节点恢复该片，前三片原分数独立保留。[恢复调度](development/restore_shard3_submission.json)

全部分片已正常结束并独立验收。对齐 10k 对同预算原生在 20 个 clean 上均为 20/20，Plus 为 **64/120 对 62/120**，七胜五退，按任务配对区间为 **−4.17 到 +7.50 个百分点**。对齐的光照、背景纹理和传感器分别为 33/40、11/40、20/40，原生为 32/40、12/40、18/40。当前证据没有显示稳定净增益，背景纹理还少成功一例。结果限于已暴露的固定开发子集。[完整统计](development/summary.json) · [同起点逐案回读](development/verified_paired_10k_clean20_plus120.json)

