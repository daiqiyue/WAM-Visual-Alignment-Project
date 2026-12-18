# 用全任务运动概率和条件位移监督原生策略

已验收的 clean 冻结读出在 64 条隔离示范上把移动误差从 4.71 降到 2.42 cm、静止误差从 1.06 降到 0.71 cm，比较双方使用同样的两阶段回归，只改变是否使用动作头实际读取的当前视频特征。该结果本身没有产生新控制分数。[冻结核验](../v170_clean_motion_presence/verified.json)

新策略从已验收的原生 5k 参数、AdamW 与 RNG 开始。完全复用原生 5k→10k 的 5,000 个常规动作和视频更新窗。每四步另读一个原始 clean 物体标签，固定 1,250 次辅助曝光，涵盖 279 条有标签的训练示范，556 次移动、694 次静止。常规更新仍覆盖 308 条训练示范。动作读取保持双视角及原 784-token 路径。新辅助目标是冻结预测的发生移动概率乘条件位移，与真实八步位移做 Smooth L1。第一动作读取层仅当前两相机有直接辅助梯度。验证 split、预测头和坐标不进入策略执行。

CPU 实际核对了 5,000 条旧顺序逐行不变，冻结头的 20 个真实梯度凭证通过后，才准入 5,000 次完整续训。对历史匹配原生 10k、候选 7.5k 和候选固定 10k 用同一 142 动作窗与 876 物体验证窗核对。固定使用最终 10k 落盘并验证权重、AdamW、RNG 与首段物理动作恢复。沿用已冻结的 20 clean 和 120 个三类 Plus 开发案例，按同起点与种子和原生 10k 直接配对。独立七类最终留出继续保持。

容量只撤销已结束 v119 两个 20k 分支的未用评测额度。14 个 GPU 分片、原控制器退出状态及所有记录已实际校验。已存分支分配占用合计 732,132,864 B，剩余 567,867,136 B 未使用预留。旧文件仍计入实际占用，完整 400 GB 锁内复扫仍是准入条件。保存一份完整可恢复终点和紧凑的全部评测原录像与数值。

CPU 准入 `7203206` 等待真实梯度独立核验 `7203122`，已提交下游闭环控制器 `7203207`。新 5,000 更新和闭环尚未执行。[依赖链](scheduler_submission.json)

## Full training admitted

The real gradient audit passed on all 20 original calibration windows. CPU `7203206` admitted the complete run at 399,506,237,248 B including project commitments. H100 `7203534` is running. The `7203207` controller waits for the verified fixed endpoint before direct rollouts. The first stage evaluates the historical matched 10k control on the identical 142 action and 876 object windows. Training then restores the original 5k parameters and optimizer. At this point the H100 remains at startup, and no new rollout score is available. [Final admission](production/capacity_at_admission.json) · [H100 receipt](production/submission.json)

实际 7.5k 已验收 142 个动作窗和 876 个物体窗。相对 10k 对照，移动误差 2.429→2.406 cm，静止误差 0.700→0.711 cm，动作 MAE 0.0120301→0.0119706。按示范的变化幅度很小，两个 checkpoint 更新数不同，等预算和闭环比较仍等固定 10k。[实际中途配对](production/GPU_7203534/midpoint_paired_readback.json)

H100 `7203534` 完成全部更新及端点恢复，独立核对 90,745,355 B checkpoint 哈希。按同一 142 动作窗和 876 个物体窗做 10k 同预算比较，移动误差 **2.429→2.379 cm**，静止 **0.700→0.725 cm**，动作 MAE **0.0120301→0.0120122**。移动和静止有小幅相反变化，固定真实 clean 首片 `7205954` 已分配，尚无控制分数。[端点回读](production/GPU_7203534/endpoint_paired_readback.json) · [实际恢复凭证](production/GPU_7203534/completed.json)

实际 clean `7205954` 逐例核验，候选和原生 10k 均 **20/20**。固定第一批 Plus `7206057` 已运行，没有新 OOD 成绩。[独立 clean 配对](development/verified_paired_10k_clean20_plus0.json)

原协议第一批 20 个 Plus `7206057` 独立复核为 **17/20 对 18/20**。光照 8/8 相同，噪声 2/4 相同，背景 7/8 对 8/8。唯一差异 `plus_t01_c1_v0_i08` 与 v168 首片相同。下一片继续。 [同起点结果](development/verified_paired_10k_clean20_plus20.json)
# 完整固定开发集回读

最后一片 `7207334` 和控制器 `7203207` 正常结束。相同 clean 均 **20/20**，完整 120 个 Plus 为 **68/120 对 62/120**，十胜四退，任务配对区间 **−1.67 至 +13.33 个百分点**。光照 **35/40 对 32/40**，传感器 **21/40 对 18/40**，背景均 **12/40**。和腕部对应 10k 的 69/120 逐案核对，各独有 7 和 8 个成功，两条已存轨迹的事后并集 76/120，背景并集 15/40。并集只描述旧结果的互补范围。[完整统计](development/summary.json) · [同起点复算](development/verified_paired_10k_clean20_plus120.json) · [策略重合](../reports/verified_wrist_gated_motion_overlap_plus120.json)
