# 已跟踪抓取区域与动作读取表示对齐

采用 v157 的冻结定位读出。22 个隔离 clean 示范上，纯位姿和格点 NLL 3.06748，加原生第一动作读取层 2.82993，示范级配对区间 [−0.3291, −0.1434]。背景纹理控制表现需要独立闭环验证。数据仍集中在部分任务，沿用这批已经验证的标签开展首轮训练。[冻结核验](../v157_clean_carried_regions/region_verified.json)

两组使用同一原生 5k checkpoint、AdamW 状态、原始动作和视频目标、完全相同的 512 个 clean 窗口。每四个窗口一个实际跟踪标签，128 次标签曝光覆盖全部 106 条有标签训练示范。固定头从 clean 训练特征拟合一次，恢复后先重现冻结定位读出。对照完整记录标签误差，对齐组把相同定位误差反传到第一动作读取层的当前外部图像表示及视频 LoRA。原生动作结构、推理输入以及 784-token 接口不变，定位头和未来帧只参与训练损失。直接梯度范围和公共 checkpoint 恢复均有执行检查。

首次冻结计划在 CPU 检出基础采样漏掉部分训练示范。原采样按十任务取模，直接替换固定四步中的一步会跳过部分位置。已改为给无标签样本使用独立的连续下标。重检通过，拟扩展的 5,000 步共覆盖 308 条训练示范，本轮只提交两组各 512 次。两组闭环资格保留独立的 142 个动作验证窗和 22 个定位验证示范，GPU `7200404` 与独立 CPU `7200405` 已提交。此阶段未写新共享资产，未产生新的 OOD 成绩。

[锁定数据和指标](plan.json) · [Slurm 作业回执](submission.json)

## 匹配续训与固定测试

CPU `7200476` 实测共享存量和既有预留。两臂共需预留 410 MB，包含每臂一份含优化器的 10k checkpoint、完整 20 clean 和 120 个暴露的 Plus 开发案例。录像保留全部帧及帧率，只改变存档分辨率，策略输入保持原设置。

CPU `7200534` 已提交，等待 512 步独立验收和存储实测。只有新定位目标优于匹配对照、clean 离线动作指标在门槛内并通过新容量检查，才提交两组原生 5k→10k 续训。两臂分别重放短训的前 512 次更新，核对定位头和动作路径，再继续固定样本。两套 10k 完成并严格恢复后才提交固定的直接闭环。至本次记录时，GPU `7200404` 只在运行 512 步实验，长训和新闭环均未提交或执行。

[实测调度](capacity_submission.json) · [条件调度](followup_submission.json)

初次扫描 `7200476` 的含预留预测高出 400 GB 上限 178,497,792 B。旧核算仍给已完全复用 v117 的 5k 均匀腕部评测保留一个空槽。七个分片、原始 GPU 完成证据和目录已逐条核验，后续 20k 仍按自己的内容计入。仅移除空槽的 650 MB 预留，同快照计算为 399,528,497,792 B。新实测 `7200625` 已提交，正式启动前仍须重查实际容量。原资产和早期扫描保持。[核算修订及依据](capacity_revisions/empty_reuse_reservation_amendment.json)

## 短训完成

H100 `7200404` 用 1,530 分配秒完成两组各 512 步，CPU `7200405` 独立核对了实际窗口、恢复和指标。对齐／对照 NLL 为 2.831900／2.832087，验证动作 MAE 为 0.0120972／0.0120957。按示范配对的 NLL 差为 −0.000187，描述区间 [−0.001222, +0.001034]。两组定位都略差于起点。预锁方向门槛通过，新容量测算 399,539,094,656 B。配对续训 GPU `7201044`、`7201045` 已提交且排队。闭环效果待直接评分。[独立验收](verified.json) · [配对差值](independent_episode_readback_20261120.json) · [续训回执](production/submission.json)

## Verified 10k endpoints and deployed evaluation

Both H100s completed and each final checkpoint restored exactly, including optimizer and action equivalence. The aligned arm slightly reduced held-out region NLL from 2.832919 to 2.831476, with improvement in 17 of 22 original validation episodes. Clean action MAE was 0.012108 versus 0.012128 for the aligned arm, with the paired episode interval crossing zero. These are offline metrics. Shared admission including existing commitments was 399,571,546,240 B. Controller `7200534` submitted the first clean shards `7203835` and `7203836`; fixed Plus follows actual clean shard qualification. [Paired validation](production/independent_10000_readback.json) · [Detachment training](production/detached/GPU_7201044/completed.json) · [Aligned training](production/aligned/GPU_7201045/completed.json) · [Closed-loop dispatch](development/dispatch.json)

The two already submitted clean jobs were held by their original required node. Both existing job IDs were moved to `compute-node`, which had independently completed the same 20-case clean protocol. Both jobs are now running. The resource request, checkpoint, cases and commands are unchanged. [In-place node adjustment](development/node_repair_clean_20261120.json)

The detached clean shard `7203835` stopped at the exact reset check before any policy step. Both camera hashes differed, while robot proprioception, instruction and physics hashes still matched. The aligned job `7203836` passed that check and remains active. CPU `7204088` was submitted to archive the failed dispatch and retry only the zero-action detached shard on an alternative node already verified on the same clean starts. The strict reset, original model and cases stay in force. [Recovery submission](development/clean_recovery_cpu_submission.json)

The first CPU recovery attempt `7204088` stopped before submission on a capitalization mismatch in the archived dispatch field. The corrected CPU `7204124` verified the original failure and submitted detached job `7204140`, leaving the aligned job intact. The original raw logs, snapshots and failed status are retained. Slurm started the same replacement on its original requested node after the temporary resource wait. The exact renderer reset remains mandatory. [Actual recovery](development/recovery_first_clean.json)

Aligned GPU `7203836` completed and the controller independently accepted **20/20** on clean. The recovered matched detached result and Plus remain pending. [Verified aligned shard](development/aligned/verified_shard0.json)

The replacement detached job passed the exact reset and completed clean. The final verified clean pair is **20/20 aligned versus 19/20 detached**. Both had the same starting RGB, proprioception, physics state and seeds in every case. The one gain is `clean_t02_i08`, where aligned completed the stove and moka-pot task in 232 steps and detached reached the 520-step limit. The first direct Plus shards `7204404` and `7204405` are running. [Independent clean readback](development/clean_full_paired_readback.json)

# 新增直接 Plus 首片回读

固定前 20 个 Plus 案例的 aligned `7204405` 和 detached `7204404` 均正常完成，逐案核验物理和视觉起点、随机数、策略权重来源和终止记录。两臂均为 **16/20**。背景纹理有一例改善和一例退化，均为 **6/8**；光照均 **8/8**，传感器均 **2/4**。前缀覆盖的任务和扰动组合由原顺序决定，剩余 100 案仍沿用预锁清单。[20 案逐条配对](development/plus_prefix20_paired_readback.json)

第二片 `7204612`、`7204613` 结束并通过独立逐案复核。前 40 个 Plus 中 aligned **25/40**、detached **23/40**，三例改善、一例退化。光照各 **13/16**，背景各 **6/12**，传感器 **6/12 对 4/12**。这一固定前缀不代表完整三类子集。[40 案逐条配对](development/plus_prefix40_paired_readback.json)

第三片 aligned `7204896` 在零动作的严格相机 reset 阶段退出。两个视角哈希不符，物理初态、本体状态和指令吻合。恢复 CPU `7204958` 保留仍在执行的 detached `7204895`、历史各分片和失败日志，只在通过同协议的节点提交 aligned `7204982`。替代作业已通过启动检查并输出真实 rollout，独立前缀核验仍等双臂完成。[零动作恢复凭证](development/recovery_plus_shard3.json)

第三片两臂已完成并通过独立复核。固定前 60 案 aligned **36/60**，detached **34/60**。光照各 **17/20**，背景各 **7/20**，传感器 **12/20 对 10/20**。三个改善、一个退化均已核对，每个成败差异仍来自同一个前 40 案前缀。第四片 `7205217`、`7205218` 已运行。[60 案逐条配对](development/plus_prefix60_paired_readback.json)

第四片已完成。固定前 80 案 aligned **48/80**、detached **44/80**，七例改善、三例退化。光照 **25/28 对 23/28**，背景 **8/28 对 9/28**，传感器 **15/24 对 12/24**。第五片同两个原作业 `7205463`、`7205464` 均已分配。因原节点缺少足够 CPU/GPU，仅在排队时把 aligned 原作业移到曾完成同协议的节点，病例、种子和权重不变。[80 案逐条配对](development/plus_prefix80_paired_readback.json)

第五片两臂均按原协议完成，前 100 案 aligned **64/100**、detached **60/100**。光照 **33/36 对 31/36**，背景 **10/32 对 11/32**，传感器 **21/32 对 18/32**。新增二十案两臂均 16/20，前缀仍七增三退。最后两臂 `7205664`、`7205665` 由原控制器提交。[100 案逐条配对](development/plus_prefix100_paired_readback.json)

## 完整固定开发评测

原控制器和最后两组均正常结束。Clean aligned **20/20**、detached **19/20**，完整三类 Plus **65/120 对 64/120**。七例改善、六例退化，按任务配对重采样的描述区间是 **−5.0 至 +7.5 个百分点**。光照 **34/40 对 33/40**，背景 **10/40 对 11/40**，传感器 **21/40 对 20/40**。对齐对固定开发闭环的平均收益很小。与此前 69/120 的腕部策略同案例比较，两个对齐模型共同失败 27/40 个背景；旧原生 20k 的保存物理迹线在这 27 案都失败，其中 20 案未移动第一件物体。该物理判据仅来自原生 20k 的原轨迹。[全部逐案](development/plus_prefix120_paired_readback.json) · [任务配对](development/summary.json) · [共同背景](development/verified_grasp_wrist_overlap_full120.json)

