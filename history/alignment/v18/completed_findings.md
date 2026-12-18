# v18：Theia当前语义监督的完整单seed结果

两个新模型均独立从共同C0完成5000次动作更新。80条新执行全部完成，经CPU6906371实际终审（67秒），另80条旧v16 seed0对照原样复用。不是新增160个独立初始化，也不是新方法三seed。

| 设置 | Clean | OOD | Light | Background | Sensor |
|---|---:|---:|---:|---:|---:|
| 增强对照 | 10/10 (100.0%) | 18/30 (60.0%) | 8/10 (80.0%) | 6/10 (60.0%) | 4/10 (40.0%) |
| Memory对齐 | 9/10 (90.0%) | 21/30 (70.0%) | 9/10 (90.0%) | 6/10 (60.0%) | 6/10 (60.0%) |
| Theia当前语义 | 10/10 (100.0%) | 18/30 (60.0%) | 8/10 (80.0%) | 5/10 (50.0%) | 5/10 (50.0%) |
| Memory＋Theia | 10/10 (100.0%) | 20/30 (66.7%) | 8/10 (80.0%) | 6/10 (60.0%) | 6/10 (60.0%) |

Theia-only相对增强对照OOD净变化0/30：获得plus_case029，失去plus_case007。与Memory相配的组合OOD为20/30，对照21/30；获得013和029，失去007、018、020；clean则修复clean_case009。两种方向均保留，不能只展示新修复的背景案例。

本次有限单seed开发比较未观察到Theia额外OOD净收益。并非“对齐没有任何作用”：case结果和表示损失都发生变化；也不是普遍有害或无用的证明。Theia-only OOD差值描述性task区间[-10,+10]pp，组合[-20,+13.33]pp均包含零；这不是新的显著性保证。新Theia方法未达到将OOD大幅提高并接近clean的目标，不据此扩展三个seed。

对齐目标确实有验证进展：5000步semantic平均1−cos约0.3644/0.3618，晚期3500→5000仍下降约12.8%/12.9%；目前没有平台期证据。它在clean/optical超过全局／相机常量及空间模板，但未超过带任务ID的模板；背景语义仍弱于空间模板。模板利用的显式位置／task信息不同，不能把这些数值当学生必然达到的收敛阈值。

同时，final clean动作FM loss相对匹配控制高25.1%/28.7%，而optical低8.6%/4.4%、background低20.0%/18.9%。实际clean成功率没有随loss恶化而下降，实际背景成功率也未随背景loss改善出现净提升。这再次说明离线loss和特征相似度不能替代闭环控制评测。

实现差异：原Cosmos和原action DiT保留，video/action LoRA及8个残差reader一起训练；额外LN2048→Linear768只在loss中预测固定Theia当前两相机patch，恢复340张量后移除，执行时无Theia encoder或目标cache。future Gaussian位置、原video/action FM、归一化／位置和8动作重规划协议不变。C0见过libero_all，本轮后训练只使用LIBERO-10。这是改编而非原AGRA或S-VAM完整复现。

额外预测头参与原global clip1：前5000步裁剪4728/4808次，对照787/813次。已有初始梯度记录显示semantic head参数梯度远大于semantic video-LoRA参数梯度；它是系统差异，不是已经证明的失败原因，裁剪比例也不能直接解释为AdamW学习率比例。详见monitoring/initial_gradient_evidence.json。

正确性与来源：两完整训练全部340参数／optimizer／RNG／下一步loss恢复及native推理重复通过；所有8组实际5000恢复后辅助头移除通过；四种配对共160对比较的初始状态与首输入精确一致，所有trial counter/cache/RNG/action trace均审计。表内44次策略失败中22次属于新模型，全部真实520步上限；有效表内基础设施错误0，不重跑失败改善成绩。分组前40案例初始RGB/状态GPU探针策略动作0。

范围：十任务、每任务一个clean加三个OOD、一个training seed、十个task-init组。旧开发已暴露、光学增强家族已知，开发物理状态与训练示范disjointness未证实，不称完整LIBERO-Plus或未见状态／家族泛化。原v17三seedMemory对齐保留其29/30 clean、61/90 OOD和宽区间，不把它混成新Theia三seed。原v3 final和140预留均未重跑。

成本：本次主cohort17个实际GPU作业合计22883秒＝6.3564GPU小时；旧v16的19050秒另列。八组评测GPU合计4808秒，最大单组771秒；更多冷启动换取并行墙钟减少。online external teacher成本0。原生每分组真实延迟／峰值显存见evaluation_sharded/inference_per_shard.csv，不平均中位数冒充pooled median。

下一步仅做已锁定的表示漂移／尺度只读诊断：同20独立validation窗口、两个新模型C0和5000 checkpoint，复用已完成v17的相同度量与旧控制标量，不重跑旧控制，不训练或新增rollout。CPU6906838→GPU6906839→CPU6906840，结果尚未算完成。若诊断没有给出明确依据，不直接加步数或同时更换教师、层、动作头、LR和损失。最终只选一项改动，再用新的独立C0实验验证。

![Success rates](/path/to/shared/assets/cosmos_visual_alignment/figures/v18_current_theia/completed_seed0_sharded/CPU_6906371/success_rates.png)

完整逐case任务／原始Plus编号／扰动suffix／视频路径：evaluation_sharded/by_case.csv。全部gains/losses：paired_cases.csv与paired_differences.csv。完整训练曲线：training5000_findings.md。
