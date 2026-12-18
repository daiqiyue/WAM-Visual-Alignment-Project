# v21 当前状态 · 已退出研究主线

2026-11-11 按用户要求撤下针对评测扰动设计的训练路线。本版本相关策略权重已删除。v14 的光度增强对照权重作为历史参考保留。v28 和 v31 原为只读诊断，无新增策略权重。历史结果、日志、录像和冻结源码快照保留用于审计。

[清理范围与实际执行记录](/path/to/Conv_AI/alignment/cleanup_20261111/README.md) · [当前视觉编码器对齐入口](/path/to/Conv_AI/alignment/VISUAL_ENCODER_ALIGNMENT.md)

以下保留旧状态快照。

---

v21已完成并实际审阅：80新＋80旧严格配对；新Aug clean9/10、OOD24/30；新Memory clean10/10、OOD23/30。全部40张四模型固定抽帧已由AI实际查看，无人类/完整播放审阅。匹配Memory净OOD−1，两个多seed优先门槛未通过，不扩当前配置。

[完整完成报告](/path/to/Conv_AI/alignment/v21/completed_findings.md)；[后续单因素决定](/path/to/Conv_AI/alignment/v21/after_completed_decision.json)；[当前v22状态](/path/to/Conv_AI/alignment/v22/current_state.json)。以下为保留历史快照。

v21最新实际进度（2026-11-10T08:04:39.009308+00:00）：native_official_aug：5000/5,000、native_official_memory：5000/5,000。完整训练完成终审2/2；新增已终审闭环80条，未完成成绩保持空。

[权威状态](/path/to/Conv_AI/alignment/v21/continuation.json)；[真实smoke](/path/to/Conv_AI/alignment/v21/smoke_completed_findings.md)；[固定闭环协议](/path/to/Conv_AI/alignment/v21/evaluation/README.md)；[142端点协议](/path/to/Conv_AI/alignment/v21/validation71/README.md)。

两组均独立同C0，保留native动作expert、video/action LoRA和八层residual readers。只比较训练图像覆盖（原光度半支路→同状态桌面纹理），无对齐/Memory0.1匹配；teacher、head、LR和loss权重不变。

smoke GPU6916206/776秒与CPU6916207/50秒实际完成。原Aug16的336参数/optimizer/144字段/动作精确等值；新两组恢复、noise/位置/梯度通过。首BG H17加权辅助/动作梯度比约0.0409%，单样本不作控制因果推断。

闭环565源冻结、CPU6917188/20秒通过；80新＋80旧、固定5000、每模型40个旧开发案例。汇总JSON类型修正单独revision1，72组等价检查通过；仅本项目pending CPU6917189被6917398替代，原policy来源保持。

142验证743源冻结、CPU6917288/51秒通过；旧Memory142直接复用，旧Aug与两个新端点补测。原20逐标量精确复现才接纳，142端点与20曲线分开。

最新实际5000步曲线CPU6920449已完成：[报告](/path/to/Conv_AI/alignment/v21/monitoring/actual5000_CPU_6920449/report.md)。下降不等于闭环收益；部分指标和任务可能退化，保留全部原始点。

本轮已终态GPU累计25672秒，运行费用另为快照；旧v16/v20不重计。用户GPU小时软上限取消，实际Slurm账户/QOS/分区、硬容量与权限保留；不修改其他项目作业。

v20固定C0负结果18/30对21/30及全部40配对截图审阅保留，不扩其seed/步数。发布C0见过libero_all，本项目后训练仅LIBERO-10；v3final不重跑，140预留不运行。整体目标未达，保持active。
