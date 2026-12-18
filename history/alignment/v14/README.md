# v14 当前状态 · 已退出研究主线

2026-11-11 按用户要求撤下针对评测扰动设计的训练路线。本版本相关策略权重已删除。v14 的光度增强对照权重作为历史参考保留。v28 和 v31 原为只读诊断，无新增策略权重。历史结果、日志、录像和冻结源码快照保留用于审计。

[清理范围与实际执行记录](/path/to/Conv_AI/alignment/cleanup_20261111/README.md) · [当前视觉编码器对齐入口](/path/to/Conv_AI/alignment/VISUAL_ENCODER_ALIGNMENT.md)

以下保留旧状态快照。

---

# v14：已完成的同状态背景/读取对齐对照

已完成三组独立C0的2000步训练、120条有效开发rollout与全组终审。光度无对齐clean10/10、OOD19/30；背景无对齐9/10、18/30；背景读取对齐9/10、17/30。没有可信的大幅OOD收益，目标未达。

当前入口：STATUS.md、completed_findings.md、METHOD_MAPPING.md、RUN_PLAN.yaml。原始逐案结果、所有录像路径和配对在evaluation_overlap/；原evaluation/protocol.json与新的调度修订均保留。图在团队共享assets/figures/v14_completed_development/results120_20261109/，全部真实验证曲线在monitoring/training_terminal_20261109/。

这是已暴露的40案例/seed0开发子集；不是完整LIBERO-Plus，也不能用单seed描述性区间宣称普遍显著性。发布C0曾见libero_all，后训练只有LIBERO-10，原308/71划分保留。记录全部失败，没有改善性重跑。

下一项是../v15/的缺失光度＋读取对齐控制：planned/not run。复用现有120与图像缓存，不继续v14长训、不重复正式评测、不同时修改teacher/head/LR/层或动作协议。代码与日志personal，资产和checkpoint团队共享；GPU小时上限已取消，实际Slurm/硬容量仍约束。
