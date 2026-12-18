# v22 当前状态 · 已退出研究主线

2026-11-11 按用户要求撤下针对评测扰动设计的训练路线。本版本相关策略权重已删除。v14 的光度增强对照权重作为历史参考保留。v28 和 v31 原为只读诊断，无新增策略权重。历史结果、日志、录像和冻结源码快照保留用于审计。

[清理范围与实际执行记录](/path/to/Conv_AI/alignment/cleanup_20261111/README.md) · [当前视觉编码器对齐入口](/path/to/Conv_AI/alignment/VISUAL_ENCODER_ALIGNMENT.md)

以下保留旧状态快照。

---

v22实际完成：独立C0 5,000更新、40新闭环+80只读参考、142窗口验证、全40三模型抽帧AI审阅均完成。Clean10/10，OOD20/30；均匀Memory为10/10、23/30，无对齐增强为9/10、24/30。无额外OOD收益，当前配置不续训或扩seed。

当前结果和证据：[completed_findings.md](/path/to/Conv_AI/alignment/v22/completed_findings.md)。下一项仅检查两个latent时间分别归一化权重，尚未运行，不能填成功率。整体目标仍未实现；v3final与预留140未使用。
