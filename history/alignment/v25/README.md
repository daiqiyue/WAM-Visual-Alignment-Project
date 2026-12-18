# v25 当前状态 · 已退出研究主线

2026-11-11 按用户要求撤下针对评测扰动设计的训练路线。本版本相关策略权重已删除。v14 的光度增强对照权重作为历史参考保留。v28 和 v31 原为只读诊断，无新增策略权重。历史结果、日志、录像和冻结源码快照保留用于审计。

[清理范围与实际执行记录](/path/to/Conv_AI/alignment/cleanup_20261111/README.md) · [当前视觉编码器对齐入口](/path/to/Conv_AI/alignment/VISUAL_ENCODER_ALIGNMENT.md)

以下保留旧状态快照。

---

# v25: augmentation-domain adversarial alignment

Two fixed-coefficient independent-C05000 runs,80 new development rollouts, their full142-window validation, paired analysis and actualAI sparse image inspection are COMPLETED. Both DANN models:clean10/10,OOD22/30. Matched augmentation baseline:9/10,24/30; Uniform Memory:10/10,23/30. No OOD benefit, no replication expansion.

A separately qualified inverse-decay schedule is actually training from fresh C0; it is not complete and has no new success rate. Current job details: [STATUS.md](STATUS.md), [machine-readable state](evidence/current_state.json). Completed explanation and costs: [fixed_coefficient_findings.md](fixed_coefficient_findings.md).

The custom method uses a train-only shared domain classifier and gradient reversal on the eight actual actor-read video memories. It retains the native action expert, existing video/action LoRA and residual readers, original future-noise token interface and execution protocol. Classifier/GRL are removed at inference. No new visual teacher; no Plus training data. This is a domain-generalization adaptation, not original DANN UDA or a new S-VAM/AGRA/Robust-WAM result. Primary-author source audit: [method_fidelity.md](method_fidelity.md).

All methods initialize independently from released C0 (prior libero_all), train only LIBERO-10,308 train episodes/1987 windows,71 disjoint validation episodes. Shared update order/data/LRs/budget and matched exposed development40 cases. No v3 final or reserved140 used. No GPU-hour soft cap; actualSlurm and hard quota apply. Models/assets/evidence stay on course shared storage; code and documentation stay personal. Earlier documentation snapshots are preserved in document_history.
