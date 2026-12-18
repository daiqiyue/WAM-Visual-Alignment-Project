# v26 当前状态 · 已退出研究主线

2026-11-11 按用户要求撤下针对评测扰动设计的训练路线。本版本相关策略权重已删除。v14 的光度增强对照权重作为历史参考保留。v28 和 v31 原为只读诊断，无新增策略权重。历史结果、日志、录像和冻结源码快照保留用于审计。

[清理范围与实际执行记录](/path/to/Conv_AI/alignment/cleanup_20261111/README.md) · [当前视觉编码器对齐入口](/path/to/Conv_AI/alignment/VISUAL_ENCODER_ALIGNMENT.md)

以下保留旧状态快照。

---

当前状态：两项独立训练继续，v26完整验证与CPU报告契约均已实测通过，后续任务已依赖排队，尚无新成功率。请以[链路完成记录](pipeline_connected_findings.md)和[STATUS](STATUS.md)为准。以下是保留的设计和历史记录。

Current execution UTC 2026-11-11T02:13:50.079521+00:00: actual zero16/positive16 and CPU admission COMPLETED454 GPU seconds; independent-C0 full5000 GPU6945763 RUNNING,429 updates. Native40 revision2 CPU qualification passed, postfull dispatch6945860 queued. No new success rate. Full142/analysis still not connected. See [STATUS.md](STATUS.md) and [actual qualification report](smoke_completed_findings.md). Earlier description below is the initial design snapshot.

# v26: relative covariance alignment on actor-read memories

New mechanism, not yet trained: match clean/augmented channel covariances instead of pointwise feature coordinates or a train-only domain classifier. Source search found no previous CORAL/covariance experiment. Old readout consistency in v12–v15 is preserved as already tried; the unsupported time/view-cancellation hypothesis is not reused as justification.

This is a custom CORAL-inspired adaptation. The [paper](https://arxiv.org/pdf/1607.01719) uses unbiased batch covariance and squared Frobenius discrepancy scaled by1/(4d²), with gradients in both domains. Its Office experiment uses AlexNet fc8/31 channels,batch128,SGD1e-3. The [authors' repository](https://github.com/VisionLearningGroup/CORAL) identifies D-CORAL.zip as official code. CPU/GPU loss files and its gradient test were actually read at commit339844fa3336b74a51a170b6c2848056931c0311, blob d0ed678a26b883b3b825af712877657ab6c6bb51; not compiled or executed. Source-level GEMV dimensions are flagged separately, so our covariance is independently checked against NumPy and finite differences, not copied verbatim.

Our intentional differences:784 correlated positions within each of8 actual actor memories,2048 channels,one independent training window per update; stop-gradient moving clean covariance; relative Frobenius normalization by detached clean covariance energy; coefficient0.1; clean/augmentation domains from LIBERO-10 training only. These positions are not784 demonstrations, and this is not unlabeled LIBERO-Plus target-domain adaptation or original Deep CORAL replication. Covariance is invariant to position permutation/channel translations, so it does not enforce spatial pointwise matching or mean alignment. That freedom may help or hurt control; it is a hypothesis, not a diagnosed cause of past failures.

Retain common released C0 (prior libero_all),308 training episodes/1987 windows,71 disjoint validation episodes,identical5000 visits/augmentation pixels,mainLR1e-5,original0.5clean+0.5aug action FM,original valid clean video FM,336 trainable video/action LoRA and residual-reader tensors. All phases start independently from C0. No teacher model,projector,classifier,action-head replacement,inference module or change to future Gaussian slots/normalization/positions/native4-Euler/replan8.

CPU math → actual zero-coefficient graph16 matching v21 Aug parameters/optimizer/RNG/native actions → positive16 with video/reader gradients and full336 restore/native inference → only then independent-C0 fixed5000. Afterwards use the same40 exposed development cases and80 read-only controls,plus the full142-window validation; no new v3 final/reserved evaluation or outcome-selected checkpoint. Existing methods/checkpoints/protocols/hashes untouched. No GPU-hour soft cap; actualSlurm and hard quotas apply. Code personal,checkpoints/assets/evidence shared.

New success rate unavailable. A decreasing covariance objective or lower domain shift is not control improvement; current clean covariance energy and main task losses are retained to check degeneracy. Status:STATUS.md; mechanism:METHOD_MAPPING.md; plan:RUN_PLAN.yaml.
