# v27 当前状态 · 已退出研究主线

2026-11-11 按用户要求撤下针对评测扰动设计的训练路线。本版本相关策略权重已删除。v14 的光度增强对照权重作为历史参考保留。v28 和 v31 原为只读诊断，无新增策略权重。历史结果、日志、录像和冻结源码快照保留用于审计。

[清理范围与实际执行记录](/path/to/Conv_AI/alignment/cleanup_20261111/README.md) · [当前视觉编码器对齐入口](/path/to/Conv_AI/alignment/VISUAL_ENCODER_ALIGNMENT.md)

以下保留旧状态快照。

---

UTC 2026-11-11T07:48:27.581649+00:00：v27已全部完成：两组5,000更新、80新增开发rollout、两组142验证通过CPU终审，40固定视频图实际AI查看。Full Aug clean9/10、OOD20/30；Full Memory clean10/10、OOD19/30，弱于旧Aug24/30和旧Memory23/30。主配对2获益3损失，预定扩展筛选不通过；全部负结果/失败/曲线保留。CPU首块执行动作更稳定仍未改善闭环，不据此改训练。目标active未达，旧正式/140预留不动，不提交新训练；下一步用已有轨迹排查后期阶段。入口：[完成报告](/path/to/Conv_AI/alignment/v27/completed_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v27/current_state.json)。以下保留历史快照。

UTC 2026-11-11T07:09:31.258391+00:00：v27两组独立C0训练各5,000实际更新已完成（GPU各7907秒），CPU6949441终审与精确恢复通过；CPU6949541全5,000输入核对308episodes/1987窗口，四张终点图已实际AI查看。80开发rollout和两组142验证已提交，新的成功率仍为空。Memory自身clean一致性改善不等于控制收益；固定端点，不追加训练，旧正式/140预留不动，目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v27/current_state.json)、[训练完成报告](/path/to/Conv_AI/alignment/v27/training_completed_findings.md)。以下保留历史快照。

当前执行入口：[revision1](revision1/README.md)。原attempt0因参数计数断言在0次更新时失败，全部保留；实际基础参数为163,073,544。三项GPU资格已完成，两个独立C0的5,000主训练正在运行。真实状态见current_state.json，资格证据见smoke_completed_findings.md。

# v27: Can full adaptation of the original action expert help alignment?

This is a freeze-range experiment, not a new action-head architecture. The completed v26 covariance run achieved clean10/10 and OOD21/30, versus augmentation9/10 and24/30 and Uniform Memory10/10 and23/30. That branch is closed at its locked endpoint. Across the nine same-data settings, none beats augmentation. This motivates testing a different adaptation regime; it does not establish that limited action capacity caused those failures.

Two arms independently start from identical released C0: augmentation only, and the existing Uniform Memory consistency loss at0.1. Both now train the163,073,544 original native action-base parameters, alongside the same64 action LoRA tensors,224 video LoRA tensors and48 multi-depth reader tensors. The original architecture, input memories, action positions, BF16 noise/time precision, four-step sampler, normalization and replanning remain unchanged. No teacher or new loss is added. Secondary comparisons with old frozen-base controls concern the entire training regime; primary alignment benefit is the difference between the two new matched arms.

Native base parameters stay BF16. An FP32 master copy and FP32 AdamW moments accumulate small updates and are included in checkpoints. Existing FP32 LoRA/readers retain their optimizer precision. The previous early full-head experiment upcast the head and changed native noise precision; this experiment does not reuse that path. No claim that precision explains its historical failures is made.

CPU qualification checks the optimizer against an independent FP32 AdamW reference over512 updates, verifies BF16 sub-ULP accumulation, exact next-update restore and corrupted model/master rejection. A frozen-base16-update GPU parity arm must exactly reproduce the old336 parameters, optimizer, RNG, losses and sampled actions. Each full-base arm gets16 independent-C0 smoke updates, actual base-gradient/update checks, identical initial losses/validation and exact model/master/moment/RNG restoration. Only terminal CPU admission permits two independent5000-update runs.

All data/order/augmentation recipes match v21:308 training episodes,1987 unique windows,71 validation episodes. Main action/video objectives, LR1e-5, AdamW.9/.95, weight decay1e-8 and global gradient clip1 are fixed. The larger gradient set is an explicit consequence of the freeze-range change. Fixed validation/checkpoint steps are500/1000/2000/2500/3500/5000, and closed-loop endpoint is5000, selected before results. Planned development evaluation is40 cases per arm; original v3 final and reserved140 remain untouched. Success rates are unavailable until valid evaluation completes. No multi-seed expansion is automatic.

Code and personal reports stay in personal scratch. Bulk checkpoints, logs and assets use the team shared storage through directory aliases. Slurm/hard quotas apply; no GPU-hour soft cap. GPU computations run only in allocated compute jobs. See `evidence/plan.json` and `evidence/*admission.json` for measured status; submitted jobs never count as completed training.
