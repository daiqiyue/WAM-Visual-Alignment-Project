v13已完成：1000步独立C0训练、60新增有效开发rollout及120唯一记录四模型配对终审通过。clean/OOD：无对齐9/10、9/20；memory一致性8/10、10/20；原动作读取一致性10/10、11/20；校准9/10、10/20。校准相对无对齐OOD净+5pp，描述性区间[-10,+20]pp，无可信大幅收益，目标未达。主增量5488GPU秒，用户GPU小时上限已取消。完整报告alignment/v13/completed_findings.md；旧正式数据未重跑或覆盖。背景新路线已完成379示范CPU身份/时间核对，仍需新原生环境契约；未训练。以下保留历史快照。

v13最新实际状态（2026-11-08）：独立C0的1000步训练6886968 COMPLETED/2116GPU秒，完整参数/全部loss恢复与原生重复采样通过，CPU6886969完成36秒。固定候选30例6887480已RUNNING，CPU6887481及四模型联合CPU6887487等待依赖。已有AugOnly1000参考6887073 COMPLETED/1403GPU秒，30有效：clean9/10、OOD9/20（光照5/7、背景2/6、传感器2/7）；这是单seed暴露开发子集，不是正式测试。候选尚无完整成绩，不能报告收益。真实loss图见alignment/v13/monitoring/training_completed.json。背景原始状态CPU6887549已完成56秒：41示范/10898状态帧，33训练8验证全部通过固定时间检查，原LeRobot RGB/proprio对应仍未验证，尚未用于训练。用户GPU小时上限已取消，遵守实际Slurm权限。以下保留历史快照。

用户已明确取消GPU小时预算限制：后续遵守PACE ICE实际账户/QOS/分区/文件系统权限，不再因旧5h/2h数字停下或重复询问预算。v13源码141份与原实验协议保持冻结，已提交H10016步smoke6886738及依赖CPU核验6886739，初查PENDING，不能算训练完成。原7200秒仅保留为本次现有作业的操作性计划窗口，必要时可据实测修订并保留原协议与费用；旧17944秒继续记账。入口alignment/v13/evidence/resource_policy_update.json。以下均为历史快照。

当前CPU流程核验已完成，详见[真实CPU证据和可执行顺序](orchestration/CPU_findings.md)。GPU训练/评测未运行，新增预算答复待定。

# v13: initial-gradient-calibrated readout alignment

CPU preparation only; GPU budget approval pending. This is a single-factor follow-up to completed v12, not an extension of Theia/S-VAM and not a paper reproduction.

Keep the original C0, rank8 video/action LoRA, eight residual readers, v8 augmentation, native action/video objectives, LR1e-5, data split and seed0. Change only the readout auxiliary coefficient from0.1 to0.00015734272222998343. It is computed from the fixed first-sample H17 auxiliary/action gradient ratios (memory0.001993803, readout1.267172), without optimizing against success rate. Matching one starting norm does not equate gradient directions, later norms or direct action-LoRA effects.

Planned:16-update GPU correctness/restore smoke, independent C0 full1000, fixed30 development rollouts compared with both existing1000 references. No old reference retraining/rerun, formal or reserved-case access. Validation0/500/1000; fixed1000 checkpoint is selected before training. Auxiliary targets remain moving, detached clean-student readouts under the same action noise/time. No teacher, action architecture, dropout, PE, normalization or inference precision changes.

Driver reuses v12.objective.update/validate and v6 actual checkpoint/RNG/repeated-inference checks. Full-training first16 updates must replay the new smoke exactly; all next-update losses and augmentations must restore exactly. Source snapshots and checkpoints are separate; assets/checkpoints go to team storage.

Requested new ceiling7200GPU-seconds: smoke600 + training3300 + evaluation2400 + reserve900. Previous cohort17944 seconds remains recorded, never reset or silently hidden. No new GPU submission before an explicit user budget answer and the matching authorization evidence. Full training additionally needs actual smoke admission.

CPU entry: PYTHONPATH=alignment python -m v13.prepare. Allocated GPU entry, only after approval: sbatch alignment/v13/smoke.sbatch. This file describes planned stages, not completed training or evaluation.
