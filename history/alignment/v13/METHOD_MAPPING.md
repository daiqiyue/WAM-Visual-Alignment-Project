v13已完成：1000步独立C0训练、60新增有效开发rollout及120唯一记录四模型配对终审通过。clean/OOD：无对齐9/10、9/20；memory一致性8/10、10/20；原动作读取一致性10/10、11/20；校准9/10、10/20。校准相对无对齐OOD净+5pp，描述性区间[-10,+20]pp，无可信大幅收益，目标未达。主增量5488GPU秒，用户GPU小时上限已取消。完整报告alignment/v13/completed_findings.md；旧正式数据未重跑或覆盖。背景新路线已完成379示范CPU身份/时间核对，仍需新原生环境契约；未训练。以下保留历史快照。

v13最新实际状态（2026-11-08）：独立C0的1000步训练6886968 COMPLETED/2116GPU秒，完整参数/全部loss恢复与原生重复采样通过，CPU6886969完成36秒。固定候选30例6887480已RUNNING，CPU6887481及四模型联合CPU6887487等待依赖。已有AugOnly1000参考6887073 COMPLETED/1403GPU秒，30有效：clean9/10、OOD9/20（光照5/7、背景2/6、传感器2/7）；这是单seed暴露开发子集，不是正式测试。候选尚无完整成绩，不能报告收益。真实loss图见alignment/v13/monitoring/training_completed.json。背景原始状态CPU6887549已完成56秒：41示范/10898状态帧，33训练8验证全部通过固定时间检查，原LeRobot RGB/proprio对应仍未验证，尚未用于训练。用户GPU小时上限已取消，遵守实际Slurm权限。以下保留历史快照。

# Method mapping

Same v12 actual action-conditioned visual-readout relative MSE and moving stop-gradient targets. Only lambda changes to match the first-window H17 weighted auxiliary/action norm to v8 memory consistency. Direct auxiliary action-LoRA gradients remain intentionally present. This does not equalize all gradient effects or establish mechanism causality. No action/future-token interface redesign or extra visual teacher.

完整CPU参考重演与六类错误检测已实际通过；这验证报告/配对守卫，不证明新模型梯度、拟合或鲁棒性。新GPU运行仍为NOT RUN。
