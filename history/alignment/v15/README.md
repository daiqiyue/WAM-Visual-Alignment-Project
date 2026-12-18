# v15已完成：光度增强＋读取对齐

主入口：[完整发现](completed_findings.md)。独立C0、seed0、固定2000步训练及40条新开发rollout均已完成、终审通过；旧v14三组120条只读复用。

新增方法clean9/10、OOD17/30，匹配光度基线10/10、19/30；OOD两增四损，历史共同失败9例仍0/9，没有可信净收益。保留真实520步失败和全部负结果；总体目标未完成。

证据入口：training_plan.json（219冻结源）、full_native_photometric_readout_admission.json、training2000_findings.md、evaluation/summary.json、evaluation/by_case.csv、evaluation/paired_cases.csv、monitoring/completed_development40/report.md。原始训练曲线monitoring/training2000_attempt0/；所有大checkpoint、图像及录像仍在团队共享盘。

实际作业：smoke6890216完成584秒；训练6890338完成3473秒；训练CPU6890339完成114秒；闭环6890991完成1694秒；完整结果CPU6890992完成15秒；图表CPU6891176完成10秒。新GPU合计5751秒，非全项目成本。

这是单seed、40个已暴露开发起点、三类视觉OOD子集，不是新正式或完整LIBERO-Plus。v3/v4/v14结果和协议/哈希不覆盖。原阶段状态文件已归档evidence/documentation_snapshots/。

下一项实际行动：v16 CPU官方光学扰动覆盖检查6891582已提交，模型配置/训练尚未确定；不继续当前分支盲目续训，不新增教师/动作头/LR或改原动作协议。
