# 已完成：原端点精确重现，模块影响均未显示改善

[实际报告与下一项对照](findings.md) · [全部成本](final_accounting_and_result_audit.json)。

# 16步后FM恶化的模块拆分：零更新诊断

UTC 2026-11-18T21:07:29.851091+00:00。GPU7162129已实际RUNNING；独立CPU7162139仅afterok等待。尚无模块效果结论。

复用v84冻结方案与原0/16checkpoint、原20训练池/20独立验证窗口；四个条件为initial_all、trained_head_only、trained_nonhead_only、trained_all。动作头只指action_model.native.*；非动作部分包括video LoRA、状态预测/投影与未使用监督头。所有参数临时换入仅用于诊断，不更新优化器、不新增rollout或保存新模型。

必须先重现原始两个端点的全部80项窗口loss，再解释两个混合条件；保存全部160窗口观测，不当作160独立示范。报告包含非线性交互，不把loss变化当控制收益，也不能单凭nonhead组将原因归给视频主干。

[锁定方案](plan.json) · [实际执行](execution.json)。完成由completed.json记录，排队或运行不计完成。v84的6×512与大训练未启动，旧失败模型不续训。
