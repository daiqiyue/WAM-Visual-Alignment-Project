# 完整动作头实现与零更新检查：已完成

UTC 2026-11-18T20:04:56.389164+00:00。GPU7161422与独立CPU7161423均COMPLETED0:0；没有新增训练步骤、rollout或持久模型checkpoint。

`head.py`明确区分参考权重+LoRA、参考权重+完整微调、原架构随机初始化+完整训练；拒绝随机初始化却只训练LoRA。原native163,073,544参数加现有475,136 LoRA参数，共163,548,680参数可训练。FP32主参数经可微cast保留原BF16 base与FP32 LoRA计算，动作采样协议不变。随机头与发布头计算dtype分布相同。

## 实际证据

- CPU7161197完成真实发布架构构建及独立小fixture检查；真实GPU另行验证，不能混称。
- 真实C0/旧none20k、固定4验证窗/2episodes、learned32与native784共16组：规范化及环境动作逐字节一致。动作初始噪声BF16、时间1000/750/500/250和位置0–7一致。
- 两次完整头梯度检查仅用clean训练样本；311个参数张量均有梯度，FP32且finite，native主体获得非零梯度。未构建优化器、未step，原权重不变。
- 八个不同实际Cosmos层输入在对应4步采样中被正确读取，零残差保留native输出；32-token外层保持BF16 memory。
- 完整actor零更新state_dict在内存保存/恢复精确；随机初始化完整原架构finite前向通过。没有完成优化器或完整策略训练恢复、短训练、小样本拟合、闭环或OOD验证。
- 原始测量中的no_grad与grad-enabled FM分别保留，不将不同计算路径数值混称相同。

## 失败与资源

第一次GPU7161290因新诊断把32个视觉token误当动作维度而失败；实际动作8维、8步，发布配置与现有真实GPU结果交叉核实后修正检查。原源码/日志/失败保留在GPU_attempt0_failed_7161290。不是策略失败，也不改模型或科学协议。

失败572秒+成功236秒=808 GPU秒（0.2244 GPU小时），含加载/检查；独立CPU复验2秒。Shared最近测量386,007,045,120 bytes，低于400,000,000,000 cap。未删除旧结果。

[实际GPU与独立CPU报告](/path/to/shared/assets/cosmos_visual_alignment/v82_action_head_contract/GPU_7161422/findings.md) · [完成回执](completed.json) · [成本审计](final_accounting_and_result_audit.json)。

训练仍暂停。新的完整/随机头目前只是已验证的实现，不能声称已训练或带来收益。
