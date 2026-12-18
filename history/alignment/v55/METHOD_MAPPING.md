新增已完成证据：三组16全状态恢复通过；两种位置loss各改变112/112动作-reader张量与224/224videoLoRA张量，不只projector，但没有控制收益证明。只读cache适配CPU通过36窗/淘汰检查，hit路径未触发，尚未接入GPU主训练。

[16步完整报告](qualification16_findings.md) · [只读缓存接口范围](cache_interface/README.md)。

---

这是新的Cosmos/原生动作模块改编候选，不称原AGRA/S-VAM完整复现。Theia768特征时间变化norm形成external位置loss目标，原H17 point loss保留；attention KL能同时改变动作/reader和videoLoRA，推理无额外模块。均匀图匹配控制、同C0/LR/采样与恢复契约；不使用OOD或真实未来作为动作输入。

原生训练动作流对同一个观察使用4次扩散噪声抽样，capture实际batch4；同一位置图广播给4次抽样并平均loss，不是4个独立示范。特征仍含当前与未来噪声token，未改归一化、PE、原4步Euler或重规划。

512实际结果：motion-KL自身训练只弱下降约0.62%，heldout几乎等于uniform，尚不能把目标称为充分拟合或有新增语义收益。实际所有原始曲线/不利验证点保留。新v56的全数据试验待实现和执行门禁；原v55资格计划不修改。
