# 多层读取模块的小样本拟合检查

完整H200 GPU更新/恢复、两组独立C0与独立CPU校验通过。只改新bridge学习率；其余设置固定。

| bridge LR | 训练窗口新噪声辅助loss | 独立验证辅助loss | 独立验证动作FM |
|---|---|---|---|
| 1e-05 | 0.459211→0.459002 (-0.05%) | 0.495281→0.495293 (+0.00%) | 0.004339→0.004406 |
| 1e-03 | 0.459211→0.458342 (-0.19%) | 0.495281→0.495512 (+0.05%) | 0.004339→0.004593 |

Four train windows across four tasks, 128 repeated exposures/window/condition; new-noise fit checks are not independent demonstrations. 142 fixed windows/71 heldout episodes measure representation/action validation, not clean or OOD control. Bridge learning rate affects action and alignment jointly, not an isolated alignment-loss causal effect.

没有新闭环成功率，不能把拟合改善当作OOD收益。没有改正在运行的v72三组。
任何后续扩大训练需要同优化器的无对齐对照；本作业不自动提交主训练或评测。
