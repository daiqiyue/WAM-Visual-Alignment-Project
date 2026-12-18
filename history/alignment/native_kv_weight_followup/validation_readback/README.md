# 固定验证数据配对分析（已实际执行）

先保存`plan.json`，再执行`paired_validation.py run`。六组比较、三个动作指标、10,000次episode重采样、固定随机种子90517，均在读取差值前确定。相同142窗口/71个独立验证episode；一个episode两个窗口，不能当142个独立示范。

[实际报告](CPU_20261124T134331Z/findings.md) · [精确统计和来源SHA](CPU_20261124T134331Z/summary.json) · [原始逐窗口差值](CPU_20261124T134331Z/paired_windows.csv)。

0新增模型/仿真/GPU调用、0训练，所有checkpoint与固定OOD评测均不变。重采样区间只描述固定任务内这些验证episode，不代表训练seed或新任务泛化，不是闭环成功率区间。
