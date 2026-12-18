# 已训练32状态并行读取：动作与数值使用检查

目的：在现有固定5000-step模型中，核实预测状态经过新增并行attention后实际改变多少动作，以及原BF16加法中有多少元素发生可表示变化。不是训练续步，不是新闭环消融，也不替代完整OOD矩阵。

固定none/current/future三组；复用v93训练前固定的20个独立clean验证窗口，每模型四条件：native、zero_states、zero_response、native_replay。zero_states置零全部32预测状态；zero_response关闭整个额外并行响应。二者均不能称为仅移除未来。32状态为near/far两个未来组，并无T0组。

保留原784 memory、多层bridge、动作位置/采样/归一化与计算精度。教师与仅监督头在真实checkpoint恢复后移除，真实未来不进输入。所有条件的RNG状态必须不变，native重放必须精确；不放大残差，不改BF16。

CPU7167002实际COMPLETED，已知小残差FP32可见而BF16不可见的数值fixture、hook顺序/清理和无额外RNG均通过。它不是已训练策略结论。

GPU7167003已在PACE ICE H100 node012-8实际RUNNING，当前读取模型/预处理或前向，未有完成回执前不报动作或RMS结果。独立CPU7167053 afterok等待，将重算CSV全部差值、重放字节、实际加法dtype、各层路由与固定窗口来源。

严格来源：plan.json固定124个源文件，verification_plan.json独立固定128项来源。small CSV/JSON为personal中的实验报告；没有新checkpoint、视频、隐藏层缓存或其他大资产。

## 2026-11-19T05:15:32.990172+00:00 已完成

GPU7167003 COMPLETED0:0/509秒，三臂60模型窗口、240主诊断预测chunk均完成；CPU7167053 COMPLETED0:0/3秒，独立重算1920动作行、7680实际attention相加记录及全部来源/重放通过。先前RUNNING文字为历史阶段。实际结论见[findings.md](findings.md)、[completed.json](completed.json)、[interpretation.json](interpretation.json)。
