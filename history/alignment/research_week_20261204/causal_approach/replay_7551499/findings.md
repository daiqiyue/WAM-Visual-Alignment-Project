# 原生策略实际执行时的阶段识别

全部 40 条旧开发轨迹复现预热状态、完整执行及成败，另核对旧报告中干预周围四个物理检查点。门控仅收到观测本体和时间。两侧持续接触且随后移动的事件只在评分时判定。

| 场景 | 方法 | 有目标事件的轨迹 | 事件前窗口命中 | 无目标事件但仍触发 |
|---|---|---:|---:|---:|
| Clean | clock | 10/10 | 24/30 | 0/0 |
| Clean | observed | 10/10 | 25/30 | 0/0 |
| OOD | clock | 22/30 | 43/66 | 8/8 |
| OOD | observed | 22/30 | 46/66 | 7/8 |
| Background Textures | clock | 6/10 | 10/18 | 4/4 |
| Background Textures | observed | 6/10 | 9/18 | 4/4 |
| Light Conditions | clock | 9/10 | 19/27 | 1/1 |
| Light Conditions | observed | 9/10 | 21/27 | 0/1 |
| Sensor Noise | clock | 7/10 | 14/21 | 3/3 |
| Sensor Noise | observed | 7/10 | 16/21 | 3/3 |

无事件表示本次原生策略没有产生预定的物理事件，触发本身是否有助于补救须由直接闭环判断。

[逐案例](cases.csv) · [无事件时指垫距离](summary.csv)
