# Clean动态子空间：CPU诊断完成，暂不准入策略训练

固定rank32，从308个clean训练episodes的616固定附近窗口拟合；241472个相关patch时间差分，不是独立示范。拟合代码只读训练缓存，没有验证/OOD图像参与。basis9.56MB，CPU拟合189秒，独立只读诊断150秒，无新增教师编码、策略更新或rollout。

训练时间变化方差保留35.102%，绝对能量保留30.522%，全训练均值能量占比由13.585%变为7.663%。这些指标不能证明抗扰动或信息充足。拟合后冻结basis，全部旧30短起始同状态配对/10任务用于诊断；原Theia全部数值逐点复现误差0。

| 类别/视角 | Raw patch cosine | Motion32 cosine | Raw绝对误差/clean变化 | Motion32同指标 | Raw动态误差比 | Motion32动态误差比 |
|---|---:|---:|---:|---:|---:|---:|
|Light Conditions/both|0.9143|0.9411|1.9575|1.9475|0.7084|0.6386|
|Light Conditions/external|0.8965|0.9276|3.0759|3.2156|0.8274|0.7446|
|Light Conditions/wrist|0.9320|0.9545|0.8392|0.6795|0.5894|0.5327|
|Background Textures/both|0.7344|0.7670|3.2902|3.7462|0.8191|0.7882|
|Background Textures/external|0.7452|0.7765|4.8228|5.7731|0.6380|0.5543|
|Background Textures/wrist|0.7236|0.7575|1.7576|1.7193|1.0003|1.0222|
|Sensor Noise/both|0.7365|0.7734|3.7869|4.3336|1.5801|1.6918|
|Sensor Noise/external|0.4731|0.5469|7.5737|8.6671|3.1603|3.3836|
|Sensor Noise/wrist|1.0000|1.0000|0.0000|0.0000|0.0000|0.0000|

所有均值先任务内，再跨可测任务；比值只比较两个表示都能测到非零clean变化的点，各自可用点数完整保留。不同维度的MSE不直接排名。传感器腕部RGB未改变，零误差不作为鲁棒性证据。

| 类别/视角 | Raw正确配对胜9其他任务 | Motion32同指标 | Raw margin | Motion32 margin |
|---|---:|---:|---:|---:|
|Light Conditions/external|50/50|40/50|0.2120|0.1156|
|Light Conditions/wrist|50/50|50/50|0.3732|0.4010|
|Background Textures/external|50/50|28/50|0.1871|0.1175|
|Background Textures/wrist|50/50|36/50|0.2819|0.3377|
|Sensor Noise/external|28/50|16/50|0.1031|0.0687|
|Sensor Noise/wrist|50/50|50/50|0.4241|0.4484|

50个时间/视角点来自10任务，彼此相关。这是同场景配对检索，不是任务语义准确率或控制成功率。

**本候选不准入GPU策略训练。** 虽然三个类别patch cosine都提高，背景绝对误差比3.2902→3.7462、传感器3.7869→4.3336；背景外部检索50/50→28/50，腕部50/50→36/50，传感器外部28/50→16/50。光照动态误差和腕部绝对误差有改善，不能隐去；总体不足以支持这一个低维候选。

这支持“从clean时间变化保留较大方差，不等于隔离出有用的鲁棒语义”这一有限判断。投影可能丢掉场景/定位信息，但没有控制实验，不能称已经证明控制退化；也不能否定所有rank或所有子空间方法。rank32在诊断前固定，本轮不根据旧开发结果扫rank或改basis。

下一步优先完成现有DINO20k和从头多层动作头50k，以及对应既定闭环评测。新候选的负证据保留，不追加新GPU小试或声称OOD收益。

[全部原始600行](diagnostic_results/measurements.csv) · [全部配对检索](diagnostic_results/paired_retrieval.csv) · [图表](diagnostic_results/comparison.png) · [完整证据](diagnostic_results/summary.json) · [clean拟合来源](fit_results/summary.json)
