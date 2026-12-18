# 固定空间去均值：已有Theia特征的CPU诊断

只复用v43的30对同状态clean/OOD、350个已有特征。固定操作为每张图减去196个patch的空间均值，不拟合参数、不扫配置。原始cosine逐项复现，OOD特征不进入训练。

| 扰动 | 表示 | patch cosine | 绝对误差/自身clean时间变化 | clean时间变化保留比例 |
|---|---|---:|---:|---:|
|Background Textures|raw|0.7344|3.2902|1.0000|
|Background Textures|per_image_spatial_center|0.7087|3.0578|0.9727|
|Light Conditions|raw|0.9143|1.9575|1.0000|
|Light Conditions|per_image_spatial_center|0.9077|1.8630|0.9727|
|Sensor Noise|raw|0.7365|3.7869|1.0000|
|Sensor Noise|per_image_spatial_center|0.7267|3.4503|0.9727|

去均值也会改变特征内容和范数，不能仅凭绝对误差减少就说更鲁棒；因此同时报告各自/共同原始时间变化分母和保留能量。外部/腕部所有拆分和原始600行均保存。传感器案例腕部RGB未变，不能据此声称抗噪。

本次0GPU、0教师编码、0训练、0新rollout。不自动准入新方法；先结合真实结果判断这一个操作是否提供下一项训练的依据。

[完整结果](result.json) · [全部原始配对行](measurements.csv)

实际决定：本次不准入空间去均值的策略训练。三类扰动cosine均下降，归一化误差减少有限；不能据此宣称解决了背景不变性。保留全部负结果，继续已经运行的匹配通道/训练充分性/clean运动加权实验。
