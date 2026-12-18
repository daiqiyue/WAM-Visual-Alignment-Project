# 已有DINOv3密集patch与Theia的同状态诊断

复用同一批30对/10任务、五时刻/两相机图像。只新提取冻结DINOv3的patch，Theia完全复用缓存；无策略、训练或新rollout。

| 类别/相机 | Theia patch cosine | DINOv3 patch cosine | Theia绝对误差/自身clean变化 | DINOv3同指标 | Theia动态误差比 | DINOv3动态误差比 |
|---|---:|---:|---:|---:|---:|---:|
|Light Conditions/both|0.9143|0.9616|1.9575|1.5089|0.7084|0.8106|
|Light Conditions/external|0.8965|0.9647|3.0759|2.0556|0.8274|0.9247|
|Light Conditions/wrist|0.9320|0.9585|0.8392|0.9622|0.5894|0.6965|
|Background Textures/both|0.7344|0.8304|3.2902|3.4153|0.8191|0.8527|
|Background Textures/external|0.7452|0.8567|4.8228|4.6503|0.6380|0.6685|
|Background Textures/wrist|0.7236|0.8041|1.7576|2.1803|1.0003|1.0370|
|Sensor Noise/both|0.7365|0.8375|3.7869|3.3333|1.5801|1.4009|
|Sensor Noise/external|0.4731|0.6750|7.5737|6.6665|3.1603|2.8019|
|Sensor Noise/wrist|1.0000|1.0000|0.0000|0.0000|0.0000|0.0000|

所有分组先任务内平均，再跨可测任务平均，独立任务总数10。比值只在两个教师均有非零clean变化的相同点比较；各自和成对可用行数完整保留于JSON。零变化delta记unavailable，不插值；不同教师MSE不直接排名。更高cosine或更低比值不证明信息更丰富或控制受益。传感器腕部RGB不变，零误差不算鲁棒性。

| 教师 | 类别/相机 | 正确配对优于9其他任务 | 平均配对margin |
|---|---|---:|---:|
|DINOv3_patch|Light Conditions/external|50/50|0.1516|
|DINOv3_patch|Light Conditions/wrist|50/50|0.2735|
|DINOv3_patch|Background Textures/external|50/50|0.1165|
|DINOv3_patch|Background Textures/wrist|50/50|0.1825|
|DINOv3_patch|Sensor Noise/external|39/50|0.0823|
|DINOv3_patch|Sensor Noise/wrist|50/50|0.2886|
|Theia_encoder|Light Conditions/external|50/50|0.2120|
|Theia_encoder|Light Conditions/wrist|50/50|0.3732|
|Theia_encoder|Background Textures/external|50/50|0.1871|
|Theia_encoder|Background Textures/wrist|50/50|0.2819|
|Theia_encoder|Sensor Noise/external|28/50|0.1031|
|Theia_encoder|Sensor Noise/wrist|50/50|0.4241|

50个时间/视角点相关，只来自10任务；这是相同场景配对检索，不能当作任务语义准确率。完整所有点、负例重复计数及来源保留。

DINOv3使用已有B/16权重、FP32权重/BF16 autocast，去掉CLS和4个register，保留原生14×14 patch；当前Robust-WAM使用CLS且权重BF16，不能声称本诊断与其读出路径逐位等价。两相机独立full-frame area224+ImageNet；Theia使用自己的固定处理器，教师和预处理差异均记录，不声称单一loss因果效果。

**本报告不自动准入策略训练。** 后续须实际审阅稳定性与信息保留，再决定是否做clean-only小样本拟合、梯度、恢复和无泄漏检查。OOD特征保存在独立诊断目录，绝不进入训练缓存。

[全部原始300行](probe_results/measurements.csv) · [配对检索全部点](probe_results/paired_task_retrieval.csv) · [完整比较](probe_results/teacher_comparison.json)
