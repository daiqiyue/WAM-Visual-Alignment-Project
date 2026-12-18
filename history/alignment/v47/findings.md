# Theia预训练DINO输出层：已有特征的CPU诊断

原Theia实验有意使用encoder768维patch；本次比较同一权重的预训练DINO输出层，不把原实现称为漏加载错误。固定单一输出层，不重新编码图像、不拟合参数、不启动策略训练。

| 扰动 | 表示 | patch cosine | 绝对误差/自身clean时间变化 | clean时间相对变化 |
|---|---|---:|---:|---:|
|Background Textures|raw|0.7344|3.2902|0.3601|
|Background Textures|pretrained_DINO_readout|0.7839|4.1837|0.2735|
|Light Conditions|raw|0.9143|1.9575|0.3601|
|Light Conditions|pretrained_DINO_readout|0.9284|2.1189|0.2735|
|Sensor Noise|raw|0.7365|3.7869|0.3601|
|Sensor Noise|pretrained_DINO_readout|0.7451|4.7464|0.2735|

raw网格14×14/768，readout网格16×16/1024。只比较各自空间内的cosine和无量纲误差，不用不同空间的MSE或范数排名。输出是Theia预测的DINO表示，不是运行真实DINO教师。

CPUFP32输出层读取已有BF16缓存，不能声称与将来GPU BF16训练数值完全一致。无CLS接口已按原类验证；冻结输出层输入梯度测试仅证明该层可微，不证明任何策略对齐梯度/性能。传感器腕部未变，分开报告。

附带同视角/时刻跨任务配对区分margin，防止将常量表示误称更鲁棒；它仍不是语义准确率。无新教师/编码/渲染/rollout或训练更新，所有OOD特征保持诊断隔离。

[全部结果/严格载入和梯度](result.json) · [600原始行](measurements.csv)

实际决定：暂不准入该输出层的策略训练。cosine虽提高，但三类按自身clean时间变化归一化的OOD误差均上升，clean时间相对变化变小；跨任务区分margin也降低，外部传感器top1从50/50变为45/50。不能仅凭cosine变高启动大规模训练，也不能据此证明它对控制一定无用。本次CPU132秒、0GPU/训练/rollout。
