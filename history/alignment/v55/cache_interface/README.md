# 只读Theia目标接口：CPU已通过，尚未用于主训练

CPU7107299 COMPLETED62秒：固定16训练窗+20独立验证窗，160次实际payload读取含淘汰后重读，与原缓存loader的784位置/FP32值逐元素相同。构造与target调用不改变CPU随机数。逐个读取核对RGB SHA、teacher identity、14×14×768 BF16 shape/dtype与finite，RAM最多64条，0新编码、0特征文件写入，无live teacher模型。

缓存命中路径没有在本测试中触发（hits0），不声称该路径或所有64024payload已遍历。既有GPUv54/v55已经在固定窗口上核对过liveencoder与缓存相等；后续若采用该接口，还须在实际训练前缀核对损失/更新，并保留同teacher/preprocessing/目标配置。这里只提供效率适配，不修改仍运行的512训练，不准入新主训练。

[完整真实测试](result.json) · [只读接口实现](teacher.py) · [固定测试来源](plan.json)。
