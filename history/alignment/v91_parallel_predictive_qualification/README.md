# 新C0预测表示通道：16更新保存恢复资格

前置v89完整C0/GPU+CPU与v90wrapperCPU已完成。仅新C0三臂none/current/future各16保留更新+2恢复重放；原旧模型不续步、不运行OOD、不自动准入512/5000主训练。需先通过同底座物理动作0更新一致，再开始16更新。

三臂架构/初始化/采样相同，只有视觉loss目标不同。保留native784路径和原BF16动作头（主体冻结、LoRA微调，不是从头动作头）。全新预测器/reader/监督头LR1e-4，原video/actionLoRA和bridge1e-5；lambda固定0.1，不宣称梯度比例匹配。仅cleanLIBERO训练前缀和独立验证，不引入Plus或增强。

16步只证明更新/非零AdamW恢复/去教师物理动作/重置能否正常工作，不证明充分拟合或控制/OOD收益；状态以实际jobs和completed.json为准。保留全部旧文件，Shared总限400GB，预留覆盖所有3资格及atomic峰值。
