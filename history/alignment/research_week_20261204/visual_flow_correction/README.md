# 用当前视觉修正动作生成的第三步

在每一块八步动作生成到第三次去噪时，保留原生动作头的七维预测，再用一个在 clean 示范上拟合的小模型修正该步的速度。第四次去噪按原策略读取视频特征并完成动作。正确视觉与打乱训练配对的视觉模型共享结构，另有只用任务、本体、动作块位置及原生预测的对照。图像来自当前的外部和腕部相机，DINOv2 在线特征增加推理成本。

[固定训练与直接评测条件](protocol.md) · [原生采样与干预位置](sampling.py) · [clean 训练及真实采样验证](clean.py) · [拟合与权重恢复](fit.py)

[拟合与恢复记录](fit/completed.json) · [持出示范的完整动作采样验证](validation/findings.md) · [锁定的直接评测](development_lock.json)

[综合结论及后续决定](round_findings.md) · [直接开发成绩](development/findings.md) · [独立物理回放](CPU_7553295/findings.md)
