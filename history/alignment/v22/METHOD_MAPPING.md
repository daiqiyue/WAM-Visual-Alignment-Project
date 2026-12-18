v22终态：仅增加训练动作梯度token权重；匹配控制结果负向，不是原三篇论文复现。下一项只改变global784→每latent时间392的权重归一化。完整证据见 /path/to/Conv_AI/alignment/v22/completed_findings.md。原方法细节保留如下。

v22只改变同一Memory相对MSE的停止梯度token权重；原数据/teacher/λ/head/LR保持。梯度来自当前clean动作监督loss，不是attention概率或未来真实图像输入；离线加权过程推理移除。

数学和实际状态见README.md/current_state.json。
