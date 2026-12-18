# 动作实际读取位置的clean-only对齐资格测试

[冻结计划](plan.json) · [真实作业](jobs.json) · [执行器状态](controller_status.json) · [已完成前置只读证明](../v54/findings.md)。

三个独立C0条件：point_control保留普通Theia H17特征对齐；uniform_attention额外对齐均匀位置图；motion_attention额外对齐clean教师时间变化位置图。后两者共用固定系数0.00032764076018989034。均保留原动作/视频FM、point cosine0.1、原生动作DiT、视频LoRA与8路reader、LR1e-5。没有新增模型参数、教师或图像增强，不把旧eval环境加入训练。

新loss读native block14实际动作offset2(query3)对当前external196patch的条件注意力。教师真实未来+2只作loss目标，推理不带教师、projector或capture。语义目标不是分割标签；均匀图对照帮助排除仅改变注意力熵的解释。

先各16真实更新和独立CPU完整恢复核验；三组都通过后，各自重新从C0做512次四窗口拟合，保留20固定heldout窗口和原始学习点。512不是全数据充分训练，不把四窗口的不同噪声算独立示范。资格后需审阅真实指标、成本再决定全数据；没有自动提交main或新rollout。

CPU预检7106806，跟进执行器7106807已提交，不等于GPU训练完成。计划来源SHA bbb40913923e4e25d06fa6ee72e96ac5dfffaf8307e901aee3da2016c3cd387a。预计新增资格存储预留1.5GB；叠加旧在途保守条件预测398.512GB/400GB，并非未来实测峰值。实际写入前仍查整个共享目录；旧日志/checkpoint不删。
