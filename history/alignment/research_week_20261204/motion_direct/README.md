# 八步手位移校准开发评测

每个任务取一个 clean、光照、背景纹理、传感器案例，各组使用相同的旧开发开局。三组校正策略运行 120 条闭环，原生 40 条复用。状态与成功率以逐次结束并经核验的原始记录为准。

- [实验协议](protocol.md)、[案例和来源锁](lock.json)、[当前进度](progress.json)。在本目录运行 progress.py 会重新核对已结束 trial 的动作与模拟器记录。
- [只用 clean 的训练与验证结果](../motion_calibrated_actions/results/findings.md)、[动作误差配对](../motion_calibrated_actions/results/paired_action.csv)、[210 个导出验证值](export_proof.json)、[团队共享存储回执](shared_receipt.json)。
- GPU 作业 7550816（clean）、7550817（背景）、7550790（光照）、7550791（传感器）。分组原始证据在各自 GPU_作业号 目录；每个 verified.json 对应一条真实、已结束的 rollout。
- 汇总 CPU 7550833 依赖四个 GPU 分片通过，届时产生 result/findings.md、result/cases.csv、result/comparisons.csv。尚未完整的分母禁止解释为全套成功率。
- [启动时的身份核验修正](initial_provenance_check/failure.md)。两个初始作业均在策略加载前退出，未产生被评分的尝试。

120 条新增直接开发 rollout 已全部结束，40 条历史原生轨迹逐案核对。四组 clean 均为 10/10。OOD 分别为原生 18/30、本体 18/30、DINOv2 16/30、错配 17/30；该运动校准未显示额外的闭环收益。DINOv2 与原生在全部 30 个 OOD 案例的平移命令均有变化，1 例转为成功、3 例转为失败。 [成功与逐案例](result/findings.md) · [真实执行命令差](result/executed_command_pairs.csv)
