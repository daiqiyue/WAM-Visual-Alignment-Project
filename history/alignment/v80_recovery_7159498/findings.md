# OOD首帧精确匹配中断：证据与受控恢复

UTC 2026-11-18T17:05:38.260458+00:00。固定checkpoint/原始评测协议不变，0新训练。

已完成clean：none/current/future各20/20，60条全部GPU/CPU核验通过。OOD有效结果继续累计，不能用不完整且不平衡的计数判断方法收益。

三项GPU任务7159498、7159500、7159501在首次策略动作前被原canonical guard拒绝，completed_trials=0、steps=0、actions.npy为空。它们不是策略失败；全部旧case文件、视频、source_snapshot、状态和日志已归档保留。

三项raw init和post-warmup float64 simulator state均与原参考逐位相同；原断言在写actual图像/proprio/instruction哈希之前失败，因此不能倒推出是哪一个字段不同。两项发生于同一sensor案例，其中同一节点另一个模型通过，所以未做节点级故障结论，也未增加节点排除。

CPU7159894已COMPLETED0:0：真实已保存观察的输入复制/动作调用委托/CPU RNG不变，且原始真实断言仍会拒绝故意损坏的图像。测试不等于GPU数值已通过；每项恢复还必须先通过两次严格零策略动作首帧重建、原路径vs诊断路径GPU物理动作逐位一致，再运行原20例。

恢复只针对上述0动作基础设施任务。已完成的成功和真实520步失败不重跑，不更换checkpoint、不改案例、不放宽任何hash/epsilon、动作规范、时间精度或位置编码。所有新捕获的当前观察仅作诊断，不进入训练。

已提交恢复GPU{'future-s4': 7160049, 'current-s5': 7160050, 'future-s5': 7160051}，原节点零动作诊断7160048；当前仍受节点资源等待，排队不计完成。新仅评测CPU7160052已接续；完整配对分析CPU7160053仅afterok新控制器。

原配对分析7158863因afterany控制器依赖提前启动，在缺少完整420结果文件时被检查拒绝，未生成假结果。旧日志保留；新依赖改为afterok。失败GPU总1133秒和诊断成本另计，最终cost_audit包含所有尝试，不只统计成功作业。

独立已验证总数280/420，其中clean60、OOD220/360；每臂完成数（含clean）{'none': 121, 'current': 89, 'future': 70}，共同完成案例70。最终clean/OOD对比仍待全量固定病例，不按目前结果调参。

已完成部分与下一命令：读取原节点/恢复任务的reset_probes完成记录和GPU_capture_passthrough.json，只有严格首帧及GPU委托通过才接续原guard；若再次不匹配，保存真实actual_current.npz并排查具体字段，不盲目重复。

## UTC 2026-11-18T17:29:00.472130+00:00 更新

原节点探针7160048已COMPLETED0:0，两次五字段全部精确一致，原失败未复现，根因仍未知。恢复7160049严格两次重建和真实GPU原路径/捕获路径动作一致性通过，原plus_t05_c0_v0_i07首例已有效完成；整shard仍运行。7160050/7160051仍排队，不计完成。最新独立有效333/420；不新增训练或放宽guard。

## UTC 2026-11-18T18:01:57.124149+00:00 三项首例恢复核验

7160049/7160050/7160051两次重建全部精确匹配；三个真实GPU动作passthrough全部np.array_equal；原失败的三个首例现均完成且通过独立完整validate（含reset、全部chunk seed/counter、case/checkpoint及视频）。各20例shard仍运行，不记整项完成。原异常仍无法复现，具体根因未知；原记录全部保留、guard不放宽。详见alignment/v80_native7500_evaluation/guard_recovery_audit/20261118T180157124149Z/summary.json。
