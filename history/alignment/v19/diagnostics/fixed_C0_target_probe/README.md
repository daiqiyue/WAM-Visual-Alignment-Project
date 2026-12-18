# 固定C0参考接口检查

本目录仅检查一种潜在参考接口，不执行新方法训练或rollout。计划在任何新结果之前固定：既有v19初始化/3500 checkpoint，原20验证窗口/10episode加3个预定训练输入，共46次精确C0比较；单独检查异常/RNG/模块与参数恢复、整window拒绝和活跃梯度检查点图的反向。

GPU仅在实际Slurm一张H100上运行；预检CPU先实读全部23输入。没有修改原v19训练/评测的359/490来源，也不改变它的5000与40开发计划。原始只读源码核查在相邻fixed_C0_target_feasibility目录保留。

状态以jobs.json、CPU_preflight.json、status.json、summary.json、CPU_admission.json为准。不存在的文件表示未完成，不把planned或排队当作结果。通过也只证明接口，不等于已训练新方法，更不证明OOD收益。下一训练方法仍未选定。
