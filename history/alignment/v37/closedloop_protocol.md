# 20k基线的固定开发评测

案例完整沿用已暴露的v36开发40例：每个LIBERO-10/Long任务一个clean、一个光照、一个背景纹理、一个传感器噪声案例，全部init_state_id=7、policy seed=7。选择规则不依赖随机action head的新成绩。案例列表digest为 `062d4438381921ec7a80a392b4f2f62c01d3441c79c5202aadf5036a37b26aaa`，它是案例列表的规范JSON摘要，不是整个协议文件的SHA。

只评测预先指定的20000步checkpoint，不能从10k/15k/20k中根据开发成功率挑一个。必须先有真实训练成功、独立CPU完整恢复/覆盖核验和新接口部署检查。先执行第一个10例分片，检查基础设施和起点/RNG契约；无论第一片成功率如何，契约通过后运行剩余30例。

最多40条新rollout。保留原生四步动作采样、每次执行8动作、物理动作归一化、环境step limit和录像。每个trial重置counter、缓存与RNG；真实520步策略失败不为改善结果重跑。状态自然分歧，只要求相同起点和随机数规则，不声称完整轨迹一直处于相同状态。

40条旧20k无对齐warm参考结果只读复用，并冻结逐文件SHA。它与随机完整head有不同的动作初始化、桥接与更新范围，只作参考，不是某个alignment loss的对照。新实验也不是完整或未见LIBERO-Plus，不混入v3正式结果。

CPU执行器7079734已启动，自动等待逐段真实完成，绘制实测曲线，冻结实际20k权重SHA，再推进四个新评测分片和汇总。不把queued/running当completed。当前未达到20k，新增闭环结果仍为空。

[完整冻结协议](closedloop_protocol.json) · [任务/扰动对应CSV](closedloop_cases.csv) · [实际执行器状态](continuation_status.json) · [最终模型/评测契约：完成核验后才生成](evaluation_plan.json)
