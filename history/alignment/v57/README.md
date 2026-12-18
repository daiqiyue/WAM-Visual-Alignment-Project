UTC 2026-11-16T13:14:05.843000+00:00：全部150相机/配对clean开发rollout已COMPLETED并终审；Camera无对齐10/20、Theia11/20、关系9/20、跨视角9/20、时间阶段10/20。三种新方法没有超过普通Theia，未确认稳定收益。四次0动作中断和成本保留，真实策略失败不重跑。[完整结果](completed_evaluation_findings.md)。

# 相机视角变化：三方法与两个匹配对照的独立开发评测

[锁定协议](evaluation_plan.json) · [30个固定案例](case_selection.csv) · [实际作业](controller_jobs.json) · [动态状态](controller_status.json)。

之前三方法的20k成绩只覆盖光照、背景、传感器，没有直接检查跨视角目标在相机位姿变化中的控制表现。本轮复用已完成的baseline、普通Theia、关系蒸馏、跨视角、时间阶段5个seed0/20k checkpoint，不训练、不选新的checkpoint、不修改学生或教师。

每个LIBERO10任务确定性选相机最低和最高可用官方难度各一个，层内用固定salt/name哈希选取，不看成功率/动作/录像。各任务可用难度不同，task_lowest/task_highest是任务内层级，不是跨任务统一难度。20个相机案例均官方row0/seed7；再加10个相同物理起点的clean参考，因为旧开发clean使用row7/8不能混当配对。5模型×30案例，最多150条新rollout。

CPU检查实际5个模型SHA、30官方文件/案例、238来源绑定及CLI导入，先预留1.5GB并全目录扫描。只有实际CPU完成后提交baseline3个十例shard；全部baseline基础设施通过后提交其余4模型，不根据成功率准入。每个GPU严格恢复原参数、删除loss-only projector、teacher=None，并先测原生Policy/IPC等价。每trial重置counter/cache/RNG，保持native4Euler/replan8/8x7、动作归一化和未来Gaussian位置。所有结果（包括真实520步失败）保留，不自动重跑GPU。

新的配对Policy把canonical starts写到自己的Shared目录，完全不修改v34/v3/v4等旧目录。相机案例用官方Plus wrapper，从运行环境实际读取5个角度/尺度参数并逐项检查，记录真实agentview位姿；请求原始物理状态及10步warmup后的RGB/proprio/state guard均保留。其他模型必须和baseline同案例起点一致，执行后轨迹自然分歧。

这20个相机变体现在明确成为新开发曝光。旧reservation只是未锁模型的候选库存，保持原文件不变；新增[曝光清单](development_exposure_addendum.json)必须被未来正式清单排除。不是v3 final、未见final、全部419个相机变体、完整Long或整个Plus。所有逐案例胜负一起报告，不用本结果选择参数或checkpoint；一个seed/20camera案例只作探索。

模型/录像/初始状态/图表等资产在课程Shared，代码与小日志在personal。旧文件不删除；Shared硬上限400GB。新增1.5GB预留叠加已有固定在途条件预测为390.182GB，不是未来实测保证，写入前仍查整个目录。当前未产生本轮成功率，排队不计完成。
