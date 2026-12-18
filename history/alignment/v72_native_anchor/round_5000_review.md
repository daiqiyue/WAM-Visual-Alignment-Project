# 原生接口三组5000步：实际阶段核验

UTC 2026-11-18T13:21:28.265087+00:00。本阶段三组GPU与独立CPU均completed。stage5000门槛通过，按原20k固定预算进入7500，没有扩大预算或续训失败32-token接口。

| 分支 | 同142窗动作FM | 自身辅助loss | 辅助相对起点 |
|---|---:|---:|---:|
| none | 0.00429546 | 0.00000000 | — |
| current | 0.00428804 | 0.59114486 | -0.0566% |
| future | 0.00428748 | 0.49496345 | -0.0642% |

全部308个clean训练episode、4877个不同窗口；71独立validation episodes/142窗不入训练。起点与续段验证边界一致。336个FP32训练张量的参数、optimizer/RNG、下一步更新和移除教师/读出的物理动作恢复检查通过。完整C0已加载，但原163M action DiT主体冻结，仅视频/动作LoRA及新bridge训练；不称完整或从头重训动作头。

前两段实际Slurm分配GPU时间合计7.4083GPU小时（含加载、验证和恢复）。本段GPU none7157287/current7157236/future7157180耗时3767/4494/4640秒，均0:0。共同初始化独立C0，各自恢复自己的2500。新阶段none7158013/current7158014/future7158017已由Slurm核实RUNNING。

动作FM仍接近共同C0；辅助下降不到0.07%，不足以说目标拟合充分、收敛或控制收益。全部8reader/当前未来/两相机3024项已有读出测量保留：[读出报告](/path/to/shared/assets/cosmos_visual_alignment/v73_native_evaluation/progress/20261118T125732464722Z/readout_analysis/findings.md)。不同辅助目标不能按绝对loss横向排名；重复当前教师仅离线参照，不入policy。

独立v76训练能力检查已经完成16更新、精确恢复、去教师部署，并通过实测资源门槛。旧L40S7157872/CPU7157873从未执行，确认PENDING后取消，Slurm耗时0；科学参数完全相同、源码归一化AST及所有科学字段一致的H2007158094已RUNNING，CPU7158095依赖等待。当前观测bridge1e5有512个真实更新；另一条件尚未计为完成。只改变newbridge LR1e-5/1e-3，原actor/video LoRA LR1e-5、teacher、层、head、lambda、784接口、精度/gain全固定。4训练窗反复曝光不是独立示范；没有新闭环或自动扩大训练。[实际方案与资源迁移证据](../v76_bridge_fit_h200/README.md)。

CPU案例隔离已完成：历史64965文件/10261相关记录，额外91.7MB日志146686行流式补查；两份列出所有50可用状态的元数据目录经明确0rollout标志排除，实际/具体计划使用0–8。新40/41/42行、20原始状态文件和210个向量均独立CPU核验，无旧向量或所选行重复。此清单仅为已知扰动下新初始化确认，不能替代未暴露变体final，也不是完整Plus；模拟器物理起点与策略执行尚未运行。旧失败门槛/源码保留。[限定范围的案例清单](../v77_confirmation_case_lock/README.md)。

新计分rollout0，三组新clean/OOD成功率unavailable。原20k后420暴露开发案例仍需完整端点/部署准入；不会用这些结果冒充未见final，或根据最终成绩选择配置。全局OOD接近clean目标未达到。C0先前见过libero_all，后训练只有cleanLIBERO10，无Plus增强/图像/算子入训练。

[动作/视频曲线](/path/to/shared/assets/cosmos_visual_alignment/v73_native_evaluation/progress/20261118T125732464722Z/main_losses.png) · [辅助曲线](/path/to/shared/assets/cosmos_visual_alignment/v73_native_evaluation/progress/20261118T125732464722Z/alignment_losses.png)。原始点保留、训练均值仅辅助、验证不插值。最近完整Shared扫描383.989GB/400GB；新保存前继续实际容量门槛，旧checkpoint/结果不删除。
