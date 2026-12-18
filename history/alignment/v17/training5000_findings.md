# v17：四个新增模型已完成5,000步，三seed全曲线与恢复终审已完成

四个新增模型均已真实完成固定5,000步并独立通过CPU终审。旧seed0两组只读复用：合计六个模型，全部保留0/500/1000/2000/2500/3500/5000的原始验证点。CPU曲线作业6896863完成17秒，两张图已经AI实际查看，human review=0。

四个终审检查336个可训练张量和optimizer有限、初始化/来源绑定、锁定checkpoint与实际恢复的全部payload精确相等、参数和下一更新全部loss/增强精确恢复、原生四步8×7动作采样精确重复。新完整训练GPU作业全部COMPLETED、ExitCode0。

| Seed | Clean动作FM | 官方光学动作FM | 光度动作FM | 背景动作FM | 光学memory误差 | 视频FM |
|---|---:|---:|---:|---:|---:|---:|
| 0 | -0.069% | -3.630% | -1.907% | -4.503% | -26.113% | -0.077% |
| 1 | +0.486% | -3.513% | -1.949% | -3.600% | -25.812% | +0.019% |
| 2 | -0.906% | -2.824% | -2.254% | -4.131% | -26.893% | -0.044% |

表为memory对齐相对同seed增强对照的百分比变化，负值表示误差较低。Memory误差是未乘0.1权重的actual actor memory相对MSE，来自移动stop-gradient clean学生参照；不是S-VAM语义／几何蒸馏loss，也不是固定教师精度。

三个seed的官方光学、背景、光度动作FM均较低，对齐目标验证误差明显较低。Clean相对差异小且方向混合；从3500到5000，seed1两组clean误差均小幅回升，seed2增强对照也略升，seed0仍降低。这不足以证明全局过拟合或充分收敛，但也不支持只因辅助loss下降就自动追加训练。全部原始点与late变化保留findings.json。

各锁定模型5000动作更新，4878次有效视频FM，1987个不同窗口／308个训练episode；六组样本顺序和增强记录完全一致。原71验证episode未进训练；曲线使用同20窗口／10episode，多次噪声与reader不是新示范。恢复审核包含被丢弃的探针更新，其成本已计入作业时间，不改变锁定模型。

四个新checkpoint在任何新增闭环成绩之前全部绑定；原调度器6896805已完成9秒，自动提交6899872/6899873/6899874/6899875，每组40个旧开发case，共160条新增rollout。实际均已RUNNING；这不是评测完成或成功率。旧seed0有效80条不重跑，汇总240次执行来自同40case／10task-init组。policy RNG固定7，每trial重置counter/cache/RNG，起点与随机数规则配对，执行后状态自然分歧。

主审计CPU6899876等待四个评测；事前固定的配对统计CPU6899881等待主审计。保留所有case gain/loss、seed差异与clean–OOD差距分解，不用闭环结果选择本轮checkpoint。140预留未提交，v3正式结果不改；本轮是已暴露开发子集和已知训练扰动家族，不是完整LIBERO-Plus或未见家族评测。

已完成四个新增完整训练共30789分配GPU秒（8.5525GPU小时）；两组smoke1272秒；额外旧checkpoint表示诊断290秒单列。到本快照已完成GPU作业合计32351秒（8.9864小时），不含正在运行评测的未结算时间。旧v16的19050秒另列。用户GPU小时上限已取消，仍遵守实际Slurm分配。

决定：先完成这组锁定评测和三seed配对分析，不自动延长到10k/20k，不以loss推算成功率，不据中途case改变下一轮。固定C0参照仅保存CPU可行性边界，未选择／运行新方法。目标仍未达到。

[完整动作验证曲线](/path/to/shared/assets/cosmos_visual_alignment/figures/v17_seed_replication/actual_05000/validation_action_loss.png)
[完整对齐／视频验证曲线](/path/to/shared/assets/cosmos_visual_alignment/figures/v17_seed_replication/actual_05000/validation_alignment_loss.png)

原始逐步training/validation CSV和全部来源哈希见monitoring/actual_05000/，实际checkpoint绑定见evaluation/binding.json。

补充训练曲线：CPU6899987已完成12秒，保留全部30000条更新记录及4878×6个有效视频项；全部原始点与固定200更新均值同时显示，未插值或选点。训练动作／视频曲线相近，memory项下降更明显，不能由此判断收敛或闭环收益。[训练loss图](/path/to/shared/assets/cosmos_visual_alignment/figures/v17_seed_replication/actual_05000_training_components/training_components.png)，定义与CPU证据见monitoring/training_components/report.md。
