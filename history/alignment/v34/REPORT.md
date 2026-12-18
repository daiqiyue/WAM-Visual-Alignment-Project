# 20,000 步 clean LIBERO-10 对齐实验

六个固定端点均完成训练与独立数据覆盖检查，共完成 840 条有效闭环 rollout。每个设置包含 20 条 clean 和 120 条 LIBERO-Plus 视觉扰动开发案例。

| 设置 | Clean | 光照 | 背景纹理 | 传感器 | OOD 合计 |
|---|---|---|---|---|---|
| No alignment | 100.0% (20/20) | 90.0% (36/40) | 27.5% (11/40) | 52.5% (21/40) | 56.7% (68/120) |
| Theia patch | 100.0% (20/20) | 85.0% (34/40) | 25.0% (10/40) | 45.0% (18/40) | 51.7% (62/120) |
| Patch relations | 95.0% (19/20) | 80.0% (32/40) | 27.5% (11/40) | 55.0% (22/40) | 54.2% (65/120) |
| Cross-view | 100.0% (20/20) | 77.5% (31/40) | 27.5% (11/40) | 50.0% (20/40) | 51.7% (62/120) |
| Temporal stages | 95.0% (19/20) | 85.0% (34/40) | 32.5% (13/40) | 57.5% (23/40) | 58.3% (70/120) |
| Action-weighted Theia | 100.0% (20/20) | 90.0% (36/40) | 27.5% (11/40) | 42.5% (17/40) | 53.3% (64/120) |

## 相对同预算对照的 OOD 得失

| 方法 | 对照 | 新增成功 | 新增失败 | 净变化 |
|---|---|---|---|---|
| patch | baseline | 1 | 7 | -6/120 |
| relation | baseline | 4 | 7 | -3/120 |
| cross_view | baseline | 3 | 9 | -6/120 |
| temporal_stage | baseline | 7 | 5 | +2/120 |
| weighted | baseline | 2 | 6 | -4/120 |
| baseline | patch | 7 | 1 | +6/120 |
| relation | patch | 8 | 5 | +3/120 |
| cross_view | patch | 6 | 6 | +0/120 |
| temporal_stage | patch | 10 | 2 | +8/120 |
| weighted | patch | 5 | 3 | +2/120 |

## 解释范围

结果来自一个训练 seed 和已暴露的开发案例。训练端点在本轮 OOD 评测前固定，所有模型使用相同案例与随机数规则。任务级配对 bootstrap 区间保存在表格中，训练 seed 间变异尚未测量。

发布 C0 已见过 libero_all。本轮后训练使用 308 个 clean LIBERO-10 训练 episodes，71 个独立验证 episodes。原五分支接续各自前 2,000 步训练状态，加权分支独立从 C0 开始。实际覆盖、优化器和 RNG 恢复核验见 verification。

关系蒸馏、跨视角软对应、时间阶段对齐均采用本项目定义的 Cosmos 改编。教师在训练中提供监督，执行阶段直接运行策略。动作敏感度加权为新增独立分支。

[逐案例表](results/rollouts.csv) · [配对得失](results/paired_cases.csv) · [成功率图](results/success_rates.png) · [训练曲线](learning_progress.md) · [GPU 账本](gpu_accounting.json) · [恢复记录](recovery_findings.md)
