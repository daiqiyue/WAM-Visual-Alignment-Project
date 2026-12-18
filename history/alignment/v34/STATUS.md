# 当前进度

更新时间为 2026-11-13T21:14:57.075027+00:00。

目标端点为各分支 20,000 步。既有五个分支接续各自独立 C0 的 2,000 步权重，新加权分支从 C0 开始。

| 分支 | 已完成的总更新步数 | 首段状态 | 20,000 步完成 |
|---|---|---|---|
| baseline | 20000 | completed | True |
| patch | 20000 | completed | True |
| relation | 20000 | completed | True |
| cross_view | 20000 | completed | True |
| temporal_stage | 20000 | completed | True |
| weighted | 20000 | completed | True |

动作敏感度只读诊断为 completed。新闭环评测状态为 completed，有效 rollout 为 840/840。

同一节点的四个作业曾以 SIGBUS 退出，失败日志及原目录完整保留。恢复使用通过 CPU 完整性检查的 checkpoint，并逐步核对重算后缀的样本、损失和梯度范数。恢复路径见 execution_manifest.json。

Slurm 每用户最多提交 50 个作业，采用前段完成后提交后段的方式推进。已有待运行远期作业的取消记录保存在 jobs.json。

数据来自 clean LIBERO-10。训练结束后直接执行固定 LIBERO-Plus 视觉扰动开发清单，目标为 6 个分支各 140 条，条件分支的实际执行状态单独记录。GPU 时间服从 PACE 资源限制，课程共享目录整体上限为 400 GB。
