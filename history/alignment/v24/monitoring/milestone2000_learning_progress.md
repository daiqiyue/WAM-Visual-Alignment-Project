# v24第2,000步：离线验证继续改善，闭环仍未运行

2,000次更新、固定20窗口／10验证episode测量及对应checkpoint均已实际完成；不是全部5,000训练终审。主训练继续运行。

| 设置 | Clean action FM | Background action FM | Optical action FM | Video FM |
|---|---:|---:|---:|---:|
| Background augmentation | 0.027528807 | 0.266010620 | 0.052298927 | 0.133354381 |
| Uniform Memory | 0.027877580 | 0.238499305 | 0.052604222 | 0.134043440 |
| Velocity + Memory | 0.027801939 | 0.213685161 | 0.049863227 | 0.135330038 |

相对均匀Memory对照，新分支的clean／background／optical动作FM分别变化-0.271%, -10.404%, -5.211%；video FM +0.960%。Clean与均匀对照接近，但仍略差于无对齐增强；全部控制均保留。此处没有闭环成功率或显著性结论。

训练覆盖已按实际窗口集合验证：前2,000次的唯一sample集合，与预先CPU资格的全部5,001次访问中1,987个合格训练窗口集合完全相等。覆盖308训练episode、10任务；1,002次背景增强、998次官方光学增强，1,940次原video FM，596次全局梯度裁剪。前2,000个sample／增强元数据／video可用性与两个控制逐项完全一致。窗口曝光与四次diffusion噪声重复都不算新的独立示范。

新分支自身的背景速度一致性MSE为0.180382201，光学0.031132671。它们是移动clean目标，旧控制完整速度曲线unavailable，不作跨模型教师排名。四个验证点仍在改善，尚不能判定平台期或充分收敛；也不能用这些loss替代任务成功率。

2,000步checkpoint已保存在共享课程盘，哈希如下；未在该中间点单独做恢复，最终5,000将执行全optimizer／RNG下一次更新恢复。独立16步smoke的完整恢复已经通过。

Checkpoint: /path/to/shared/checkpoints/cosmos_visual_alignment/alignment/v24/outputs/velocity_consistency5000_attempt0/native_official_memory/seed0/step_02000_locked.pt
SHA256: 435ed5ff07f5a6e329a275547282fdbae3950f02ebcb0bcd4b661b56f3e98e54

继续固定5,000、λvelocity0.5／λMemory0.1／LR1e-5及原native架构，不选择这个中间checkpoint、不根据loss调整系数。新闭环仍为0；clean/OOD成功率保持空。实际完整训练与CPU恢复终审通过后，才启动40条锁定开发案例。

本轮不重复绘制相同的中期图。已保存并实际AI查看的中期图是1,050个训练raw点及0/500/1,000验证点快照，保留在milestone1000_learning_progress.md；完整5,000曲线已有CPU依赖作业，将保留全部原始点与CSV。

本快照永久保留。根learning_progress.md之后可更新为完整报告；不覆盖本文件、1,000或500步快照。v3final及140预留仍未使用，整体目标仍未达到。
