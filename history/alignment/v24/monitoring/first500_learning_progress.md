# v24第500步实测：训练和闭环尚未完成

前500个sample、增强元数据和video可用性与两个v21匹配控制逐项一致。实际覆盖308训练episode、500/1987训练窗口、10任务；254背景增强、246官方光学增强，481次原video FM，128次全局梯度裁剪。四次diffusion噪声重复不计独立示范。

以下为固定20验证窗口／10验证episode的实际共同指标，不是闭环成功率，也不是全部71保留episode的验证。所有值均保留，不根据本点选择checkpoint或改系数。

| 设置 | Clean action FM | Background action FM | Optical action FM | Video FM |
|---|---:|---:|---:|---:|
| Background augmentation | 0.034959555 | 0.475525194 | 0.071551778 | 0.211592397 |
| Uniform Memory | 0.034629619 | 0.470252703 | 0.070158234 | 0.211903565 |
| Velocity + Memory | 0.034857942 | 0.466177655 | 0.068566520 | 0.213199069 |

相对均匀Memory，新分支的共同验证指标相对变化：
- mean_action_loss: +0.6593%
- mean_background_action_loss: -0.8666%
- mean_official_optical_action_loss: -2.2687%
- mean_video_loss: +0.6114%

背景和光学动作FM略低，clean和video FM略高。幅度较小，只有0和500两个主实验验证点，尚无法判断充分性、平台期或控制收益。新分支自身背景速度一致性MSE为0.404116914、光学0.043847982；目标随模型移动，旧控制的完整速度曲线未计算，不声称新模型在该指标超过控制。

已实际保存step500到共享课程盘，并记录checkpoint哈希。该500 checkpoint未单独恢复；完整参数／optimizer／RNG恢复已在独立16步smoke通过，最终5,000将再次执行。此处的CPU检查不冒称完整训练终审。

继续原固定5,000计划，λvelocity=0.5、λMemory=0.1、LR=1e-5和原native动作头不变。新闭环为0，clean/OOD成功率保持空。实际full5000完成和恢复终审后，才自动执行锁定40开发案例。

全40案例×3设置的结果图与录像抽帧已于任何新控制结果产生前锁定，CPU6934220完成；只复用已通过的旧视频解码资格，没有重新解码旧例或跑新rollout。

Checkpoint SHA256: 6b614c3f64d0f56751948cea6d6e71485c6fcca367a9e186d451b4fe9a0449e4
共享checkpoint：/path/to/shared/checkpoints/cosmos_visual_alignment/alignment/v24/outputs/velocity_consistency5000_attempt0/native_official_memory/seed0/step_00500_locked.pt
原始逐项结果：/path/to/Conv_AI/alignment/v24/monitoring/first500.json
对照CSV：/path/to/Conv_AI/alignment/v24/monitoring/first500_validation.csv

本快照永久保留。根learning_progress.md将在完整5,000曲线产生后更新，不覆盖本快照。整体项目目标仍未达到。
