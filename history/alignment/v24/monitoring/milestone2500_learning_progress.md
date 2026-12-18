# v24第2,500步：达到计划更新数的一半

固定2,500更新、20窗口／10验证episode的原始测量、共享checkpoint均已实际完成，主训练仍在继续。这里不是完整训练终审或闭环评测。

| 设置 | Clean action FM | Background action FM | Optical action FM | Video FM |
|---|---:|---:|---:|---:|
| Background augmentation | 0.026116092 | 0.206818889 | 0.049735451 | 0.129628394 |
| Uniform Memory | 0.026191374 | 0.184849929 | 0.048978913 | 0.130195125 |
| Velocity + Memory | 0.026219650 | 0.164551132 | 0.047116814 | 0.131359473 |

相对均匀Memory，新分支的clean／background／optical／video FM分别变化+0.108%, -10.981%, -3.802%, +0.894%。背景／光学较低，clean略高但差异很小，video仍略高；不把这些离线差异当作控制收益。

新分支2,000→2,500实测相对变化：
- mean_action_loss: -5.6913%
- mean_background_action_loss: -22.9937%
- mean_official_optical_action_loss: -5.5079%
- mean_video_loss: -2.9340%

五个原始验证点0/500/1000/2000/2500均保留。当前指标仍改善，但验证episode数量有限、完整5,000未完成，不能认定充分收敛或平台期。自身速度一致性使用移动clean目标，控制完整速度曲线unavailable，不作跨模型教师排名。

全部308训练episode／1987合格窗口已覆盖。前2,500个sample／增强元数据／video可用性与两个控制逐项一致；2,429次原video FM，756次全局梯度裁剪。真实训练窗口集合已在2,000步与全部资格集合核对相等，后续没有加入验证数据。噪声重复不算独立示范。

已保存checkpoint：/path/to/shared/checkpoints/cosmos_visual_alignment/alignment/v24/outputs/velocity_consistency5000_attempt0/native_official_memory/seed0/step_02500_locked.pt
SHA256: dcdd48c04e6dd31f0e650888357dc44907002cd7ac5cfe08966a6e2e62f9b1fe

该中间checkpoint没有独立恢复测试。独立16步smoke的完整参数／optimizer／RNG恢复已通过，最终5,000将再测。当前不选择中间checkpoint，不调整λvelocity0.5／λMemory0.1／LR1e-5或原生动作架构。

新增有效闭环仍为0，clean/OOD成功率为空。实际完整训练与恢复终审之后，才自动启动锁定40条开发案例；v3final及140预留仍未使用。

不重复绘制中期图，完整曲线CPU6934910已接在最终恢复终审后。之前实际AI查看的图是1,050 raw训练点及0/500/1000快照，保留原文件及坐标修订数据。

本快照永久保留；根learning_progress.md之后可更新，不覆盖500／1000／2000／2500快照。整体目标仍未达到。
