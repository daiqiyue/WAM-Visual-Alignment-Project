# v24：第1,000步验证及真实中期曲线

主训练仍在运行，未完成5,000更新或新增闭环。本报告包含实际0/500/1,000三个验证点，以及CPU6934829捕获的全部1,050个完整训练记录；不插值缺失的验证点。CPU作业完成16秒，所有三张原PNG已实际AI查看；训练图的坐标修订CPU6934873完成4秒，修订图也已实际查看。人类审阅0。

| 设置 | Clean action FM | Background action FM | Optical action FM | Video FM |
|---|---:|---:|---:|---:|
| Background augmentation | 0.031175112 | 0.388222871 | 0.061807375 | 0.166731597 |
| Uniform Memory | 0.031135758 | 0.368131601 | 0.062483485 | 0.167684952 |
| Velocity + Memory | 0.030942008 | 0.352283028 | 0.060605857 | 0.171717872 |

相对均匀Memory，新分支在1,000步的clean／background／optical动作FM分别变化-0.622%, -4.305%, -3.005%；video FM +2.405%。这是同一20验证窗口／10episode的离线比较，不是控制成功率或显著性。500步clean略差，而1,000步略好，所有点都保留，未据此选择checkpoint或权重。

新模型自身的背景速度一致性MSE为0.315073936，光学0.040238388。该教师随模型移动；控制的完整速度曲线没有计算，标为unavailable，不把新目标下降当作OOD提升。只有三个验证点，训练raw曲线随样本明显波动，不能据此认定平台期或充分收敛。

图表：

![Common validation](/path/to/shared/assets/cosmos_visual_alignment/figures/v24_matched_velocity_consistency/partial_curves_CPU_6934829/validation_common_raw.png)

![All training raw points](/path/to/shared/assets/cosmos_visual_alignment/figures/v24_matched_velocity_consistency/partial_layout1_CPU_6934873/training_raw_and_smooth.png)

![Own moving velocity target](/path/to/shared/assets/cosmos_visual_alignment/figures/v24_matched_velocity_consistency/partial_curves_CPU_6934829/velocity_validation_raw.png)

训练图原来的默认symlog刻度不直观，并不代表负loss。独立CPU修订改成从零开始的线性坐标并保留完整raw最大值；1,050行JSONL和CSV byte-exact，原图／源码／计划未改写，既不是模型错误，也不是方法贡献。

相同坐标修订已应用于尚未执行的完整曲线新版本：原待运行CPU6934142在核实归属与PENDING后取消，新CPU6934910等待相同最终恢复终审；原源码、原计划和取消依据保留。全部GPU训练／评测作业未改动。

继续原C0→固定5,000计划：λvelocity0.5／λMemory0.1／LR1e-5，原native action expert及336个LoRA／reader张量不变。新评测仍为0；40条固定开发案例等待实际训练和恢复终审，v3final与预留140不用。

原始CSV、JSONL和图表哈希：alignment/v24/monitoring/partial_curves_CPU_6934829
坐标修订及byte-exact记录：alignment/v24/monitoring/partial_curves_layout1

本快照永久保留。根learning_progress.md之后可更新为完整5,000报告；不会覆盖本文件或500步快照。整体目标仍未达到。
