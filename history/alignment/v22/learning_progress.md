# v22：动作梯度加权Memory的真实学习进展

本文件仅描述v22自定义方法，不能替代旧S-VAM/DINOv2/DA3蒸馏曲线，也不把此方法称为原论文完整复现。闭环结果另见evaluation/report.md；完整142窗口结果见validation71/report.md。

已独立从同一发布C0完成5,000次optimizer更新。C0先前见过libero_all；后训练只用LIBERO-10。对照是已完成的v21背景增强（无对齐）与均匀Memory，均为seed0、同样5,000步、336个可训练FP32张量。原动作expert基座保留，联合更新video/action LoRA与八个depth readers，未从零重训整个动作头。

唯一新增因素：根据clean动作loss对八份实际actor memory的梯度RMS，形成停止梯度、每份memory均值1的token权重。目标仍是本模型停止梯度的clean memory；不是DINO/Theia或真实未来教师。真实未来RGB只进入保留的视频FM目标，真实动作只用于训练监督。推理无新增教师、projector或梯度计算。

训练为batch1、无额外梯度累积、原action CFM重复4、AdamW LR1e-5、betas0.9/0.95、weight decay1e-8、global clip1。原0.5clean动作FM＋0.5增强动作FM＋clean视频FM保留，辅助标量lambda0.1保持。额外计算是一次clean动作VJP；不能把不同作业的计时差当作严格的VJP开销基准。

实际覆盖308训练episode、1987不同窗口，完整5,000条顺序与冻结清单一致，4,878次具有合格未来视频FM目标；其余原有不可用位置保留。独立71验证episode没有加入训练。5,000更新和重叠窗口不是5,000条独立示范。

以下为训练期间同一20窗口/10验证episode的原始测量，噪声规则固定；142窗口/71episode补测单列，不将均值拼入这些曲线。

| Update | Clean action FM | Photometric FM | Optical FM | Background FM | Video FM | Own moving Memory MSE |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.03859835 | 0.12596602 | 0.13043119 | 0.65109750 | 0.23258603 | 0.09706458 |
| 500 | 0.03467751 | 0.10823321 | 0.06966396 | 0.46962269 | 0.21169223 | 0.09385411 |
| 1000 | 0.03131145 | 0.08591251 | 0.06246580 | 0.36718282 | 0.16760870 | 0.08392856 |
| 2000 | 0.02798759 | 0.06443684 | 0.05242638 | 0.23903969 | 0.13394029 | 0.06208870 |
| 2500 | 0.02621334 | 0.05710809 | 0.04908254 | 0.18480608 | 0.13019460 | 0.05723683 |
| 3500 | 0.02470452 | 0.05544111 | 0.04245894 | 0.15545373 | 0.12585610 | 0.05118829 |
| 5000 | 0.02459814 | 0.05468555 | 0.04024688 | 0.13514220 | 0.12286084 | 0.04643466 |

在5,000步与均匀Memory的相同步数比较：

| Metric | Weighted relative to uniform |
|---|---:|
| mean_action_loss | +0.0167% |
| mean_photometric_action_loss | -0.4102% |
| mean_official_optical_action_loss | +0.5374% |
| mean_background_action_loss | -0.0802% |
| mean_video_loss | +0.0539% |
| mean_alignment_loss | +3.9411% |

较低动作/视频FM误差是离线信号，不是成功率。Own moving Memory的teacher随各自模型变化，不能直接当作相同固定教师的拟合程度排名。

后期3,500→5,000步的变化：

| Metric | Relative change |
|---|---:|
| mean_action_loss | -0.431% |
| mean_photometric_action_loss | -1.363% |
| mean_official_optical_action_loss | -5.210% |
| mean_background_action_loss | -13.066% |
| mean_video_loss | -2.380% |
| mean_alignment_loss | -9.287% |

判断：clean动作FM在后期变化较小；背景与光学FM仍改善。不能宣称所有目标已经平台化，不能从移动目标MSE下降证明固定语义/几何目标收敛。当前预算完成与充分收敛是不同结论；不据此自动延长训练或选择早期checkpoint。额外控制收益由锁定40案例、80只读对照的完整配对评测决定。

最后500步未来latent位置的平均权重质量占比约21.67%。位置始终保留，但权重更偏向当前；这不是未来帧质量或物体定位正确性的证据。future latent聚合RGB2/4/6/8，不能当作四个独立RGB时间token。

GPU训练作业6923618实际COMPLETED0，分配7,793秒（2.1647 GPU-hours），其中训练程序主体约7,703秒。两个16步smoke合计只计一次519秒；旧v21训练和80参考不重计。142与新闭环作业单独计账，以真实终态sacct为准。
实际Torch GPU峰值allocated=7122577408 bytes（6.633 GiB），不是整张卡的NVML峰值。Slurm MaxRSS=49,667,544K是主机内存，不能当作GPU显存。

完整CPU6923619已实际终审：336参数与optimizer/RNG/下一次更新及其权重精确恢复，原16步前缀精确、native8×7动作重复推理一致、8个读取点×4采样路由正确。

锁定checkpoint SHA256：7380ef9aba6ed71d53c7f033f4b8529fd907ecf00bcf13090ac8104900641c6a。个人目录为共享checkpoint的链接，原C0和依赖以冻结清单恢复。

全部原始点、CSV、图和实际AI审阅sidecar：/path/to/Conv_AI/alignment/v22/monitoring/curves_CPU_6924313。三张PNG/PDF位于/path/to/shared/assets/cosmos_visual_alignment/figures/v22_action_gradient_weighting/curves_CPU_6924313。已实际AI查看，无人类审阅；图中的训练平滑不替代原始测量。
