# v17：三个seed实际500步验证

四个新模型在H100上继续固定5000训练；旧seed0的同阶段数据只读复用。CPU6897366已完成43秒，六个500 checkpoint的336张量有限、初始化/训练计划绑定和额外验证的RNG/模式恢复检查通过。此阶段没有新增闭环评测。

| Seed | Clean动作FM | 官方光学动作FM | 光度动作FM | 背景动作FM | 光学memory误差 | 视频FM |
|---|---:|---:|---:|---:|---:|---:|
| 0 | -0.284% | +0.024% | -0.941% | +0.141% | -1.183% | +0.071% |
| 1 | +0.317% | -0.882% | -0.773% | -1.030% | -1.006% | +0.075% |
| 2 | +0.411% | -2.343% | -0.824% | -0.379% | -1.054% | +0.034% |

数值是memory相对同seed增强基线的百分比变化，负值仅表示此离线误差较低。三个seed的memory误差约低1%，动作变化较小且不一致，seed1/2的clean动作FM略高；不能据此认定OOD控制收益或退化。教师是自身移动clean target，不是固定外部语义教师。

每组前500实际更新覆盖308个训练episodes、500个不同窗口，481次有效视频FM。六组样本顺序/增强像素完全相同。不是500条独立示范；原验证episodes没有转入训练。

本图只有0/500两个真实验证点，点间连线不是新增测量，不能判断平台期或充分收敛。后续1000/2000/2500/3500/5000检查点早已预定；不据此改训练或挑选checkpoint。

决定：保持相同C0、头、教师定义、LR和权重，完成固定5000及原定160开发rollout，再判断seed0的OOD增益/clean损失能否重复。140预留仍未提交。

原始CSV与checkpoint/验证哈希见monitoring/actual_00500/；图表为AI实际查看，human review=0。对齐图部分长标题拥挤，CSV可无歧义核对；没有改动原图或隐藏数据。

动作图：/path/to/shared/assets/cosmos_visual_alignment/figures/v17_seed_replication/actual_00500/validation_action_loss.png
对齐/视频图：/path/to/shared/assets/cosmos_visual_alignment/figures/v17_seed_replication/actual_00500/validation_alignment_loss.png

另已完成16个旧视频的固定抽帧诊断：diagnostics/v16_fixed_video_review/report.md。只有视觉线索，不是新rollout、物理接触或注意力因果证明。
