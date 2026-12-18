# v17：三seed真实2500中点验证

四个新模型已真实完成2500更新、中点验证和锁定checkpoint保存；继续原定5000。CPU6898274完成28秒，六个同阶段checkpoint的336张量有限、初始化/计划绑定检查通过；seed0旧记录只读复用。原0/500/1000/2000/2500验证点全部保留。新增闭环成功率仍为空。

| Seed | Clean动作FM | 官方光学动作FM | 光度动作FM | 背景动作FM | 光学memory误差 | 视频FM |
|---|---:|---:|---:|---:|---:|---:|
| 0 | +0.173% | -0.466% | -2.157% | -5.889% | -16.894% | +0.009% |
| 1 | +1.577% | +0.442% | -1.911% | -5.703% | -15.921% | +0.062% |
| 2 | -0.044% | -0.684% | -1.463% | -4.780% | -16.782% | -0.011% |

以上是memory相对同seed增强对照的离线百分比变化，负值表示误差较低。memory和背景/光度动作指标改善持续，但clean与官方光学的额外差距小且跨seed方向不一致。实际验证loss仍在改善，不能把相对差值直接称作过拟合或平台期，也不能据背景FM推算背景成功率。

各2500动作更新、2429次有效视频FM、1987个不同窗口、308训练episode；六组原始顺序和缓存增强像素逐项一致。后续重访不等于新独立示范，仍保留71验证episode划分，仅固定20窗口/10episode用于这些曲线。

2500是原训练核心的预定中点，使用既有验证函数的RNG保存恢复；不是新增按成绩选点的测试，不声称存在此点未生成的额外instrumentation文件。后续固定3500和5000，保存/完整恢复门槛与160开发评测计划不改。

决定：继续相同C0、主动作结构、LR、增强和loss权重，完成剩余更新与完整闭环复核。保持旧seed0全部有效结果，140预留不提交，不自动延长到10k/20k。

动作图：/path/to/shared/assets/cosmos_visual_alignment/figures/v17_seed_replication/actual_02500/validation_action_loss.png
对齐/视频图：/path/to/shared/assets/cosmos_visual_alignment/figures/v17_seed_replication/actual_02500/validation_alignment_loss.png

图表为AI实际查看，human review=0。原始CSV、checkpoint/验证哈希及本表计算保留monitoring/actual_02500/。额外旧模型表示诊断已完成290GPU秒，报告diagnostics/feature_drift/report.md；费用在主模型cohort之外单列，未改当前模型。
