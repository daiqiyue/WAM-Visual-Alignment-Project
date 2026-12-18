# v20：真实2500步学习曲线

原观察器6911392在真实2500文件齐全后，提交CPU曲线遇QOSMaxSubmitJobPerUserLimit而FAILED；原日志/claim保留。恢复任务6913595使用同一未改源码，实际COMPLETED29秒。2图实际AI查看、人类0。5000行原始点是2500新＋2500旧，不是本模型已完成5000更新。

| Metric | Moving target | Fixed C0 target | Difference |
|---|---:|---:|---:|
| mean_action_loss | 0.02652996 | 0.02636197 | -0.633% |
| mean_official_optical_action_loss | 0.05250688 | 0.05285399 | +0.661% |
| mean_background_action_loss | 0.29753166 | 0.30270133 | +1.738% |
| mean_video_loss | 0.12894610 | 0.12882234 | -0.096% |
| mean_alignment_loss | 0.07223923 | 0.07700673 | +6.600% |

新固定C0官方光学memory相对MSE 0.08372236，比自身初始低13.746%。旧2000/2500此指标没有测量，保持unavailable；不能把较低的学生OWN-clean误差当作较低的固定C0误差，也不能由新目标自身下降宣布比对照更好。

两组各2500动作更新、2429有效视频更新，覆盖308训练episode/1987不同窗口；global norm>1新346/旧342。共同动作/视频误差在下降但两组接近，clean略优、光学/背景略差；没有明确优势或收敛结论。

2500 checkpoint SHA256 2eaff2964a98e6693b3fadc68fbfe7ec910e2cc3286e8bbdb3d937c6d44c0dde，已保留/哈希；本点不另作恢复。C0参考稳定性实际通过，额外RNG/mode仪器文件在原core中点没有生成，明确unavailable，不伪装成通过或失败。

![Validation curves](/path/to/shared/assets/cosmos_visual_alignment/figures/v20_fixed_C0_target/learning2500_CPU_6913595/validation_losses.png)

![All raw training points](/path/to/shared/assets/cosmos_visual_alignment/figures/v20_fixed_C0_target/learning2500_CPU_6913595/training_losses.png)

Offline20-window/10-episode learning curves, not control improvement or convergence. Same fixed5000 endpoint and original40-case protocol remain locked.

决定：同一独立C0的5000训练继续，不由中间曲线重选checkpoint或扫权重。新闭环成功率尚未产生。新71episode/142窗口的扩展验证另表报告，必须先复现原20模型指标，不能拼到本20窗口曲线。
