# 从 clean 示范学习下一操作阶段的目标位置

使用 expert 连续四步保持的开爪或闭爪命令，确定下一次切换的时刻。预测目标是从当前末端位姿到那一刻的末端三维位移，用当前末端坐标系表示。样本要求下一次有效切换距当前 9 至 64 个演示步。该位置是记录到的命令切换时刻的机械臂位置，数据没有物体接触标签。所有监督来自未增强的 clean LIBERO-10。

CPU 7194384 已完成目标提取。5,000 次训练采样有 2,980 次可标注，覆盖全部 308 个训练示范和十个任务。142 个固定隔离窗口有 84 个可标注，覆盖 60 个示范，开爪 60 个、闭爪 24 个。动作阶段标签通常涉及几十步后的位移，训练与验证的中位时间差分别为 33 步和 44 步。无法标注的窗口保留原因。[完整标签和对照](targets.json)

锁定每个训练示范至多两个合格窗口，共 614 个。固定隔离验证上的末端位置误差从训练均值的 0.2123 降到本体、任务及 4/8 步历史的 0.1502 个仿真坐标单位。H100 7194405 已提交，在完全相同的窗口对比原生 H17 当前外部、当前腕部、双相机当前、以及双相机当前加未来噪声位置。真实未来位姿只用于生成目标，在线视频输入只有当前图像与采样噪声。还没有更新策略权重或产生 Plus 成绩。[真实 H100 提交](probe_submission.json)

CPU 7194415 独立检验已知事件位置时能否改善 expert 当前八步动作的线性读出。对照包含相同本体、任务、历史和样本。已知事件位置是离线变量，应用时必须由当前视觉状态预测。[动作关联诊断](action_signal_submission.json)

CPU 7194415 已完成。加入真实已记录的事件位置后，84 个隔离窗口的连续动作 MAE 从 0.132829 到 0.121620，平移命令 MAE 从 0.194432 到 0.170657。合格持出示范中 40/60 改善，按示范等权的动作 MAE 差为 −0.008073，描述区间 [−0.013225, −0.003035]。这说明标签值得检查，当前视觉预测和 Plus 成绩仍待测。[实际逐窗动作诊断](clean_waypoint_action_signal.json)

相同示范可用的位姿和历史会解释部分目标。CPU 7194438 已提交，为每个训练示范用其他四个组拟合的 pose 参照计算残差，隔离验证的参照只使用训练侧拟合。后续若需要更新策略，可以在训练损失侧尝试让视频表示预测该残差。真实未来与残差均只用于监督。[数据处理回执](residual_targets_submission.json)

CPU 7194438 正常完成五组按示范隔离的本体参照，训练侧 2,980 个有标签窗口均获得不含同示范拟合数据的残差；持出 84 个窗的训练侧参照误差为 0.1500 个仿真坐标单位。动作关联的分项显示，开爪 60 个窗口的 MAE 为 0.147602→0.131880，闭爪 24 个为 0.095897→0.095969。当前额外动作信号集中在开爪，没有观察到闭爪侧收益。H100 7194405 已实际取得分配并加载 C0。[隔离残差](pose_residual_targets.json) · [事件分项](clean_waypoint_signal_by_event.json)

## 冻结读出和实际训练

7194405 正常完成。相同 84 个隔离窗上，事件位置误差为本体／任务／历史 0.150197，加入当前外部 0.115127、当前腕部 0.110211、当前双相机 0.097494、双相机当前加未来噪声槽 0.108801。当前双相机最佳，60 个示范中 49 个改善，按示范重采样的位置误差差值区间为 [−0.061684, −0.034254]。上述数据来自冻结特征的辅助读出，尚未评测闭环。初始训练选用两个当前视角。[冻结读出](GPU_7194405/completed.json)

训练用小型读出预测跨示范本体参照未解释的位移。训练对照和对齐模型从相同的原生 5k 参数及优化器开始，都训练相同读出。只有对齐模型将辅助梯度传至动作读取的 H17 当前双相机位置。原动作与视频损失、784-token 接口及部署逻辑保持。CPU 已验证视角及时间梯度边界。首段每臂 128 次匹配更新，核验无对齐动作和视频损失逐步重现原生历史，以及独立验证动作误差和完全恢复后，对齐臂同进程续到累计 10k。该实验固定保留累计 7.5k、10k 验证点，以 10k 直接评测对比同预算原生 10k。训练准入 CPU 7194620、闭环等待 CPU 7194629 已提交。[实际训练链](production_controller_submission.json) · [直接闭环链](development_controller_submission.json)

CPU 7194620 通过共享盘准入，实际容量加已计预留为 398.277 GB。H100 7194655 已提交，等待 Slurm 分配。128 个固定短训窗口中 78 个有目标，覆盖十个任务。训练和评测结果目前均为空。[H100 实际回执](production/submission.json)
# Completed 10k endpoint

GPU 7194655 completed 5,000 clean updates after native 5k, on all 308 training episodes. The logs contain 4,880 distinct windows and 2,980 supervised updates. A separate readback reproduced the selected checkpoint and validation SHA-256 hashes and the continuous update numbering. Between 7.5k and 10k, held-out waypoint residual endpoint error decreased from 0.10678 to 0.08545. Original action MAE increased from 0.01201 to 0.01220 on the same 142 windows from 71 episodes. The fixed 10k endpoint is now starting direct clean development rollouts in 7196922. No new rollout success rate is available at this time. [Training receipt](production/GPU_7194655/completed.json)

Clean is now verified at 20/20 for the waypoint policy and its matched native 10k comparator. The first 20 paired direct Plus cases are 16/20 versus 18/20, with two losses on background texture and zero gains. The remaining locked cases are in progress. [Paired direct results](development/verified_paired_10k_clean20_plus20.json)

