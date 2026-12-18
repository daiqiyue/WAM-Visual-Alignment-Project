# v18：两条固定5,000步训练已完成

两个新设置均独立从共同C0完成5000次动作优化器更新，并通过全部340 trainable tensors／optimizer状态／下一步全部loss恢复及native推理重复测试。每模型GPU7677秒（2小时7分57秒），两次CPU终审各119秒；没有排队冒充完成。训练覆盖308独立episode、1987不同窗口、5000次样本访问；原71验证episode均不进训练。

| 设置 | Clean action FM | Optical action FM | Background action FM | Video FM | Memory相对MSE | Theia 1−cos |
|---|---:|---:|---:|---:|---:|---:|
| native_official_aug | 0.024539 | 0.045239 | 0.272365 | 0.122067 | 0.077341 | unavailable |
| native_official_memory | 0.024522 | 0.043597 | 0.260099 | 0.121973 | 0.057145 | unavailable |
| native_theia_current | 0.030689 | 0.041341 | 0.217954 | 0.125822 | 0.032578 | 0.364415 |
| native_memory_theia_current | 0.031559 | 0.041689 | 0.210931 | 0.125651 | 0.024772 | 0.361796 |

| 新方法相对匹配控制 | Clean变化 | Optical变化 | Background变化 | Video变化 |
|---|---:|---:|---:|---:|
| native_theia_current vs native_official_aug | +25.06% | -8.62% | -19.98% | +3.08% |
| native_memory_theia_current vs native_official_memory | +28.70% | -4.38% | -18.90% | +3.02% |

不能仅凭辅助目标拟合或扰动动作loss下降，断言控制收益。clean动作loss出现明显代价，也不能直接换算成成功率下降；固定5000模型已锁定，正在真正执行80条闭环开发评测。

从3500到5000，semantic验证loss仍约下降12.8%／12.9%，不是已经平台化的证据；但clean动作loss同期约上升6.4%／5.4%，所以不因语义loss仍改善就自动增加动作训练或蒸馏步数。

现有train-only静态参照：global0.6154、camera0.5806、spatial0.4204、task-aware0.2834。5000学生clean/optical约0.355–0.372，低于空间模板；background约0.543–0.549，只超过前两种、仍高于空间模板。任务模板有额外任务ID，空间模板显式访问位置，不能把它们当学生必然可达的收敛阈值；更不能由分数直接判断actor实际利用程度。

前5000更新global norm>1次数：对照787/5000、Memory813/5000，Theia4728/5000、组合4808/5000。额外预测头也参与原global clip1，系统差异如实保留；比例不等于AdamW有效学习率比例，也不是已证明的clean退化原因。原梯度校准仅固定初始H17中位语义／action比0.1，不能假定全训练始终维持该比率。

曲线保留四设置20000行原始更新（10000新＋10000旧参考），验证只含实际0/500/1000/2000/2500/3500/5000七个点，无插值数据。新旧两组均同20验证窗口／10独立episode；两个PNG已由AI实际查看，human review为0。

本轮在当前评测前已完成GPU时间18075秒＝5.0208GPU小时，包括teacher403、calibration308、smoke1120、head-removal316、init-order574和完整训练15354，各作业只计一次。八组正在运行的评测费用尚未定稿；旧v16参考费用另列。

不启动50k蒸馏、10k/20k续训、新教师或额外seed。原v3 final保持不变，140预留未运行。下一步只分析这80条新有效执行与80旧参考的原始成功数、两种方向配对变化和共同失败。

![Validation losses](/path/to/shared/assets/cosmos_visual_alignment/figures/v18_current_theia/actual_05000/validation_losses.png)

![Training losses](/path/to/shared/assets/cosmos_visual_alignment/figures/v18_current_theia/actual_05000/training_losses.png)
