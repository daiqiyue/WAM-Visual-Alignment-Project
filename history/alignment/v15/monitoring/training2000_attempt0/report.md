# v15实际训练进展

当前已读取2000次真实更新，覆盖308个训练episode、1987个不同窗口；前16步与独立smoke逐字段精确重放。

验证原始点：{'native_photometric': [0, 500, 1000, 2000], 'native_background_aug': [0, 500, 1000, 2000], 'native_background_readout': [0, 500, 1000, 2000], 'native_photometric_readout': [0, 500, 1000, 2000]}。四组使用完全相同的20窗口和样本顺序，不补造缺失点，不用这些点改选2000步终点。

图表：/path/to/shared/assets/cosmos_visual_alignment/figures/v15_photometric_readout/training2000_attempt0。validation_actual_points.csv保留各原始点，new_branch_training_actual_rows.csv保留新增分支所有真实训练行。

读取误差目标是各模型自己的移动clean-student读出；辅助误差降低不能直接解释为统一教师精度或控制鲁棒性提高。训练曲线的100窗口均值仅辅助展示，原始点同时保留。

新的闭环成功率仍未在本报告中计算；待固定2000训练终审和完整40开发rollout后，单独汇报配对成功/失败。
