# 实测训练组件曲线（CPU完成）

CPU6899987已完成12秒，六个模型共30000条实际更新记录。每组动作／辅助项5000个原始点；视频项4878个有效点，122个原有future-invalid项未插值。图保留全部原始点，折线仅为事前固定的每200步不重叠均值，不能把这些均值当成新增独立测量。

辅助memory训练误差相对对照明显较低；动作和视频组件的趋势接近，且单步受样本与噪声影响明显。单靠训练loss不能判断已充分收敛。与固定20窗口的验证图分开展示：训练增强为光度／官方光学混合，验证中的alignment曲线为固定官方光学，两者不是相同输入分布。当前memory相对MSE不是S-VAM蒸馏loss。

图已AI实际查看，human review=0。所有原始CSV保留actual_05000/training_raw.csv；分箱逐项计数和均值在training_200_update_bins.csv，输入和源码哈希在plan.json。新GPU0／训练0／rollout0。

[训练组件图](/path/to/shared/assets/cosmos_visual_alignment/figures/v17_seed_replication/actual_05000_training_components/training_components.png)
