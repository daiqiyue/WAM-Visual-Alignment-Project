# 原生接口三组：3000步共同验证与未来读出检查

UTC 2026-11-18T12:19:49.215042+00:00。本次CPU整理完成，未提交新训练、未运行新教师前向或新rollout。上一轮已完成接口诊断，本轮不重复。

| 分支 | 动作FM | 自身辅助loss | 辅助相对起点 |
|---|---:|---:|---:|
| none | 0.00428707 | 0.00000000 | — |
| current | 0.00427354 | 0.59131412 | -0.0279% |
| future | 0.00428865 | 0.49511162 | -0.0343% |

同142窗/71独立validation episodes。动作FM接近共同起点0.00433861，没有旧32-token方案约0.06的退化；尚不能由此推断clean成功率。三组共同起点与续段2500边界全部验证指标精确相同，已由CPU实际检查。

新整理2160项reader/时间/相机/指标原始记录。3000步未来读出MSE相对共同起点均略升（约+0.008%至+0.045%），没有未来MSE改善证据；同一时间点future略低于none，差异很小，不能推导控制收益。预测教师特征变化的MSE在所有三组、两相机均高于零变化参照。各reader高度相关，不按8个独立实验统计。[完整数值](/path/to/shared/assets/cosmos_visual_alignment/v73_native_evaluation/progress/20261118T121558415429Z/readout_analysis/findings.md)。

训练当前/未来辅助目标不同，绝对loss不可直接排名；辅助下降不到0.04%，仍未证明拟合充分、收敛或控制转化。重复当前真实教师是离线特权参照，教师及读出不在policy输入中。

v75只读加法已GPU/CPU完成：约89.7%非零残差在BF16加法不改变元素，但约10.3%改变，固定观察动作也有变化；不因此认定BF16根因，不放大gain、不改精度。[证据](../../v75_memory_precision/findings.md)。

现有native784三组在原已锁定20k预算内按阶段继续；失败32分支不续训、不自动扩展50k。420条开发评测须等三组实际端点及部署核验，不将准备/排队计作成功率。新clean/OOD结果目前unavailable，OOD接近clean目标尚未达到。

[动作与视频曲线](/path/to/shared/assets/cosmos_visual_alignment/v73_native_evaluation/progress/20261118T121558415429Z/main_losses.png) · [辅助曲线](/path/to/shared/assets/cosmos_visual_alignment/v73_native_evaluation/progress/20261118T121558415429Z/alignment_losses.png)。原始点保留；训练平滑仅辅助、验证不插值。Shared最近实测383.982GB/400GB，保留全部旧结果。仅clean LIBERO10后训练，C0发布前见过libero_all。
