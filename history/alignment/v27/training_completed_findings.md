# v27：5,000步训练已完成，闭环结果待完成

两组各从同一发布C0独立开始，均完成5,000次实际优化更新。Slurm6949439/6949440各7907秒；终审CPU6949441通过。每组583个训练张量、247份BF16原动作基础参数及FP32 master/moments、RNG与恢复后的下一次loss均精确通过；探测更新已回滚，不计入5,000。原动作架构、BF16输入、动作归一化、位置、四步采样与重规划协议保持。

这轮测试原动作专家的冻结范围。增强与Memory对照都完整训练原动作专家；Memory权重0.1，教师为自身clean的stop-gradient特征，新增部分不是S-VAM蒸馏或Theia教师。相对旧LoRA的共同收益不能归因于额外alignment。

CPU6949541核对四设置全部5,000条输入逐项一致：308训练episodes、1,987独立窗口、2,509背景与2,491官方光学更新；验证episodes不加入训练。复采样曝光量不等于独立示范数。训练共15,814GPU秒（4.3928GPU小时），不含资格、失败初始化与后续评测；这些费用分别留存，不重复计旧参考。

## 固定20窗口/10独立验证episode的真实终点

| Setting | Clean action FM | Background action FM | Optical action FM | Video FM |
|---|---:|---:|---:|---:|
| old_aug | 0.02441362 | 0.14192687 | 0.04164803 | 0.12278346 |
| old_memory | 0.02459404 | 0.13525070 | 0.04003176 | 0.12279469 |
| full_aug | 0.02792914 | 0.08006079 | 0.03620757 | 0.12020444 |
| full_memory | 0.02856523 | 0.07033957 | 0.03504180 | 0.12046036 |

Full Memory相对Full Aug：mean_action_loss +2.28%，mean_background_action_loss -12.14%，mean_official_optical_action_loss -3.22%，mean_video_loss +0.21%。clean曲线非单调，2,000/2,500、3,500回落和5,000再次回升的点均保留，不能仅凭训练loss宣布充分收敛或普遍退化。

[动作/视频验证曲线](analysis/evidence/final5000_CPU_6949541/validation_common.png)、[全部训练原始点](analysis/evidence/final5000_CPU_6949541/training_raw.png)、[Memory/动作读出曲线](alignment_metrics1/evidence/milestone05000/alignment_and_readout.png)、[对齐解释](alignment_metrics1/evidence/milestone05000/learning_progress.md)。四张图已实际AI查看，非人类审阅；各自receipt含图像哈希，原manifest的AI_views=0作为生成时快照保留。

Memory组在三域自身clean的相对Memory MSE低约45–54%，读出误差低约11–16%；跨策略teacher会变化，不能当作固定教师拟合准确率。readout来自训练噪声条件的attention输出，不是闭环动作。当前/未来、相机、逐层及cosine拆分均unavailable，不补造。

## 后续状态

八个作业执行80条新开发rollout，另复用80条旧对照；两个离线作业各142窗口/71验证episode。它们已提交，尚无完成的汇总成功率。主要比较Full Memory与Full Aug，同起点/RNG规则配对，轨迹执行后允许自然分歧；真实step-limit失败保留。旧v3正式与140预留不运行。所有旧结果/失败/哈希保留，新数据放team共享目录。

下一步只等并核实已连接的开发闭环和离线验证，再决定是否值得扩展。本阶段不自动续10k、调clip/LR或更换教师，目标仍active、未达成。
