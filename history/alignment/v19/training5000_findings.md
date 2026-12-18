# v19：固定5000训练已完成；40开发闭环运行中

截至2026-11-09T23:28:30.811692+00:00，原GPU6907569 COMPLETED7856秒，CPU6907570 COMPLETED91秒实际终审通过。全部340可训练张量、有限optimizer、锁定5000与实际恢复参数/全部损失/增强、原生4Euler重复采样均通过。5000 checkpoint SHA256：`536cf469b247ea3a65e2a811abdae7214197c7633e74d4d888a3d840e954c291`。没有从smoke或其他方法接续参数。

表中两个Theia设置都包含Memory0.1；图例Theia1.74/0.174是系数缩写，不是v18语义单独分支。Action FM是归一化扩散动作训练目标的误差，不是物理位移或成功率。

| 同5000步设置 | Clean action FM | 官方光学action FM | 背景action FM | Video FM | 与自身clean的Memory相对MSE | Theia未加权1-cos |
|---|---:|---:|---:|---:|---:|---:|
| Memory | 0.02452222 | 0.04359698 | 0.26009913 | 0.12197309 | 0.05714532 | unavailable |
| Theia 1.74 | 0.03155909 | 0.04168928 | 0.21093122 | 0.12565082 | 0.02477160 | 0.36179597 |
| Theia 0.174 | 0.02463302 | 0.04314947 | 0.25382990 | 0.12217010 | 0.05339312 | 0.37844667 |

相对Memory，新系数：clean +0.45%，光学-1.03%，背景-2.41%，video +0.16%，memory -6.57%。离线差异仍小且并非全方向改善。

相对旧高系数：clean -21.95%，光学+3.50%，背景+20.34%，video -2.77%，memory +115.54%，Theia项+4.60%。降低clean代价与较弱辅助/背景拟合并存，不能说整体控制更优。

Theia验证项3500→5000：0.42581605→0.37844667（-11.12%）。仅支持末段仍有目标拟合进展，不能宣布平台期或据此自动延长训练。Memory相对MSE参照的是每个模型自身的moving clean，不是固定共同C0；旧漂移诊断继续有效，不能直接把较小值等同更接近C0或更有控制价值。

原始记录15000行＝5000新＋10000旧；验证只有七个真实点0/500/1000/2000/2500/3500/5000。三组各覆盖308训练episode/1987窗口；原独立验证划分71episode，本次只测20窗口/10episode，不能说全部71均验证。C0见过libero_all，后训练只用LIBERO10。

Norm>1：Memory 813/5000（16.26%）；Theia 1.74 4808/5000（96.16%）；Theia 0.174 823/5000（16.46%）。这是全局梯度裁剪频率，不是AdamW有效学习率比例或故障因果证据。

所有原始点/100步均值/原始验证CSV保留在monitoring/actual5000_CPU_6907795。线性原图保留大离群点，另有全原始点的对数图；3图均由AI实际查看，人类审阅0，不改写summary生成时的pending快照。

[七点验证](/path/to/shared/assets/cosmos_visual_alignment/figures/v19_weight_tenth/learning_CPU_6907795/validation_losses.png)

[全部原始训练点＋100步均值](/path/to/shared/assets/cosmos_visual_alignment/figures/v19_weight_tenth/learning_CPU_6907795/training_losses.png)

[补充对数图](/path/to/shared/assets/cosmos_visual_alignment/figures/v19_weight_tenth/logview_CPU_local_20261109T232444Z/training_logview.png)


真实四张H100评测GPU为6910192, 6910193, 6910194, 6910195，CPU汇总6910196等待。到本次检查仅记录完成数量15/40（尚未最终审计），不读取部分成功数来改规则。实际full5000恢复340张量后删除loss-only P的分组为[0, 1, 2, 3]；最终仍需所有四组及40新＋80旧配对起点/输入/RNG终审。新成功率保持空。执行后状态会自然分歧，520步策略失败不为改善成绩重跑。

本轮已完成GPU：smoke456＋完整训练7856＝8312（原六作业模型cohort的已完成部分）；额外接口探针405另计，已完成整个v19共8717秒。四组评测仍运行，费用未定，不重复记旧v18/v16。Slurm训练峰值遥测原始字段gres/gpumem=21930M；不同于每次更新reset后的Torch峰值约6.03GiB，不能称整个模型只需6GB。

配方、原视频/动作FM、原action expert/8reader、归一化、相机/时间索引、精度、采样与重规划不改。当前语义teacher只监督T0，actor仍含同Gaussian未来tokens；不重新解释current-only。教师与P只入loss，推理不运行外部Theia。此轮是原生action expert的LoRA继续训练，不是随机新action head或原论文完整复现。

下一步只完成这40旧开发评测，再由已在新分数前固定的next_decision_policy执行CPU判断。达到其开发复核触发规则才扩seed；否则一个固定C0参考目标对照，仍需新来源和真实smoke/恢复通过才能训练。未执行任何下一方法；不延长训练、不重跑v3final、不运行140预留。目标尚未达。
