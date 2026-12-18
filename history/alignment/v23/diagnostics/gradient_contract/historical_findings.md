# 只读梯度诊断的实际发现

结论：对齐梯度不能概括为“小到没有作用”，也没有证据表明普遍、严重的梯度冲突就是控制退步主因。更明确的现象是，它对视频LoRA与reader的相对强度差别很大。当前v23继续完整训练和闭环，不据此改教师、head、LR或lambda。

实际GPU6929477完成551秒，CPU6929478终审10秒、图表CPU6929772完成16秒。四个固定模型各20训练窗口，所有336参数值／全部参数id和version／模式／hook／RNG都检查保持或恢复；零optimizer更新，零新rollout。两张图均实际AI查看，无人类审阅。
以下只展示两个已经实际训练过的辅助目标；原始表保留所有四模型、三公式、五参数组、两支路和每个窗口。参照是动作FM＋可用原视频FM主任务梯度，均在clip及Adam预条件之前。每支路10个训练窗口，不是新评测trial。

| 已训练模型／目标 | 输入增强 | Shared cosine中位数 | Video LoRA aux/task | Reader aux/task | 负dot |
|---|---|---:|---:|---:|---:|
| v21_uniform／uniform | native_support_surface_background | 0.00086 | 15.622% | 0.200% | 5/10 |
| v21_uniform／uniform | official_external_optical | -0.04490 | 3.613% | 0.079% | 7/10 |
| v22_global／global | native_support_surface_background | -0.00119 | 14.181% | 0.182% | 5/10 |
| v22_global／global | official_external_optical | -0.05045 | 4.382% | 0.090% | 7/10 |

同一个λ0.1，在实际训练后的均匀Memory上，背景分支video LoRA的aux/task范数中位数约15.62%，reader约0.200%；光学分支分别约3.613%和0.0787%。因此初始化时某个H17梯度比例很小，不能外推为所有参数路径都无效。反过来，这些范数也不是参数更新占比，Adam动量／预条件、不同参数化和梯度裁剪都会影响最终更新。
多数cosine中位数接近0，光学约−0.045至−0.050；部分窗口有正或更负的值，完整原始点保留。负dot计数多不代表强烈相反，也不是退化的因果证明。当前证据不足以把“冲突严重”写成既定结论或自动启动梯度投影训练。
辅助目标对action LoRA的直接梯度为0、cosine为N/A，这是停止梯度Memory目标的结构设计。动作head仍受原动作FM训练，不能称head漏训。Reader仍有非零辅助梯度，但相对主任务比video LoRA小得多；这也不能单独证明它没被控制利用。
时间均衡还有一个实际影响：在同一个已训练均匀Memory checkpoint上，仅换公式，背景共享表示aux/task范数中位数从15.53%变为8.71%；光学从3.608%变为3.338%。这是同一固定checkpoint的反事实局部梯度，不是已经训练完成的v23结果。即使v23将来控制分数改变，也可能同时包含梯度强度改变，不能只说“未来信息更多所以成功”。
这些是固定训练输入的局部一阶量，未测OOD闭环，未复现实际Adam步，也不是动作成功率。教师为各模型自己的clean memory，跨模型MSE不能排名统一教师质量。v23 checkpoint的相同诊断尚未运行，仍按预先锁定作业等待真实5000 CPU终审。
唯一下一步：保持当前独立C0 5,000训练、40固定开发对照及已排队只读诊断，取得完整控制结果后再决定后续单项实验；现在不增加新的权重、teacher或head修改。
原始结果：/path/to/Conv_AI/alignment/v23/diagnostics/gradient_contract/outputs/historical/attempt0；图表：/path/to/shared/assets/cosmos_visual_alignment/figures/v23_time_balanced_weighting/gradient_contract_historical_CPU_6929772；实际审阅：/path/to/Conv_AI/alignment/v23/diagnostics/gradient_contract/plots/AI_historical_image_review.json。
551秒计入v23额外只读诊断成本，不混同主训练／闭环model cohort。新v23诊断排队成本暂未计作已完成；没有任何新正式或140预留测试。
