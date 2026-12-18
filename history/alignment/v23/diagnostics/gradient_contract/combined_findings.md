# v23最终checkpoint只读梯度诊断：完成，控制结果仍待终审

历史GPU6929477实际551秒，新v23 GPU6929479实际317秒，诊断合计868 GPU秒；新CPU6929480终审16秒。两个阶段都无optimizer更新、无新rollout，所有336训练参数值与全部参数id/version、RNG、模式和hooks保持或恢复。固定每模型20个训练窗口（背景／光学各10），未用验证、开发成功率或预留测试挑选。数据集task index不直接等于suite任务编号。
CPU6929773实际16秒完成五模型三公式全部参数组图；CPU6930099实际12秒完成已存memory梯度后验汇总。三图已实际AI查看，人类0。旧历史报告、所有模型／公式／窗口及原始CSV均保留。

| 实际训练模型／公式 | 分支 | Shared cosine中位数 | 负dot／10 | Shared aux/main norm | Video LoRA aux/main | Reader aux/main |
|---|---|---:|---:|---:|---:|---:|
| v21_uniform / uniform | 背景 | +0.000862 | 5/10 | 15.5295% | 15.6224% | 0.1996% |
| v21_uniform / uniform | 光学 | -0.044901 | 7/10 | 3.6082% | 3.6129% | 0.0787% |
| v22_global / global | 背景 | -0.001187 | 5/10 | 14.0797% | 14.1810% | 0.1823% |
| v22_global / global | 光学 | -0.050451 | 7/10 | 4.3766% | 4.3819% | 0.0901% |
| v23_balanced / time_balanced | 背景 | -0.000036 | 5/10 | 10.5522% | 10.6239% | 0.1445% |
| v23_balanced / time_balanced | 光学 | -0.047034 | 7/10 | 3.5637% | 3.5686% | 0.0796% |

主梯度是半clean＋半aug动作FM，再加可用的原video FM；辅助梯度含原λ0.1。上述norm均是该参数组内部的比例，不是跨组绝对贡献、Adam更新比例或控制收益。背景近正交、光学轻度负相关，不能写成普遍严重梯度冲突；不据此自动加入PCGrad或改权重。辅助对action LoRA的直接梯度0为停止梯度权重／Memory目标设计，head仍由原动作FM训练，不能说漏训action head。
最终balanced模型的背景辅助/shared norm约10.55%，均匀模型约15.53%；光学约3.56%与3.61%。这证明时间归一化也改变了实际辅助梯度强度，不能把随后成绩只归因于future名义质量或单一“未来信息更多”。不同训练端点之间不是固定模型因果干预。

| 实际训练模型 | 分支 | Future名义乘数质量 | Future aux平方梯度占比 | Future action平方梯度占比 |
|---|---|---:|---:|---:|
| v21_uniform | 背景 | 50.000% | 4.648% | 2.491% |
| v21_uniform | 光学 | 50.000% | 6.340% | 3.233% |
| v22_global | 背景 | 22.529% | 0.819% | 2.566% |
| v22_global | 光学 | 21.334% | 0.626% | 3.170% |
| v23_balanced | 背景 | 50.000% | 6.671% | 2.683% |
| v23_balanced | 光学 | 50.000% | 5.005% | 3.205% |

新模型future辅助梯度能量约背景6.67%／光学5.01%，与global约0.82%／0.63%不同；不能把名义50%当能量50%。这是在每个窗口内拼接八份actor-memory输入梯度、汇总区域平方范数，再对10窗口取中位数的后验CPU指标；不是八个独立示范。
action参考仅为同一实际memory输入上的半aug动作FM路径；原video FM是另一条前向，不能在这些memory节点上伪造video梯度。该指标不是shared F17梯度、参数更新、注意力、推理敏感性、未来信息或控制重要性。跨Transformer位置混合及多路链式合并使“future只有约3%作用”这种解释不成立。
每一固定模型都保留uniform／global／time-balanced三公式；未按该公式训练的组合只是反事实局部梯度，不是额外已训练策略。重复出现的action参考是同一次probe，不算三个独立观测。

![完整shared梯度图](/path/to/shared/assets/cosmos_visual_alignment/figures/v23_time_balanced_weighting/gradient_contract_combined_CPU_6929773/shared_gradients.png)

![完整参数组图](/path/to/shared/assets/cosmos_visual_alignment/figures/v23_time_balanced_weighting/gradient_contract_combined_CPU_6929773/all_parameter_groups.png)

![后验memory平方梯度图](/path/to/shared/assets/cosmos_visual_alignment/figures/v23_time_balanced_weighting/memory_energy_combined_CPU_6930099/future_weight_vs_gradient_energy.png)

本项回答：v23对齐梯度实际到达video LoRA和readers，归一化改变局部训练信号；这些变化是否改善控制尚不知道。继续现有40开发闭环及142验证，真实结果终审后再选一个因素。当前不改teacher／head／LR／lambda，不新开策略训练。v3final与140预留未用，整体目标未达成。
