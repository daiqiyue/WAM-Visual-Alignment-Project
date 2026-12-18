# 后验CPU汇总：future权重不是future梯度占比

对已完成的9,600条memory梯度记录做CPU汇总，未增加GPU、模型前向、参数更新或rollout。CPU6930098实际COMPLETED14秒，图已实际AI查看；无人类审阅。该派生指标是后验分析，不能称原始预注册主指标。

先在每个固定训练窗口内把八份actor memory的梯度看作拼接向量，平方范数相加，再对每支路10窗口取中位数。参照梯度只来自0.5增强动作FM，辅助为λ0.1 Memory loss；原视频FM来自另一前向，不在这个memory出口量中。

| 固定模型 | 增强 | 临时辅助公式 | 名义future权重 | Future辅助梯度能量 | Future动作梯度能量 |
|---|---|---|---:|---:|---:|
| v21_uniform | native_support_surface_background | uniform | 50.0000% | 4.6478% | 2.4908% |
| v21_uniform | native_support_surface_background | global | 22.6065% | 0.7678% | 2.4908% |
| v21_uniform | native_support_surface_background | time_balanced | 50.0000% | 7.4375% | 2.4908% |
| v21_uniform | official_external_optical | uniform | 50.0000% | 6.3398% | 3.2332% |
| v21_uniform | official_external_optical | global | 21.3838% | 0.5866% | 3.2332% |
| v21_uniform | official_external_optical | time_balanced | 50.0000% | 4.7967% | 3.2332% |
| v22_global | native_support_surface_background | uniform | 50.0000% | 4.8134% | 2.5658% |
| v22_global | native_support_surface_background | global | 22.5287% | 0.8194% | 2.5658% |
| v22_global | native_support_surface_background | time_balanced | 50.0000% | 7.5530% | 2.5658% |
| v22_global | official_external_optical | uniform | 50.0000% | 6.8188% | 3.1703% |
| v22_global | official_external_optical | global | 21.3335% | 0.6263% | 3.1703% |
| v22_global | official_external_optical | time_balanced | 50.0000% | 5.3054% | 3.1703% |

在已训练均匀Memory上，仅临时换全局公式：背景future名义权重22.61%，对应future辅助梯度平方范数占比只有0.768%；光学为21.38%与0.587%。时间均衡公式把名义质量恢复50%，对应局部梯度能量中位数为7.44%／4.80%，并非50%。这是同一个固定checkpoint的反事实公式比较，不是已完成的v23训练结果。
在v22实际训练过的全局公式上，背景future辅助能量0.819%、光学0.626%；这比名义约22%更小，说明不能用权重和直接替代实际梯度分配。具体区别还受token误差、teacher-energy归一化及方向权重影响；这里未把各因素单独归因为控制失败。
这些百分比是八份memory输入的梯度平方范数，不是参数更新、共享F17的梯度、注意力、未来语义信息量或动作重要性。共享F17与reader会把不同memory路径的梯度合并，时间位置也会通过Transformer混合信息；不能据此断言未来完全无用，或宣布未来控制贡献只有几个百分点。
同一action参考在三个公式中重复显示，不是三次独立测量；八层也没有被当成八个独立示范。所有窗口、所有三公式和四个旧模型都保留，没有按结果挑样本。
当前决定仍是原v23独立5000训练及固定闭环。名义时间均衡确实改变局部梯度分布与强度，是否改善真实控制须等最终40开发案例；本CPU结果不触发新训练或改lambda／teacher／head。
全部原始派生表：/path/to/Conv_AI/alignment/v23/diagnostics/gradient_contract/memory_energy/historical_CPU_6930098；图：/path/to/shared/assets/cosmos_visual_alignment/figures/v23_time_balanced_weighting/memory_energy_historical_CPU_6930098/future_weight_vs_gradient_energy.png；原科学诊断的模型参数不变和来源审计见父目录historical_findings.md。
