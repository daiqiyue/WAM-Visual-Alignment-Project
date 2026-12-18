# 原生784接口：视觉对齐学习进展的补充检查

UTC 2026-11-18T22:59:11.059024+00:00。CPU7162941已COMPLETED0:0，134秒、343300K峰值内存；0 GPU、0新训练、0 rollout、0新教师编码。全部39份保存验证记录（每臂13个步点、0至10000）和已有C0捕获SHA锁定后再计算。上一个goal turn为progress：完成20clean及CPU核验并记录失败；本轮也产生新的机制证据与已执行CPU原型检查。总体OOD目标未达到。

## 真正学到了多少教师目标？

以下为同一冻结V-JEPA2读出对真实时间教师的MSE，先对每episode内窗口/八个reader平均，再对71个独立验证episodes平均；142窗口和8reader不是独立示范。所有原始reader级测量仍在计划锁定的输入路径，无插值、删除或重测。

| 近未来对齐策略的读出 | C0 MSE | 10000 MSE | 相对变化 |
|---|---:|---:|---:|
| 当前/外部 | 0.512140 | 0.511734 | −0.0793% |
| 当前/腕部 | 0.657379 | 0.656052 | −0.2020% |
| 近未来/外部 | 0.336478 | 0.336270 | −0.0617% |
| 近未来/腕部 | 0.410715 | 0.410362 | −0.0859% |

当前对齐臂10000的对应变化−0.0771%、−0.2046%、−0.0565%、−0.0994%，与未来臂很接近。7500端点同样只有很小变化。曲线仍有缓慢进展，不能称严格平台或完全无学习；量级明确不足以把本轮描述为显著学到了新的V-JEPA2表示。也不能因此说整个隐藏状态的信息量没有变化：这里只测这个固定线性读出。

近未来臂10000的预测时间增量MSE/零增量MSE为外部1.1566、腕部1.1510。也就是说，该读出的增量尚未胜过不预测变化的参照；这不证明原始future tokens没有动作信息。当前臂和无对齐臂的完整参照也保留，不能只摘取有利点。

以上10000仅为已经保存的离线验证；原闭环评测锁定的是7500，不给10000冒填成功率或据新读出换checkpoint。

## 多取视频噪声样本是否值得优先尝试？

复用v78的C0四个clean训练窗口，每窗四个噪声，共16相关观察。对已保存的BF16预测（CPU转FP64计算）和同一个真实教师目标，逐窗/时间/相机验证恒等式：

`平均单预测MSE = 四预测均值的MSE + 四预测围绕其均值的方差`。

当前读出的噪声方差占MSE **0.0153%–0.0857%**，近未来 **0.2812%–0.8138%**。因此在这四窗，简单平均四次预测最多只去掉很小的一部分当前目标误差；主要误差在四次平均预测本身与教师目标之间。

这是有限噪声样本的代数分解，不是总体统计偏差估计，不是BF16故障证明，也不保证将读出预测平均后的完整动作策略有同样性质。没有保存训练后模型的同类多噪声张量，不能外推到所有端点。没有新GPU、教师、视频采样或线上平均部署。

## 对下一项工作的约束

旧32接口替换造成的clean崩溃，和原生接口下弱读出学习，是两个不同问题。不能用保住clean证明视觉对齐学得充分；也不能把旧32模型的失败归因V-JEPA2教师。

本轮不继续旧32/原生模型步数，不启动v79表示预训练草稿，不扫bridgeLR、gate或精度，也不重跑旧OOD。原生7500的OOD64/120、66/120、68/120仍为已暴露开发结果，没有可信普遍提升或接近clean的证据。

一个具体新方向现已编码并通过CPU：在保留784-token原路径的同时，以独立归一化action-query cross-attention读取预测状态，再将零初始化输出残差加入动作层。与v36在video memory加教师投影不同，这条路径不改变native KV memory，也不要求预测状态直接取代它。零输出初始化只保留一个可学习的零投影，避免额外零gate造成死梯度。它只是有动机的候选，尚无学习/控制收益证据。

CPU7163025已COMPLETED0:0/126秒：真实vendor block小宽度fixture的8路、长度10、784memory、零输出/RNG逐字节一致；所有初始输出投影有动作梯度，非零fixture中state梯度finite非零，序列化/异常scope清理/重复batch顺序/原dropout一致通过。初始state动作梯度应为0，需要独立蒸馏损失启动状态学习，不伪称一开始所有模块都有动作梯度。

完整C0零更新GPU7163066已RUNNING，独立CPU7163069 afterok等待。它明确只测试新接口：原四步BF16采样/位置/RNG精确、真实clean未来教师梯度、合成非零fixture梯度及恢复零输出；没有优化器更新，不因提交而称完成。新架构若将来训练，仍需完整策略非零优化器恢复和同结构无对齐对照；目前训练未准入。

PredictiveState原实现的32状态对应**两个未来组**near[2,4,6,8]、far[10,12,14,16]，每组两相机各8query；不是一个当前组和一个未来组。CPU小fixture对horizon无假设；旧CPU计划中current/future的描述用独立clarification保留并纠正，原代码/执行不改。GPU计划采用明确的原映射，真实未来只能loss使用。

## 输出和资源

- [真实曲线PNG](/path/to/shared/assets/cosmos_visual_alignment/v88_native_alignment_learning/attempt0/readout_progress.png) / [PDF](/path/to/shared/assets/cosmos_visual_alignment/v88_native_alignment_learning/attempt0/readout_progress.pdf)（已由AI实际查看，不冒称人类审阅）。
- [所有实际曲线点](/path/to/shared/assets/cosmos_visual_alignment/v88_native_alignment_learning/attempt0/learning_curves.csv)、[episode级指标](/path/to/shared/assets/cosmos_visual_alignment/v88_native_alignment_learning/attempt0/episode_metrics.csv)、[逐窗噪声分解](/path/to/shared/assets/cosmos_visual_alignment/v88_native_alignment_learning/attempt0/C0_noise_decomposition.csv)。
- [完成结果](/path/to/shared/assets/cosmos_visual_alignment/v88_native_alignment_learning/attempt0/completed.json)、[固定输入计划](/path/to/Conv_AI/alignment/v88_native_alignment_learning/plan.json)、[新原型](/path/to/Conv_AI/alignment/v89_parallel_predictive_reader/README.md)。

Shared在本次写入前实测 394,404,409,344 bytes /400,000,000,000，预留50MB后通过。没有新增policy checkpoint，旧资产不删除或覆盖。所有拟合/策略后训练仍只cleanLIBERO10（308train/71validation）；本CPU检查不拟合任何参数、不使用OOD特征。发布C0见过libero_all。
