# v23已完成5,000步训练：真实学习进展

原GPU6928491已COMPLETED0，实际7,930 GPU秒（2.2028 GPU小时）；CPU6928492终审COMPLETED0，97秒。全部336参数、整个optimizer／RNG／下一更新与权重精确恢复，原native动作路由及重复推理检查通过。最终checkpoint固定为预定5,000步，没有按开发成绩选早期点。
C0发布模型见过libero_all，后训练仅LIBERO-10。原native动作expert基座＋相同LoRA与八层readers，336张量更新，不是从零动作头。本轮只把动作梯度重要性从global784改为两个latent时间各392归一化，clean moving memory目标停止梯度，λ0.1、LR1e-5、数据及原动作／视频FM不改；执行无新增教师或VJP。

| 指标 | 新模型5,000步 | 相对均匀Memory | 相对v22全局加权 |
|---|---:|---:|---:|
| Clean action FM | 0.02459179 | -0.0092% | -0.0258% |
| Photometric action FM | 0.05503712 | +0.2300% | +0.6429% |
| Optical action FM | 0.04026562 | +0.5842% | +0.0466% |
| Background action FM | 0.13640714 | +0.8550% | +0.9360% |
| Original future video FM | 0.12279441 | -0.0002% | -0.0541% |
| Own moving-target Memory MSE | 0.04932593 | +10.4130% | +6.2265% |

以上是原固定20窗口／10验证episode实测，不能当成成功率或新142窗口端点。与均匀Memory相比，clean几乎一致，光学／背景动作FM略高，没有一致离线优势。Memory clean目标各模型自己移动，最后一行不是统一固定教师的拟合排名。
学习充分性：clean动作FM后期趋平，但从3,500到5,000，背景／光学／自己的Memory损失仍继续改善，不能认定所有目标已经平台化。训练loss下降和表示更像不等于控制改善；本轮不自动续训或改参，先看已锁定闭环。
全部5,000输入前缀sample／增强元数据／video目标可用性与均匀和global控制逐项匹配；覆盖全部308训练episode／1,987合格窗口，与71验证episode零交叉。4,878次有原future视频FM目标，1,055次触发原clip1。5,000更新并非5,000独立示范。40,000个memory时间组对mean1检查通过；名义current/future各50%不是实际梯度分摊或未来信息。当前对应RGB0，future latent聚合RGB2/4/6/8；两相机及位置映射保持。
CPU6928518实际COMPLETED0，17秒。七个原始验证点和5,000训练raw点的三图已实际AI查看；原始点、完整来源prefix哈希及旧500／1000／2000／2500／3500快照保留。100步平滑仅辅助，较大共同异常点未隐藏。人类审阅0，未声称完整录像观看。

[最终checkpoint](/path/to/Conv_AI/alignment/v23/outputs/time_balanced5000_attempt0/native_official_memory/seed0/step_05000_locked.pt)；SHA256 `d5a4d4f24d83f5f9a30a7990cdba8259c754177372b921fbe0cc4609cfc383c9`。
[训练终审](/path/to/Conv_AI/alignment/v23/full_admission.json)；[完整前缀与验证比较](/path/to/Conv_AI/alignment/v23/monitoring/milestone05000.json)；[原始CSV和图表来源](/path/to/Conv_AI/alignment/v23/monitoring/curves_CPU_6928518)。

![固定20窗口全部原始验证点](/path/to/shared/assets/cosmos_visual_alignment/figures/v23_time_balanced_weighting/curves_CPU_6928518/validation_raw_points.png)

![完整训练raw点与辅助平滑](/path/to/shared/assets/cosmos_visual_alignment/figures/v23_time_balanced_weighting/curves_CPU_6928518/training_raw_and_smooth.png)

![训练用权重均值](/path/to/shared/assets/cosmos_visual_alignment/figures/v23_time_balanced_weighting/curves_CPU_6928518/importance_raw_and_smooth.png)

当前执行：已存在条件队列自动提交4个10案例闭环GPU6931959／6931960／6931961／6931962，严格40＋80旧参考CPU6931963及v22对比CPU6931964；142窗口GPU6931980和CPU6931981。终审前成功率仍为空，不能将提交或部分rollout称作完成。独立只读梯度GPU6929479从最终checkpoint检查，零优化器更新、零rollout。
成本分列：已完成smoke407 GPU秒、主训练7,930 GPU秒、历史只读诊断551 GPU秒；新闭环／142／新只读诊断的最终GPU成本待真实终态，不拿预测时间记账。旧参考不重复计费。
下一步：等严格40闭环、142验证和新只读诊断终审，实际审阅全部新视频抽帧及图表，再按预先门槛决定一个后续实验。v3 final及140预留未使用；整体目标尚未实现。

新v23最终checkpoint的只读诊断已实际终审：GPU6929479／317秒、CPU6929480／16秒，20固定train窗口，零更新／零rollout。参数图CPU6929773／16秒、后验memory能量CPU6930099／12秒，三图全部实际AI查看。背景shared aux/main norm10.55%、光学3.56%，方向近正交／轻度负相关；不支持严重梯度冲突为既定主因。future名义50%对应memory辅助平方梯度约6.67%／5.01%，不是未来信息或控制贡献。所有公式／模型保留，未据此修改参数。完整解释：[combined_findings](/path/to/Conv_AI/alignment/v23/diagnostics/gradient_contract/combined_findings.md)。历史及新只读诊断合计868 GPU秒，与策略训练／闭环成本分列。
