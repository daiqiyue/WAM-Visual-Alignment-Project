# 原生关系对齐：实际学习进展（训练中快照）

快照UTC 2026-11-19T09:17:40.688996+00:00，CPU7169259已COMPLETED0:0/18秒。两张PNG/PDF已由AI实际查看；不是人类审阅。训练仍进行，当前没有新的clean/OOD成功率。

训练原始CSV保留全部已完整写出的更新，验证原始点全部保留；旧资源调整作业218更新单独归档，不混入新模型曲线。图上的训练均线仅辅助显示：每100条可用损失汇总，视频未计算的窗口跳过而不插补，未来无效窗口的辅助项0表示未用监督而非拟合完美。

## 数据与范围

训练记录已截取6902行；有效模型覆盖如下。多次FM噪声仍是同一窗口，不算新示范。308/71是后训练训练/验证episode隔离；发布C0见过libero_all，验证不称对发布C0完全未见。

| 条件 | 实际更新记录 | 不同训练窗口 | 训练episodes |
|---|---:|---:|---:|
| none | 3327 | 3278 | 308 |
| current | 1945 | 1933 | 308 |
| future | 1630 | 1623 | 308 |

## 相同20验证窗口（10个独立episodes）

初始点及完整142窗口验证点，取相同预锁20窗口的实际样本值；其余点来自直接20窗口测量。没有把142窗口均值拿来冒充20窗口曲线。表中每个条件只列本快照实际最后点；它们步数不同，不能作为同预算方法排名。

| 条件 | 当前点步数 | 同20动作FM 初始→当前 | 自己的辅助KL 初始→当前 |
|---|---:|---:|---:|
| none | 3000 | 0.001894491 → 0.001903323 | not used |
| current | 1500 | 0.001894491 → 0.001977473 | 4.144669 → 4.063472 |
| future | 1500 | 0.001894491 → 0.001968085 | 3.226886 → 3.160225 |

## 完整142窗口（71个独立episodes），另列

| 条件 | 实际步数 | 动作FM |
|---|---:|---:|
| none | 0 | 0.004338924 |
| none | 2500 | 0.004309009 |
| current | 0 | 0.004338924 |
| future | 0 | 0.004338924 |

## 当前可支持的判断

- 动作目标仍可学习、没有出现旧32替换接口的显著loss崩落；这不是clean成功率证明。短验证有反弹，全部保留。
- 两个辅助目标在独立验证上缓慢改善，尚无平台化/收敛证据。目标不同，不能根据future自己的KL比current自己的KL低，就说future方法更好。
- 共同的真实未来关系KL才可横向比较；当前两种方法都只小幅降低，仍远弱于重复当前参照。腕部变化包含相机运动，不能把所有teacher变化叫物体动态。
- 教师重复当前使用4个历史帧及冻结编码器，是privileged目标参照，不是同成本可执行策略。图中学生重复当前虚线只取C0实际测量，后续每点实际repeat-student指标另在CSV。
- loss下降不等于控制收益；保留固定5000与后续clean/Plus开发评测，当前不更换教师/层/头/LR或增大训练步数。未测结果保持为空。

[训练曲线](/path/to/shared/assets/cosmos_visual_alignment/v99_native_relation_main/learning_snapshots/CPU_7169259/training.png) · [验证曲线](/path/to/shared/assets/cosmos_visual_alignment/v99_native_relation_main/learning_snapshots/CPU_7169259/validation20.png) · [全部训练点](/path/to/shared/assets/cosmos_visual_alignment/v99_native_relation_main/learning_snapshots/CPU_7169259/training_raw_points.csv) · [同20全部点](/path/to/shared/assets/cosmos_visual_alignment/v99_native_relation_main/learning_snapshots/CPU_7169259/validation_matched20.csv) · [完整142点](/path/to/shared/assets/cosmos_visual_alignment/v99_native_relation_main/learning_snapshots/CPU_7169259/validation_full142.csv) · [真实CPU回执](learning_snapshots/completed_7169259.json)。


## 新增：三组共同2500完整验证

三组0/2500六份完整142窗口现已齐全并只读核对。动作FM为none0.004309009、current0.004468715、future0.004436461；自己的辅助KL分别下降3.36%/3.44%，共同真实未来KL则current略优于future。不是控制结论，未自动追加训练。详见 [完整142比较](full142_2500_findings.md)。上方旧图仍是原快照，不改写原图或冒充当前完整点。


## 最新图表快照：CPU7169370实际完成

UTC 2026-11-19T09:44:21.158820+00:00，CPU7169370 COMPLETED0:0/19秒。新增三组共同2500完整验证，累计9928条真实训练记录、22个同20验证点和6个完整142点。两张PNG已由AI实际查看，旧快照保留。图中各臂最新步数不同，不能直接把不同末端当同预算比较；同2500比较见上一节。

[训练曲线](/path/to/shared/assets/cosmos_visual_alignment/v99_native_relation_main/learning_snapshots/CPU_7169370/training.png) · [验证曲线](/path/to/shared/assets/cosmos_visual_alignment/v99_native_relation_main/learning_snapshots/CPU_7169370/validation20.png) · [原始训练CSV](/path/to/shared/assets/cosmos_visual_alignment/v99_native_relation_main/learning_snapshots/CPU_7169370/training_raw_points.csv) · [同20验证CSV](/path/to/shared/assets/cosmos_visual_alignment/v99_native_relation_main/learning_snapshots/CPU_7169370/validation_matched20.csv) · [完整142 CSV](/path/to/shared/assets/cosmos_visual_alignment/v99_native_relation_main/learning_snapshots/CPU_7169370/validation_full142.csv)。


## 三组固定5000：最终实际完成

CPU7168948真实核验三模型完成；CPU7169765真实导出15000训练点、33个同20验证点和9个完整142点，PNG均已AI查看。所有旧快照保留。完整结果、数据与成本见 [最终训练报告](completed_training_findings.md)。新clean/OOD尚未完成，结果不填成功率。
