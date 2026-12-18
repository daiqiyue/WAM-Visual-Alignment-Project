# 原生 action-key 对齐：学习进度入口

更新：2026-11-20 UTC。三组仍在训练，总预算各20000；尚无新clean/OOD成功率。只读汇总保留全部实测点及不可变来源快照。

**[最新同预算验证表：同20窗口与完整142窗口分开](training_review/validation_latest.md)**

[同20全部实际点](training_review/validation_matched20_latest.csv) · [完整142全部实际点](training_review/validation_full142_latest.csv) · [全部8reader×2视角](training_review/validation_readers_latest.csv) · [实时训练](STATUS.md)。

## 共同5000更新：完整142窗口/71episodes

| 条件 | 完整动作FM | 相对自身C0 | 自身辅助KL相对C0 |
|---|---:|---:|---:|
| none | 0.004297896 | -0.946% | not used |
| current | 0.004314053 | -0.573% | -4.396% |
| future | 0.004306945 | -0.737% | -3.272% |

共同完整C0动作FM为0.004338924。三组均略降，两个对齐组尚未低于匹配无对齐基线；自己的current/future辅助目标不同，不按原始KL横向排名。辅助目标下降不等于控制收益或已充分训练，尚不足判断平台期。固定20窗口的小样本趋势与完整均值可不同，保留两套scope，不按波动改变方案。

相同20窗口的共同5k动作FM为0.001854840/0.001873447/0.001857760（none/current/future）；共同future关系KL在两个视角都是current较低，但这不能替代动作或OOD评测。

## 真实学习曲线与原始数据

CPU7181050已COMPLETED0:0/173秒，读取实际有效日志，0训练更新、0rollout；25个同20验证点、9个完整142点和全部8reader/两视角保留。没有插值成实测，原始loss点与每100个已观测记录的均值同时保存。图已由AI查看，不冒称人类审阅。none曲线较长来自较早启动；跨方法判断仍需相同步数。部分目标全mask时loss为0不是完美拟合。

- [训练原始点与均值图](/path/to/shared/assets/cosmos_visual_alignment/v107_action_key_main/learning_snapshots/CPU_7181050/training.png)
- [同20验证与参照图](/path/to/shared/assets/cosmos_visual_alignment/v107_action_key_main/learning_snapshots/CPU_7181050/validation20.png)
- [完整142原始表](/path/to/shared/assets/cosmos_visual_alignment/v107_action_key_main/learning_snapshots/CPU_7181050/validation_full142.csv)
- [真实执行与重放回执](training_review/completed_7181050.json)

快照时none/current/future实际总step为9996/5844/5684，各已覆盖308训练episodes，不同窗口9449/5659/5511。这是当时快照，不替代实时训练状态。替换教师作业与原运行重叠2892/1980条的动作/视频/辅助loss、梯度范数和诊断字段全相同；不是逐更新参数精确证明。分配时长、显存和缓存计数不参与该重放比较。

## 已有证据与未完成要求

- [无对齐5000完整checkpoint](training_review/first5000_findings.md)：GPU参数/optimizer/RNG/物理动作恢复和CPU实际SHA、336FP32 tensor/AdamW/5000计数、308episodes/4877窗口通过。它与旧v99none5000参数/optimizer/142动作FM一致，不计新方法或独立seed；旧成绩不重标或合并。
- v107保持发布actionDiT/QVLoRA、原生784与多层残差路径。它不是从头训练完整head。独立[v111 fresh-head基线](../v111_scratch_multilayer_head/README.md)已通过CPU并启动GPU，但实际16-update证明、充分训练和闭环尚未完成；不能替代匹配对齐比较或真实AGRA/S-VAM集成。
- 308cleantrain/71validation后训练隔离；发布C0见过libero_all。没有Plus训练图像、扰动增强或动作创新量权重；教师只进loss，不进入执行输入。
- v107四个5k/10k/15k/20kcheckpoint只按full142clean动作FM选点。三组完整训练CPU7176964及实际15000诊断CPU7178819通过后进入已排队clean；OOD还需完整clean和记录AIreview。旧失败32不续训。
- CPU7178701图是历史快照，现由7181050补充，不删除旧文件。[历史完整2500学习报告](training_review/learning_progress_before_common_full5000.md)。目标仍未实现，不能将loss或相似度变化转述成OOD成功率提升。
