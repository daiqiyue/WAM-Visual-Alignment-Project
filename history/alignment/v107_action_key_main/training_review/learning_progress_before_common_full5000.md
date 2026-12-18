# 原生 action-key 对齐：学习进度入口

更新：2026-11-19T23:14:19.124866+00:00。三组仍在训练，总预算各20000；尚无新clean/OOD成功率。所有后续新验证点由只读汇总器更新下面的入口，并保留不可变来源快照。

**[最新同预算验证表：同20窗口与完整142窗口分开](training_review/validation_latest.md)**

[同20全部实际点](training_review/validation_matched20_latest.csv) · [完整142全部实际点](training_review/validation_full142_latest.csv) · [全部8reader×2视角](training_review/validation_readers_latest.csv) · [实时训练](STATUS.md)。

## 本次实际观察：2500更新的完整142窗口/71episodes

| 条件 | 完整动作FM | 自身辅助KL相对C0 |
|---|---:|---:|
| none | 0.004309009 | not used |
| current | 0.004312509 | -2.185% |
| future | 0.004319249 | -1.761% |

共同完整C0动作FM为0.004338924。三组均略降，两个对齐组仍未优于匹配无对齐基线；这是早期离线点，不能转为clean/OOD控制结论。相同2500步的20窗口动作FM却较各自同20的C0回升，说明小样本均值与完整均值趋势可能相反；不混用两种scope，不因20窗口波动直接认定训练退化/过拟合。

保留全部1k/2k/2500点，早期小优势没有持续扩大；aux目标下降不等于控制改善。自己的current/future辅助目标不同，不按原始KL排名。当前不足判断平台期或训练充分性，继续原20k固定预算与选点规则，不改教师/头/LR/lambda或训练数据。

## 已完成的其他证据与尚未完成要求

- [无对齐5000完整checkpoint](training_review/first5000_findings.md)：GPU参数/optimizer/RNG/物理动作恢复，以及CPU7179401压缩/原始SHA、336FP32训练tensor/AdamW/5000计数、308episodes/4877实际窗口均通过。它和旧v99none5000参数/optimizer/142动作FM一致，不计新方法或独立seed；旧成绩不重标或合并。
- 当前已发布actionDiT/QVLoRA加原生784多层残差路径，不是从头训练完整head。[原新head任务保持开放](training_review/OPEN_REQUIREMENTS.md)；512步小样本测试和兼容性恢复不替代充分数据训练/闭环对照。
- 308cleantrain/71validation后训练隔离；发布C0见过libero_all。没有Plus训练图片/扰动增强/动作创新量权重；teacher仅loss，不进入执行输入。
- 四个5k/10k/15k/20kcheckpoint只按full142clean动作FM选点。三组完整训练CPU7176964及实际15000诊断CPU7178819通过后，才进入已排队clean链；OOD还需完整clean和记录AIreview。旧失败32保持不续训。
- CPU7178701图为22:14较早快照，不称最新；共同完整节点后再统一更新图。新原始点见上方CSV。[历史报告](training_review/learning_progress_before_common_full2500.md)与全部原始文件保留。
