# 原生 action-key 对齐：实际学习进展

更新：2026-11-19T23:09:56.623683+00:00。主训练与后续clean/OOD尚未完成。以下入口读取当前有效作业的实际已完成验证；每种来源集合有不可变快照，未测点不插补。

[最新同预算验证表与完整曲线原始点](training_review/validation_latest.md) · [同20全部点](training_review/validation_matched20_latest.csv) · [完整142全部点](training_review/validation_full142_latest.csv) · [全部8reader×2视角](training_review/validation_readers_latest.csv) · [实时训练](STATUS.md)。

## 最新共同点：2000次更新，20窗口/10episodes

| 条件 | 动作FM | 自身辅助KL相对C0 |
|---|---:|---:|
| none | 0.001937445 | not used |
| current | 0.001939629 | -1.586% |
| future | 0.001933345 | -1.307% |

共同C0动作FM为0.001894491。1k时future动作FM较低的差距在2k已明显缩小；动作目标不单调，而两个辅助目标继续下降，不能把辅助拟合直接当控制收益。自己的current/future辅助目标不同，不按其原始KL大小排名。共同futureKL两个相机仍是current略低于future；不据此改参数或宣称哪种控制更强。

完整142/71窗口的三组共同已测点目前仅C0；none另外已完成2500和5000点，这些单独列示，不能与对齐组不同预算比较。后训练308cleantrain/71validation隔离，发布C0见过libero_all。全部新结果来自当前有效分配，没有把旧中断点补进来。

## 真实checkpoint与覆盖

[无对齐5000模型](training_review/first5000_findings.md)已完成GPU参数/optimizer/RNG/动作恢复，CPU7179401完成压缩/解压SHA、336FP32训练tensor/AdamW、5000计数和coverage核对：308episodes/4877不同窗口。它与旧v99none5000训练参数、optimizer及142动作FM逐点一致，是同一个确定性baseline前缀，不是新方法或新seed；旧成绩不重新标记/合并。

本轮保持原生784和已发布actionDiT加QVLoRA/videoLoRA/8层残差读取，不是完整从头训练actionhead。先前完整head的小规模512步诊断也不能替代充分数据训练和闭环对照；用户提出的新head任务仍须独立完成。不能以本轮native兼容性检查通过就声称该要求已满足。

## 执行与证据边界

固定各20000总更新，四个5k/10k/15k/20k候选只按独立full142clean动作FM选点；不按新clean/OOD成功率选点。旧失败32不续训，不改教师/头/LR/lambda/数据，不使用Plus训练图像、扰动增强或动作创新量加权。

CPU7178701此前生成的PNG/PDF为22:14较早快照，保留当时原始点；不是最新2k图，最新数值见上方CSV。待共同完整节点再更新图，避免重复全盘扫描。实际15k诊断豁免仍未到达；三组完成CPU7176964和实际执行CPU7178819通过后，才进入既有clean队列。OOD须完整clean及记录的AIreview后准入。

[2k不可变来源快照](training_review/validation_snapshot_f0c158cff7c6b50b.json) · [首个1k报告](training_review/matched1000/findings.md) · [较早CPU学习快照](training_review/learning_progress_before_matched1000.md)。
