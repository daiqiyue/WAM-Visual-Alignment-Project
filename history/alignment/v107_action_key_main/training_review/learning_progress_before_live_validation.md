更新：2026-11-19T22:52:16.494643+00:00。none真实5000checkpoint已GPU恢复及独立CPU7179401验证，336FP32参数/AdamW、5000计数、308episodes/4877实际窗口均通过；full142动作FM0.004297895801。与旧nativebaseline5000参数/optimizer/142动作FM精确一致，因此是确定性基线前缀，不算新方法或独立seed。[详细证据](training_review/first5000_findings.md)。三组20k尚未完成，新控制成绩仍为空；下列1000同预算结果和较早图表保持原测量范围。

# 原生 action-key 对齐：实际学习进展

更新：2026-11-19T22:39:39.062373+00:00。三组首个同预算1000步验证已真正完成。主训练目标仍为各20000步，尚未完成；新closed-loop为0。

## 同预算、同20窗口、10个后训练独立验证episodes

| 条件 | C0动作FM | step1000动作FM | 相对C0 | 自身辅助KL相对C0 |
|---|---:|---:|---:|---:|
| none | 0.001894491 | 0.001900945 | +0.341% | not used |
| current | 0.001894491 | 0.001885541 | -0.472% | -0.611% |
| future | 0.001894491 | 0.001859761 | -1.833% | -0.510% |

这些是实际相同窗口与随机数规则下的离线FM训练目标，不是动作成功率。C0点从真实full142取同20窗口，未把full142均值与20窗口均值混合。自己的current/future辅助目标不同，不比较其原始KL大小。所有新点来自当前有效作业，未借用中断轨迹。

## 共同未来指标与配对

| step1000共同future关系KL | 外部 | 腕部 |
|---|---:|---:|
| none | 1.366423700 | 1.141465006 |
| current | 1.354671655 | 1.135291570 |
| future | 1.357872480 | 1.137109951 |

current在两视角共同futureKL上略低于future，而future在动作FM上略低。不能把其中任一指标的排名直接当作控制收益。future相对none的动作FM在13/20窗口、6/10episode均值上更低，改善并非所有样本一致；current为11/20窗口、8/10episodes。保留全部配对，不根据少量点调参。

全部8reader×2相机的原始点与重复当前teacher/student参照均已保存；C0外部视角与腕部视角相对重复当前教师的方向相反，不泛化为所有视角都更差。

当前仅1000步早期小验证点，不能判断训练充分性、平台期、一般化或OOD提升。保持原结构/教师/LR/权重/数据/预算，等固定full142节点、四个完整里程碑，再按独立clean142动作FM选checkpoint；不以clean/OOD rollout选择。

## 原始证据、成本与当前执行

三组当前有效分配已分别完成真实C0完整142窗/71episodes验证、非零FP32AdamW/RNG冷恢复和下一更新两次精确重放，C0 actionFM均为0.004338923799698766。none的full142在2500步为0.004309008506；与上述同20结果分开列示。clean数据308train/71val隔离，发布C0见过libero_all。

CPU7178701此前已完成204秒真实学习快照和全盘容量扫描：current280/future138个重叠GPU步骤的锁定loss/gradientnorm/diagnostics精确一致；它不是全部步骤逐参数状态证明。旧中断4872条已记录更新/8317GPU秒、可能未落盘更新数unavailable、零更新CUDA424与34秒仍单列保存。

实际15000mask诊断豁免尚未到达。独立CPU7178819已真实提交，等待完整三模型CPU7176964后核查；clean容量7178047也等待该审核。旧失败32不续训。

最后CPU完整Shared扫描396335494144B，加剩余3484414912B主训练/评测预留后399819909056B<400GB。图表计主预算日志预留，旧结果/模型不删除。

CPU7178701的PNG/PDF是较早22:14快照，当时两个新对齐组尚无训练后验证点；图没有伪造1000点，本页新表补充后来真实测量。待后续完整节点再统一更新图，不把旧图称为最新。

[首个1000点完整报告](training_review/matched1000/findings.md) · [全部reader/视角CSV](training_review/matched1000/validation_all8readers_bothviews.csv) · [来源与全部配对](training_review/matched1000/result.json) · [较早CPU原始曲线与成本](training_review/learning_progress_before_matched1000.md) · [当前有效GPU启动证明](actual_valid_execution_startup.json) · [实时训练](STATUS.md)。
