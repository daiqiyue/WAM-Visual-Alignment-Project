# 首个真实5000步里程碑：无对齐基线

2026-11-19T22:52:16.494643+00:00。训练GPU7177286已实际保存/恢复并继续训练；独立CPU7179401 COMPLETED0:0/171秒完成真实文件检查。其他两组仍在训练，整个三组20000预算尚未完成，新clean/OOD结果仍为空。

- checkpoint已存在：/path/to/shared/assets/cosmos_visual_alignment/v107_action_key_main/none/GPU_7177286/checkpoint_05000.pt.gz，压缩大小90829149B，压缩/解压原始SHA均实测一致，没有改变tensor/optimizer精度。
- 336个可训练tensor及保存的AdamW moments全部FP32且有限；已有optimizerstate的更新计数最小/最大均5000。GPU端参数/optimizer/RNG严格恢复、恢复前后物理动作精确一致已实际通过，模型在恢复后继续更新。
- 保存coverage与自身16步资格prefix加实际17–5000日志逐项相符：308clean训练episodes、4877不同窗口。不是只凭forecast或配置推断覆盖。
- 完整142窗口/71episodes动作FM为0.0042978958005387286，C0为0.004338923799698766；单seed离线指标，不是成功率或训练充分性的证明。1000/2500/5000等完整节点分别保留，自己的auxiliary目标不可跨方法直接排名。

## 与旧可靠基线的关系

只读载入旧v99none5000已有checkpoint后，全部可训练参数、optimizer以及142个actionFM样本值均与本次精确一致。旧文件及其SHA不改。新旧checkpoint的序列化SHA不同，因为科学计划/源码/元数据不同；不能据此称它们是两份不同策略权重。

这证明本轮无对齐baseline确定性复现了旧可靠基线的5000步前缀；不是新的alignment方法、独立训练seed或新控制收益。旧20/20clean与65/120OOD仍只属于原v100已完成开发表，不转写成v110新成绩，也不将同案例/同种子的重复当成更多独立样本。当前任务继续到总20000以匹配新监督组预算；最终checkpoint仍只按独立full142clean动作FM从5k/10k/15k/20k选择，尚未选定。

本CPU检查无GPU调用、无新优化器更新、无新rollout，没有重跑旧策略/评测。源程序只读加载已保存状态与实际日志，不构造模型。

## 资源与下一步

保存前主作业完整Shared扫描396339766784B，加剩余3480069056B预算后399819835840B<400GB；新90.8MBcheckpoint从原主预留中支出，旧资产保留。CPU171秒包含Python导入/读取/解压/张量与覆盖检查，不是GPU训练成本。主作业的实时allocated GPU时间在Slurm中继续累计，不能用CPU时间替代。

保留现有三个RUNNING句柄和固定预算，不追加失败32训练，不依据早期loss修改教师/层/head/LR/lambda。等待另外两组预定full142节点和各自里程碑；三组全部完成后独立CPU7176964及actual15k诊断CPU7178819通过，才允许既有clean评测链；OOD需完整clean和记录的AIreview后另行准入。整体OOD接近clean目标仍未达到。

[完整CPU检查记录](first5000_completed_7179401.json) · [最新学习进展](../learning_progress.md) · [当前运行状态](../STATUS.md)。
