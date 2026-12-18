# 原生 action-key 实验：实际学习快照

UTC 2026-11-19T22:14:15.564223+00:00。CPU7178701已COMPLETED0:0/204秒。分析只读取已有日志；0新训练更新、0新rollout。PNG已由AI实际查看，不是人类审阅。

## 当前有效训练轨迹

| 条件 | 实际总step（含自身16步资格前缀） | 已覆盖train episodes | 不同训练窗口 |
|---|---:|---:|---:|
| none | 3655 | 308 | 3595 |
| current | 296 | 284 | 296 |
| future | 154 | 154 | 154 |

这是CPU读取时快照，不是20k完成。308clean训练episodes/71独立后训练验证episodes固定；发布C0见过libero_all。此处覆盖统计合并已验证的自身16步前缀，未把不同噪声当成不同示范。

## 修正是否改变了训练行为

- current：实际重叠280步（17–296），逐行step/sample/action_loss/auxiliary_KL/video_loss/gradient_norm/weight/diagnostics全部精确一致，差异0行。
- future：实际重叠138步（17–154），逐行step/sample/action_loss/auxiliary_KL/video_loss/gradient_norm/weight/diagnostics全部精确一致，差异0行。

这是实际GPU日志的标量/梯度范数重放一致性，不是这些全部步骤的参数逐元素证明。两组各自的非零AdamW/RNG冷恢复和下一步两次精确重放已在当前实际GPU分配上完成；当前三份真实C0完整142窗验证actionFM同为0.004338923799698766。

无效近未来的step15000尚未运行。新增独立CPU7178819已经实际提交、等待完整训练CPU7176964；它会检查所有固定梯度诊断点及实际15000豁免记录、保留日志和独立执行清单。后续clean容量7178047现在额外等待该核验，不能仅凭合成CPU复现宣称15kGPU路径已经通过。

旧current/future被中止的4872条已记录更新、8317分配GPU秒和所有原文件单独保留，不混入有效学习曲线；可能未落盘的最后更新数仍为unavailable。零更新CUDA失败424秒和34秒另列。

## 验证进展与限制

无对齐组完整142窗/71episodes动作FM：C0 0.004338923800 → step2500 0.004309008506（约下降0.69%）。固定20窗/10episodes在step3000为0.001903323400，初始0.001894491294；两个样本集合分别列出，不能混成一条曲线。

两个恢复后的对齐组当前快照只有C0验证点。尚不能比较训练后辅助目标改善、方法排名或平台期；不借用已中止轨迹1000步验证来补当前曲线。无新增clean/OOD控制结果，loss变化不是成功率。

共同future关系KL保留全部8reader与2视角，当前教师/学生重复当前参照均来自实际记录。C0外部视角学生futureKL 1.36635，重复当前教师0.51541；腕部学生1.14143，重复当前教师1.29720，方向相反。不能概括为所有视角都弱于重复当前，也不把这个读出差别当因果控制证据。自己的辅助目标current/future不同，原始KL不能直接按大小排名。

训练图保留全部原始点，100条可用loss的分组均线只用于显示；视频未算的点不插补，缺未来目标的辅助0表示mask而非拟合完美。全部CSV与16个reader/view拆分保留。

## 下一步与资源

保留已锁定每组20000总更新预算、独立C0、相同原生784/actionDiT/QVLoRA/videoLoRA/8残差读取和clean数据；本轮未扩大预算。到固定2500/5000/10000/15000/20000完整验证点再评估，四个里程碑只按独立clean142动作FM选点。不得用后续clean/OOD rollout挑checkpoint。旧失败32不续训。

CPU完整Shared测量396335494144B，加本次主训练及后续评测剩余预留3484414912B后399819909056B<400000000000B；图表属于原主预算的日志预留。实际硬上限继续核实，不删除旧模型/结果。

[训练曲线](/path/to/shared/assets/cosmos_visual_alignment/v107_action_key_main/learning_snapshots/CPU_7178701/training.png) · [同20验证曲线](/path/to/shared/assets/cosmos_visual_alignment/v107_action_key_main/learning_snapshots/CPU_7178701/validation20.png) · [原始训练点](/path/to/shared/assets/cosmos_visual_alignment/v107_action_key_main/learning_snapshots/CPU_7178701/training_raw_points.csv) · [完整142验证点](/path/to/shared/assets/cosmos_visual_alignment/v107_action_key_main/learning_snapshots/CPU_7178701/validation_full142.csv) · [全部reader/视角原始点](/path/to/shared/assets/cosmos_visual_alignment/v107_action_key_main/learning_snapshots/CPU_7178701/validation_all8readers_bothviews_matched20.csv) · [重叠重放](/path/to/shared/assets/cosmos_visual_alignment/v107_action_key_main/learning_snapshots/CPU_7178701/actual_overlap_replay.json) · [当前GPU启动证明](actual_valid_execution_startup.json) · [实时进度](STATUS.md)。
