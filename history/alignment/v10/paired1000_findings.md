# H17监督：固定1000步的实际验证

完整训练6866481仍在RUNNING，固定终点2000不变。新策略闭环未运行，没有新clean/OOD成功率；v3正式结果及预留案例不动。

|同预算1000步|验证动作FM|Theia对齐1−cosine|
|---|---:|---:|
|无对齐基线|0.0019009454|不适用|
|Theia-H8|0.0019019883|0.64908357|
|Theia-H17|0.0018635702|0.62607813|

三组相同的20个固定窗口、10个posttraining validation episodes，sample顺序逐条精确对应。发布C0曾见过libero_all；这不是相对于C0预训练的未见episode泛化证明。

- H17动作loss相对匹配基线低1.97%，13/20窗口、8/10 episode均值改善。
- 相对旧H8，动作loss低2.02%，13/20窗口改善，但episode均值只有5/10改善；平均改善并非所有任务/episode一致改善。
- 同一Theia教师、同一投影器/loss定义，对齐loss低3.54%；目标是当前与首个代表未来时刻的两相机patch，不是所有future RGB逐帧监督。
- H17从自身初始动作验证0.0018944913降至0.0018635702。当前仅0与1000两个新测量点，不能据此判断平台化或收敛。

这些是离线拟合/验证信号，不是成功率或OOD收益。维持预锁2000终点，随后只运行40个旧开发案例，与已完成的H8/无对齐同案例配对比较；不以1000步loss选择新checkpoint，不自动启动更长训练。

实际1000次更新覆盖308 episodes、999个不同窗口；窗口在episode内相关，不能算1000个独立示范。1000-step权重已保留在团队共享checkpoint区。

## 新曲线和证据

![Measured validation](evaluation/figures/validation_loss_partial1140.png)
[原始训练曲线](evaluation/figures/training_loss_partial1140.png)、[逐窗口比较](evaluation/paired_validation1000.csv)、[数值与源哈希](evidence/paired_validation1000.json)。H17训练散点截至实际1140步，验证点仍只有0和1000；没有补造中间验证。

## 评测与分析管线

CPU6866658完成8秒：重读旧80条对照的metadata、动作、counter/cache/RNG和40对起点检查；新H17未运行保持空值，不计0%。CPU6866740完成12秒，实际日志绘图与共享assets路径通过；原693步快照及图哈希保留。CPU6866862完成5秒，更新包含实际1000验证的新图。

独立manifest evidence/evaluation_pipeline_preflight.json锁定分析代码与CPU证据。CPU gate6866515仍在等训练终态：只有2000训练/恢复/有限参数和源码通过才提交GPU40例，之后自动排CPU汇总，保留所有gain/loss、两种旧参考和全部视频。训练与推理策略代码的原85源哈希未改变；本轮仅补充独立CPU分析入口。
