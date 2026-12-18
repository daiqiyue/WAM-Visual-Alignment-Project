# 固定1000步验证：CPU补充读出

这不是闭环成功率。维持原定2000步终点，不按中期结果挑checkpoint或自动延长训练。

|同预算1000步参考|指标|新分支|参考|相对变化|改善窗口/20|改善episode/10|
|---|---|---:|---:|---:|---:|---:|
|augmentation_only|action_loss|0.00348304|0.00347420|+0.25%|13|6|
|augmentation_only|augmented_action_loss|0.03811608|0.03800539|+0.29%|7|4|
|memory_consistency|action_loss|0.00348304|0.00356694|-2.35%|15|8|
|memory_consistency|augmented_action_loss|0.03811608|0.03737374|+1.99%|7|5|

增强H17对齐clean Theia的验证1−cosine：0.63107918；clean读出：0.65866550。不与自一致性MSE横向排名。

固定20窗口/10个posttraining独立验证episodes；C0见过libero_all，不是相对于预训练未见episode的证明。先1000次实际采样顺序与原同增强控制精确一致；保留权重已CPU检查step/初始化/参数有限性。训练恢复/正式终态检查仍由2000步门控执行。
曲线与完整原始点：[learning_progress.md](evaluation/learning_progress.md)。当前尚无新clean/OOD成功率，不从loss推断鲁棒性。
