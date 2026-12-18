# 固定参考约束 × 当前 V-JEPA2 对齐：配对开发结果

两组独立从同一 v184 global10000 权重和完整 AdamW 继续5000步。保留原生784 tokens、8 reader、原动作/视频目标和动作头；训练仅clean LIBERO-10。发布预训练模型曾见过libero_all。此实验不是从头训练完整action head。共同v184包含已有clean腕部定位监督历史（1250个辅助槽、179个训练episodes、六任务），四格都继承该历史；本轮比较新增阶段的增量作用。继续训练对照不等于原始发布策略，参见baseline_lineage/findings.md。

两组共有固定共同起点策略的flow-velocity约束，权重1；仅K/V对齐权重分别0和0.01。推理移除教师和参考，没有新推理分支。

| 设置 | Clean | OOD | 光照 | 背景 | 传感器 |
|---|---|---|---|---|---|
|Continuation control|100.0% (20/20)|55.0% (66/120)|85.0% (34/40)|30.0% (12/40)|50.0% (20/40)|
|+ K/V alignment|95.0% (19/20)|54.2% (65/120)|90.0% (36/40)|25.0% (10/40)|47.5% (19/40)|
|+ Fixed reference|100.0% (20/20)|55.8% (67/120)|85.0% (34/40)|32.5% (13/40)|50.0% (20/40)|
|+ Reference + K/V|100.0% (20/20)|53.3% (64/120)|85.0% (34/40)|25.0% (10/40)|50.0% (20/40)|

原生和无参考K/V结果复用已完成的同初始化、同训练预算、同checkpoint协议和同案例结果；不是本轮新seed。主要比较是两个同样带参考约束的新组。

本轮新组逐案例配对与任务聚类区间：`{"Clean": {"arm": "reference_and_KV", "reference_arm": "reference_control", "cases": 20, "wins": [], "losses": [], "net_percentage_points": 0.0, "task_cluster_95pp": [0.0, 0.0]}, "OOD": {"arm": "reference_and_KV", "reference_arm": "reference_control", "cases": 120, "wins": ["plus_t03_c0_v1_i08", "plus_t05_c0_v1_i07", "plus_t05_c2_v0_i07", "plus_t05_c2_v1_i07", "plus_t08_c2_v1_i07"], "losses": ["plus_t01_c2_v0_i08", "plus_t02_c1_v1_i08", "plus_t03_c1_v0_i07", "plus_t05_c0_v0_i07", "plus_t05_c1_v0_i07", "plus_t05_c2_v1_i08", "plus_t08_c2_v1_i08", "plus_t09_c0_v1_i08"], "net_percentage_points": -2.5, "task_cluster_95pp": [-5.0, 0.0]}, "Light Conditions": {"arm": "reference_and_KV", "reference_arm": "reference_control", "cases": 40, "wins": ["plus_t03_c0_v1_i08", "plus_t05_c0_v1_i07"], "losses": ["plus_t05_c0_v0_i07", "plus_t09_c0_v1_i08"], "net_percentage_points": 0.0, "task_cluster_95pp": [-7.5, 7.5]}, "Background Textures": {"arm": "reference_and_KV", "reference_arm": "reference_control", "cases": 40, "wins": [], "losses": ["plus_t02_c1_v1_i08", "plus_t03_c1_v0_i07", "plus_t05_c1_v0_i07"], "net_percentage_points": -7.5, "task_cluster_95pp": [-15.0, 0.0]}, "Sensor Noise": {"arm": "reference_and_KV", "reference_arm": "reference_control", "cases": 40, "wins": ["plus_t05_c2_v0_i07", "plus_t05_c2_v1_i07", "plus_t08_c2_v1_i07"], "losses": ["plus_t01_c2_v0_i08", "plus_t05_c2_v1_i08", "plus_t08_c2_v1_i08"], "net_percentage_points": 0.0, "task_cluster_95pp": [-7.5, 7.5]}}`。

这是seed0、20clean及120已暴露LIBERO10/Long Plus视觉开发案例。成绩不能叫完整LIBERO-Plus或未见最终测试，不能据此宣称普遍显著性。

训练/验证曲线保留全部真实点。辅助loss下降与控制收益分别报告，不把它们等同。GPU分配费用仍需与Slurm各次allocation记录核对，不以wall clock训练日志替代。

新增结果不会混入v3正式表格。下一实验需由这里的配对控制结果和验证进展给出单一依据，当前报告不自动延长步数或改变教师/损失。
