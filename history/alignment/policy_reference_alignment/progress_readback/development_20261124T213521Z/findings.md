# 固定配对开发评测：只读进度

2026-11-24T21:35:21.943666+00:00

两组5000新增更新均已完成并独立审核。仅统计已完成原严格reset、IPC和逐案例审核的整分片。

| 设置 | Clean | OOD已审核前缀 | 光照 | 背景 | 传感器 |
|---|---|---|---|---|---|
|reference_control|20/20 (100.0%)|38/60 (63.3%)|17/20 (85.0%)|9/20 (45.0%)|12/20 (60.0%)|
|reference_and_KV|20/20 (100.0%)|16/20 (80.0%)|8/8 (100.0%)|6/8 (75.0%)|2/4 (50.0%)|

已审核新增rollout：120/280。未完成分片不计入分母；不同进度不能直接比较。

新组在相同已审核案例上的配对：`{"Clean": {"trials": 20, "alignment_wins": [], "alignment_losses": [], "net_percentage_points": 0.0}, "OOD": {"trials": 20, "alignment_wins": [], "alignment_losses": [], "net_percentage_points": 0.0}, "Light Conditions": {"trials": 8, "alignment_wins": [], "alignment_losses": [], "net_percentage_points": 0.0}, "Background Textures": {"trials": 8, "alignment_wins": [], "alignment_losses": [], "net_percentage_points": 0.0}, "Sensor Noise": {"trials": 4, "alignment_wins": [], "alignment_losses": [], "net_percentage_points": 0.0}}`。

本研究已终态GPU allocations合计25692秒（7.136667 GPUh），含失败及诊断；完整范围及原始sacct见summary.json/sacct_raw.txt。运行中的分配费用不假装已完成。

共同起点v18410k含此前clean腕部定位监督；不是原发布C0。原动作DiT、784位置、两相机、动作协议保持，教师/reference只在训练使用。全部模型/评测/报告锁已重新核对。

这里只报告进度；尚未全部完成时，不由loss或局部成功数推断可信OOD收益，也不改变原锁定终点、案例和参数。
