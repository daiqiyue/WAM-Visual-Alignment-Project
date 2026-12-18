# 固定配对开发评测：只读进度

2026-11-24T22:14:39.449067+00:00

两组5000新增更新均已完成并独立审核。仅统计已完成原严格reset、IPC和逐案例审核的整分片。

| 设置 | Clean | OOD已审核前缀 | 光照 | 背景 | 传感器 |
|---|---|---|---|---|---|
|reference_control|20/20 (100.0%)|64/100 (64.0%)|32/36 (88.9%)|13/32 (40.6%)|19/32 (59.4%)|
|reference_and_KV|20/20 (100.0%)|36/60 (60.0%)|18/20 (90.0%)|7/20 (35.0%)|11/20 (55.0%)|

已审核新增rollout：200/280。未完成分片不计入分母；不同进度不能直接比较。

新组在相同已审核案例上的配对：`{"Clean": {"trials": 20, "alignment_wins": [], "alignment_losses": [], "net_percentage_points": 0.0}, "OOD": {"trials": 60, "alignment_wins": ["plus_t03_c0_v1_i08"], "alignment_losses": ["plus_t01_c2_v0_i08", "plus_t02_c1_v1_i08", "plus_t03_c1_v0_i07"], "net_percentage_points": -3.3333333333333335}, "Light Conditions": {"trials": 20, "alignment_wins": ["plus_t03_c0_v1_i08"], "alignment_losses": [], "net_percentage_points": 5.0}, "Background Textures": {"trials": 20, "alignment_wins": [], "alignment_losses": ["plus_t02_c1_v1_i08", "plus_t03_c1_v0_i07"], "net_percentage_points": -10.0}, "Sensor Noise": {"trials": 20, "alignment_wins": [], "alignment_losses": ["plus_t01_c2_v0_i08"], "net_percentage_points": -5.0}}`。

本研究已终态GPU allocations合计29723秒（8.256389 GPUh），含失败及诊断；完整范围及原始sacct见summary.json/sacct_raw.txt。运行中的分配费用不假装已完成。

共同起点v18410k含此前clean腕部定位监督；不是原发布C0。原动作DiT、784位置、两相机、动作协议保持，教师/reference只在训练使用。全部模型/评测/报告锁已重新核对。

这里只报告进度；尚未全部完成时，不由loss或局部成功数推断可信OOD收益，也不改变原锁定终点、案例和参数。
