# v21：71验证episode的固定5,000端点

No checkpoint selected. Current/future Gaussian policy protocol unchanged. No real future enters actor. C0 saw libero_all before LIBERO10 post-training. Dataset task IDs differ from policy IDs. Lower loss or closer common-C0 memory alone is not an OOD control benefit; different-teacher MSE not ranked.

142窗口来自全部71个原保留episode，每个两个固定时刻；不加入训练。旧Memory端点直接复用，新计算原Aug与两组v21；全部原20输入/每项标量必须精确复现后接纳。原20学习曲线与本表分开。

| Metric (micro mean) | Old aug | Old + Memory | New aug | New + Memory |
|---|---:|---:|---:|---:|
| mean_action_loss | 0.05081258 | 0.05014764 | 0.05076950 | 0.04963800 |
| mean_photometric_action_loss | 0.06929703 | 0.06770187 | 0.07204622 | 0.06861557 |
| mean_official_optical_action_loss | 0.08652527 | 0.08378509 | 0.08194015 | 0.07978120 |
| mean_background_action_loss | 0.25394598 | 0.24304939 | 0.14550917 | 0.13787786 |
| mean_video_loss | 0.10368923 | 0.10370926 | 0.10429714 | 0.10443788 |
| mean_alignment_loss | 0.08322560 | 0.06090753 | 0.07385860 | 0.04744903 |
| mean_fixed_C0_clean_memory_error | 0.00715887 | 0.02566044 | 0.01114328 | 0.04022991 |
| mean_fixed_C0_photometric_memory_error | 0.09330987 | 0.09898950 | 0.09413857 | 0.10911044 |
| mean_fixed_C0_official_optical_memory_error | 0.09142535 | 0.08653504 | 0.08691130 | 0.09416330 |
| mean_fixed_C0_background_memory_error | 0.27136098 | 0.23302874 | 0.24351575 | 0.21891336 |

三次新只读验证分配GPU 1516秒；旧数据/旧Memory不重计。

所有窗口、episode、dataset-task配对差异保留CSV；图表只展示已测值。动作success仍以独立闭环报告为准；common-C0是额外诊断，不改写原Memory目标或把无对齐误叫teacher训练。
