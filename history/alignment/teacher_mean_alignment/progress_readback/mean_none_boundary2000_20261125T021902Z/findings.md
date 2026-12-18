# mean_none: committed 2000 new optimizer updates

Actual 2000 different windows / 308 train episodes. Full checkpoint checksum and GPU hot recovery passed. Cold next-update evidence at read time: False.

All plotted points are measured on the same 142 windows / 71 independent validation episodes. The rolling recovery lease is not a permanent intermediate checkpoint. This report contains no new closed-loop success rate or alignment-benefit claim.

相对共同起点：动作FM +0.454%，六维归一化动作MAE −0.082%；没有可信收益结论。首段实际分配3873 GPU秒，纯保留更新耗时2680.84秒；额外1次next-update探测被丢弃，未计入2000步。旧的16步永久weights保留，当前完整lease为global12000。
