# 原评测请求CPU碎片适配：未新增评测

原GPU7270767仍为同一个排队请求，没有取消或补投、没有新增训练或试验case。实际资源观察显示合格H100节点留有GPU但只剩4个CPU；已将它的NumCPUs和CPUsPerTask从8改4，保持原Torch/OMP8线程与所有策略数值配置。峰值RSS实测约63.3–64.8GiB，96G内存不缩减。

第一次更新后，MinCPUsNode仍残留8，且旧两个CPU队列辅助器把60分钟回改40；这些实测事件保留。只停了本实验的两个1CPU辅助器7265582/7267021，保留原评测主控制器7260528及GPU7270767。替代CPU7271036已真实RUNNING并通过scope/时间选择检查；它独立维护time/minCPU和合法QOS迁移，拒绝running/held/其他项目。当前GPU请求已实际为4CPU、每节点最低4CPU、60分钟、96G。

这只是调度更改，不是新的策略方法。前三个完整分片最长1153秒，但4CPU下吞吐尚未测量，不能宣称更快或已通过GPU验收。启动后仍必须通过原四重置、C0 fixture、IPC物理动作逐值相等及冻结checkpoint检查；不降低容差。原病例/初始态/RNG/动作归一化/模型/数据/协议/52份科学源未改。后续8CPU请求仍40分钟；仅明确4CPU请求采用60分钟。

[资源及内存证据](admission.json) · [初次更新](actual_update.json) · [旧辅助器处置](old_helper_disposition.json) · [新CPU真实准入](replacement_bridge_admission.json) · [实际修正请求](corrected_pending_request.json) · [独立更新journal](replacement_bridge_events.jsonl)。

2026-11-24T05:07:41.242642+00:00 后续仅为原请求增加TimeMin=00:45:00（最高60分钟），实测scontrol已确认保持。此前最长完整8CPU分片1153秒，45分钟高于2倍+5分钟；4CPU耗时仍未测量，故只是保守调度估计，不能说已验收或保证按时。GPU仍PENDING Priority，不新增评测结果。[准入依据](flexible_backfill_admission.json) · [实际更新](flexible_backfill_actual.json)。

2026-11-24T05:28:51.745588+00:00 实际4CPU完整分片已完成并原控制器审核：840秒、20case、0infra错误。次一原请求7271796据此改同样4CPU/MinCPU4/96G/45–60分钟。[依据及实改](reuse_four_CPU_7271796.json) · [实际API回执](reuse_four_CPU_7271796_actual.json)。已有8CPU和4CPU记录中，同一训练current/seed7的8×7物理动作SHA相同，仅一个固定chunk，不代表普遍数值等价。[只读核对](existing_IPC_four_vs_eight_exact.json)。
