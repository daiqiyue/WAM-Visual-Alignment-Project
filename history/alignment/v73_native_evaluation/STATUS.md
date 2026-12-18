# CPU接续恢复与结果产生前统计锁定（UTC 2026-11-18T09:18:34.713897+00:00）

原exec两个接续器terminal143原因未知，已核实结束/lock释放；相同源代码迁入CPU7156263（coc-ice/ice-cpu，无GPU），没有重启模型作业。none2500 GPU完成，独立CPU核验已完成，三组20k仍未就绪，420计分评测not run。

补充配对协议在新计分结果0时锁定并通过CPU算术/案例覆盖检查：current−none、future−none、future−current，原始正负配对和10任务聚类区间均保留，仅已暴露单seed开发分析。[协议](paired_analysis/protocol.json)。以下保留历史。

---

# completed：固定案例、CPU契约及16步部署入口（UTC 2026-11-18T08:38:17.137367+00:00）

H200预检失败和数值最小复现保留，H100/8462Y+资源恢复后10个起点和三模型strict restore/IPC/reset全部GPU与CPU通过。没有容差放松，0新增训练、0计分rollout。20k完整模型仍未就绪、部署/420评测均not run。[实际证据](findings.md)。
