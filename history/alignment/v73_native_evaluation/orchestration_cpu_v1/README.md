# 接续恢复：只迁移CPU元数据协调

原exec句柄91414、17212确实terminal143，host PID不存在、两个fcntl锁空闲；终止原因未知。原主GPU7155016和排队7155018/7155065保留，0重启/重复提交。recovery_protocol.json与submission.json保存实际恢复依据、源码SHA和唯一CPU回执。

CPU7156263使用目前明确允许的ece/coc-ice/ice-cpu，2CPU/12GB/0GPU、18h（实际CPU分区上限）。只启动原封不动的v72训练接续器与v73评测接续器，科学source/数据/权重/LR/20k端点/评测清单均不改。GPU子作业仍使用原coe-ice/coe-gpu资源契约。已真实运行并完成首none2500独立核验。

长任务应以squeue/sacct和CPU作业日志核实存活，不能仅凭状态文件或本机PID判断远端计算节点进程。一次读取超时不意味着终止；只有真实terminal或明确缺失才恢复。被中断时wrapper只终止自己的CPU进程组，不取消GPU作业。

若CPU作业未来真实terminal，先检查所有原GPU handles、提交意图和两套锁，再恢复同源码协调器。若恰在CPU verifier期间中断，保留原CPU日志，用独立新日志重跑相同CPU核验并验证完成证据，然后恢复协调器；不得通过GPU重训制造通过记录。源码/科学gate失败不自动重试。
