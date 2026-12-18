# 零更新GPU失败的执行恢复

原GPU7102891在compute-node进行初始model.to(cuda)时报CUDA设备忙/不可用，148分配秒、0更新、0rollout。具体驱动/设备根因未证实；节点已在项目旧排除表中，本次提交遗漏了该表。原失败日志/目录与作业记录全部保留。

只取消7个已核对为本分支PENDING且依赖无法满足的后继，未触碰其他项目。原main_jobs归档。新执行适配器保持198来源的原科学计划不变，只改独立attempt1路径、应用已有排除表、在单独进程预检Slurm分配GPU、绑定执行恢复源快照。没有改教师、层、head、LoRA、LR、loss、数据、归一化、time/PE、采样或20k/140预算。

CPU7103668完成62秒。重试GPU7103669在compute-node，H100实际计算/同步通过，已开始真实更新；首16步样本/action/align/video loss/grad_norm与独立C0资格记录逐位相等。这里不额外声称16步所有参数已经单独导出比对。5k及后续仍各需完整GPU恢复/原生采样和独立CPU核验；当前未完成5k，没有新rollout。

[固定恢复协议](plan.json) · [CPU实际核验](audit_completed.json) · [GPU实际预检](GPU_probe_7103669.json) · [新作业](jobs.json) · [当前训练状态](../outputs/dinov3_full5000_attempt1/warm_theia/seed0/status.json)
