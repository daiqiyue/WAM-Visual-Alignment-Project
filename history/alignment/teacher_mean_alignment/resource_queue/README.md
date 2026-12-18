# 2026-11-25T02:02:28.265726+00:00 — 修正资源观察器，原GPU作业继续

旧CPU观察器按sacct重建的运行预留与控制器实际值不一致。独立只读检查显示实际控制器预留110760 GPU秒、会计重建89759 GPU秒；在115200秒上限和3600秒余量下，当前只有840秒可申请，不足6小时长段。差异来源未证明，不能继续用重建值冒充控制器准入额度。

新CPU观察器7299930已实际RUNNING，采用控制器实时用户QOS预留与会计估算两者较高值，同时核对50作业名额；4个CPU解析/拒绝歧义案例通过。旧7299320仅CPU观察器已停止、日志/源码/状态快照保留。三个GPU ID不变、无重启/重交，145份冻结科学源码哈希一致；只管理本项目待运行作业的合法分区/QOS，不修改其他项目。基线继续训练，任务/教师两组仍排队。无新增闭环成绩。

证据：alignment/teacher_mean_alignment/resource_queue/controller_observer_active_verified.json；quota_v3_submission.json；controller_quota_verified.json。

---

Official Slurm references: https://slurm.schedmd.com/scontrol.html (assoc_mgr) and https://slurm.schedmd.com/sacctmgr.html (MaxTRESRunMinsPerUser). Controller cache is the actual scheduler-side observation; reconstructed per-job accounting can differ. This does not change the total experiment GPU budget.

# 最新：同时检查提交名额和运行分钟额度

2026-11-25T01:29:18.016202+00:00：旧CPU7298232只检查50个提交名额，遗漏了每用户1920GPU运行分钟限制；当两组变为MaxGRESRunMinsPerUser时，已停止该旧观察器，保留全部日志/首次转移证据。新的CPU7298672实际运行，读取squeue/sacct/sacctmgr，按当前运行作业剩余申请时间估计额度，并留60GPU分钟处理记账竞争。此数值不是本研究累计GPU费用或新的训练预算；Slurm仍是权限与额度的最终判断者。

保留一个当前可容纳的6h待运行请求在COE；其他超出共同可容纳范围的本项目待运行请求返回ICE，十五分钟内不反复切换。已实际将7296337返回ICE；7296283现已在COE/H100011-3-0运行，7296340仍ICE等待。所有操作只允许原三个ID、相同用户/ece/工作目录/脚本/6h/单H100；不取消、重交或重启GPU，也不改其他项目。

实际基线已完成142窗/71episodes的初始验证，全部动作指标逐项与旧共同C0一致；这不是已训练完成或成功率提升。新闭环结果仍unavailable。

[实际quota事件](quota_changes.jsonl) · [观察器状态](quota_watch_status.json) · [原C0验证实际读回](../progress_readback/first_common_initial_validation.json)。调度参数含义参考[SchedMD官方资源限制](https://slurm.schedmd.com/resource_limits.html)。

---

# 已授权队列观察器

CPU7298232已实际运行，复用上一配对实验已用的观察器，仅将其三个目标ID绑定为7296283/7296337/7296340。每次核对用户、ece账户、工作目录、TRAIN_GPU.sbatch、6h时限和单H100请求。只有ICE待运行作业且COE当前作业数<50时，才尝试修改原作业的partition/QOS；Slurm继续执行所有容量/权限限制，不绕过配额。

不提交、取消、重启或requeue任何GPU；不修改其他项目作业，不改模型、配置或评测。5h只是这个CPU观察器的期限，届时仍保留全部原GPU作业，不是训练/GPU预算。原训练与后续审核/开发评测依赖链不变。

当前COE名额在49/50间变化，手动核对时已回到50，因此没有强行修改。CPU观察器持续等待实际空位；行动记录写到上级queue_changes.jsonl，状态写queue_watch_status.json。队列变更不代表训练完成，新OOD结果仍unavailable。
