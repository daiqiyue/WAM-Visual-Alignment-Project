# completed：140条开发评测全部完成（UTC 2026-11-18T06:22:13.458356+00:00）

已通过逐条协议、起点、动作轨迹/RNG/counter/cache检查及CPU配对汇总。CSA clean19/20、光照34/40、背景10/40、传感器19/40、OOD63/120；匹配uniform为20/20、34/40、11/40、20/40、65/120。OOD4赢6输，clean0赢1输，没有净提升证据。不扩展CSA训练或按成绩挑checkpoint。

本轮0新策略训练；复用原独立C0的CSA20k端点。部署及七组GPU全部COMPLETED0:0，CPU汇总completed；共25918 GPU秒（7.1994GPU小时，含部署），原待启动CPU7153045取消记录保留。结果仅一个seed、已暴露LIBERO10/Long三视觉类别开发子集，不是完整或未见LIBERO-Plus。

[完整结果](findings.md) · [逐案例与录像](results/rollouts.csv) · [完成证据](evaluation_completion.json)。以下为历史快照。

---

# CPU汇总执行补充

Slurm提交配额目前被现有作业占满；已启动仅等待状态和汇总metadata的本地CPU执行器，见CPU_analysis_driver.json。不占GPU、不重跑rollout；七组全部completed后执行已锁定analyze.py。该CPU汇总还未完成，不提前报告成功率。

---

# 最新实际状态（UTC 2026-11-18T06:04:10.220935+00:00）

7组中5组已completed，两个作业7153043/7153044仍运行；当前133/140条已落盘，尚不发布部分成功率。部署已完成；0新增策略训练。原排队CPU汇总7153045已在启动前取消以释放本项目提交配额，其他项目作业未动；全部7组完成后以CPU-only方式运行既有analyze汇总，当前没有自动汇总作业。以下为历史快照。

---

# CSA已训练模型：部署通过、开发评测在途（UTC 2026-11-18T04:57:14.033225+00:00）

completed：v65独立C0训练20k/308episodes/17788windows，独立CPU全状态恢复通过；本轮无新训练。GPU7153037已通过340张量严格恢复、无CSA/Theia/projector推理、8路读出×4步采样、IPC/缓存/counter/RNG检查。

running/queued：7组固定20例，共140新开发rollout；7153038/39/40由Slurm确认为RUNNING，7153041–44等待Resources，CPU7153045等待成功依赖。未报告部分成功率；当前完整结果为空。真实策略失败保留，无盲目重试。所有新权重/资产复用Shared，额外录像/记录预留2GB，整个共享目录不超过400GB。

唯一主要比较变量是CSA当前RGB/任务文本空间注意力目标取代uniform目标；原Theia点监督、动作/视频目标、架构、C0、冻结范围、20k预算和学习率一致。教师训练成本不同如实记录。匹配uniform历史clean20/20、OOD65/120是比较基准；不与失败32-token系统混作单loss对照。

[预锁协议](evaluation_plan.json) · [实际部署](deployment_verified.json) · [作业](jobs.json)。
