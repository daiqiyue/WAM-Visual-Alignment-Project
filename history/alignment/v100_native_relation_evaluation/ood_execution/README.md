# 原定OOD开发案例的执行映射

CPU7169355已COMPLETED0:0，用时7秒；18个分片、三模型各120例的覆盖与原锁定protocol精确相同，无clean混入。新索引越界拒绝、shell语法通过，真实OOD_admission缺失时拒绝启动。0 GPU提交、0 rollout、0新训练更新。第一次CPU提交连接失败，无jobID；实际确认没有同名作业后重试，全部日志保留。

本目录只增加执行映射，原v99/v100模型、规范、evaluator及其源码hash均不变。采用原native784、原动作协议/strict初态检查/跨进程预算lease，每job20例，计划最多4并发H100、2小时/分片。模型固定5000，不用OOD选择checkpoint，不增加案例。共享空间仍400GB，全部旧结果保留。

只有三模型真正5000完成、60clean实际GPU和独立CPU通过，并经AI审阅后才可创建准入。准入需绑定clean summary哈希及本执行计划哈希，且不是人类审阅。当前未具备准入，未提交OOD数组。

[CPU实际回执](CPU_completed.json) · [固定18分片](plan.json) · [CPU作业与失败记录](jobs.json)。
