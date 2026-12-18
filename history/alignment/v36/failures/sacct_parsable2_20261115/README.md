# 已修复：Slurm完成状态的末尾分隔符假设

本地CPU端点核验在读取实际COMPLETED作业7072557时断言失败。随后发现旧冻结提交器的remaining阶段也使用了同一假设：要求三字段sacct -P输出末尾还有竖线。真实输出没有末尾分隔符，原始文本与最小复现保存在reproduction.json。

这是我写的调度解析错误，不是模型恢复失败，也不是对齐方法问题。修复前新增评测尚未提交，0条rollout受影响，两个训练模型均实际完成且其恢复/推理检查通过。旧冻结源码和协议复制保存，未原地覆盖。

只取消了本项目的CPU执行器7073872，GPU训练未中断，其他项目作业未修改。新submit_evaluation_adapter按精确主作业ID分字段判断COMPLETED与0:0，拒绝仅子步骤完成、错误ID、非零退出、缺失或重复主记录。四项回归检查通过，其中正例使用本次实际Slurm输出。

continuation_adapter复用原控制器与提交函数，独立校验适配层哈希；只替换该状态解析。CPU作业7076750已实际启动并成功经过共同审阅、checkpoint/案例锁定、首个基线分片提交。模型/训练/原生动作协议/案例/检查点选择和原冻结协议哈希不变。修复不是方法贡献。

新执行入口是python -m v36.continuation_adapter；当前执行器仍存活，不应再次启动同一执行器或重复提交。查看alignment/v36/continuation_status.json和dispatch_adapter_execution.json即可继续观察，遇到终态错误后先核对真实Slurm状态与已有收据。

[真实复现](reproduction.json) · [旧CPU停止意图](stop_intent.json) · [独立适配层计划](../../dispatch_adapter_plan.json) · [实际执行证据](../../dispatch_adapter_execution.json)
