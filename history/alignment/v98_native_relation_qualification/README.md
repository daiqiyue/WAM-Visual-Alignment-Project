## 当前：三组资格及独立CPU核验全部完成

三臂均16保留更新/18实际step调用，FP32参数、AdamW/RNG及下一更新精确恢复，去教师实际动作一致，共同C0精确。没有新闭环结果。v99 CPU7168690正在准备全数据5000单因素对照与旧baseline精确复用，主训练尚未提交。[实际结果](findings.md)。

# v98：原生784接口的三组新关系目标资格

前置v97已完成真实GPU40窗口、20窗特征梯度、两个videoLoRA梯度与动作不变检查，独立CPU通过。实测发现重复学生当前比原生未来更接近目标，因此必须加入current-relation对照，不能把空间复制称作预测收益。

三组均从同C0/seed0、原生784及八个原多层残差开始，无新动作头或预测state参数。保留原动作DiT/QVLoRA、videoLoRA、动作/视频FM、归一化、原位置、4次噪声训练与4步采样/8动作重规划。实际可训练参数统一AdamW LR1e-5、betas(.9,.95)、wd1e-8、clip1。

none不加视觉loss。current令学生current↔future关系拟合教师current↔current；future令同一个学生关系拟合教师current↔near[2,4,6,8]。教师均为已下载冻结V-JEPA2，现有四帧clip和train-only统计。所有真实未来只在loss侧；没有Plus训练、图像扰动增强、action-attention bias或W。辅助权重统一采用v97固定20训练窗H17梯度比5%的中位数0.00761440098，非OOD选值，也不保证所有参数/步的梯度比例固定。

当前仅资格：每组16保留更新，另两次第17步精确恢复探针，回滚至16。完整FP32参数/AdamW/RNG无损gzip保存，真实load后下一更新的参数/优化器/RNG/loss必须一致；移除教师后的实际物理动作必须一致。独立CPU检查3臂共同初始hash、源码、checkpoint和真实optimizer计数。资格数据不是完整训练覆盖/收敛，恢复探针曝光与16保留更新分别记账。

CPU7168605先重新扫描全Shared并预留900MB，再准入GPU数组7168606（0/1/2对应none/current/future），每项H100/45min；独立CPU7168607 afterok数组。当前仍pending/running，以实际Slurm/回执为准。没有自动主训练或闭环评测；没有给旧失败32模型追加步数。

旧结果、正式协议/哈希不改写。代码和小日志在personal，checkpoint在Shared独立v98目录，课程Shared上限400GB。

[计划](plan.json) · [实际提交回执](jobs.json) · [前置真实结果](../v97_temporal_correspondence/findings.md) · [完整Runtime和训练实现](runtime.py) · [独立完成回执](completed.json)。不存在的完成回执表示尚未完成。
