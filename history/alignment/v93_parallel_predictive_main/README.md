## 2026-11-19T03:34:27.349425+00:00 三组固定5000训练及独立CPU核验完成；clean评测作业已启动

三组共15000保留更新，均308clean训练episodes/4877不同窗口，共同初始化一致，最终完整FP32 optimizer/RNG checkpoint及GPU读回通过。GPU7164001/7164002/7164003均COMPLETED0:0；独立CPU7164004完成六checkpoint压缩/解压SHA、来源与覆盖验证。完整142窗口/71独立验证episodes动作FM初始0.004338924，最终none0.004306004/current0.004289339/future0.004304935；尚无新控制收益。训练合计7.3922 H100分配小时，含加载/验证/IO/扫描/保存，不是纯更新耗时。CPU7166032实际完成三张PNG/PDF学习图，已查看，原始标量与实际点保留。

容量CPU7164498已通过：Shared 397,051,189,248B，加评测/日志预留2.15GB仍低于400GB。clean GPU7164499/7164500/7164501已在原H100节点启动，当前staging/startup；实际5000部署/renderer/IPC仍待回执，0新增已计分rollout。汇总CPU7164746等待。OOD未提交，先审阅clean；未追加训练或重跑旧结果，整体OOD接近clean目标尚未达到。[训练、曲线与限制](/path/to/Conv_AI/alignment/v94_parallel_predictive_evaluation/learning_all5000/findings.md) · [独立CPU主回执](/path/to/Conv_AI/alignment/v93_parallel_predictive_main/completed.json)。

# 新三臂全clean数据5000实验：已开始启动

UTC 2026-11-19T00:34:47.113162+00:00。CPU7163930已COMPLETED0:0/316秒：全部308训练/71独立验证episodes隔离、确定性5000索引覆盖预测4877窗口/各任务500次；Shared实际395,574,480,384B，加训练+评测+日志3.95GB保守预留后399,524,480,384B<400GB。

新GPU none7164001/current7164002/future7164003均由Slurm确认RUNNING，分配H100算术均通过；CPU7164004 afterok等待。运行中不等于已更新5000，更不等于已评测；实际步数看*_status.json，源模型/数据/C0及所有旧结果不改。没有继续旧失败32或旧v72模型的步数。

## 共同实验设置

- 三臂都重新从发布C0开始，参数初始SHA必须与已完成资格一致；前16步逐条原目标值与全部参数/AdamW/RNG必须精确重现，再在新Runtime实际加载16checkpoint证明冷恢复。
- 原native784输入保留，原pretrained action DiT主体冻结、原action/videoQ/VLoRA与8reader可训，新增预测器及独立action读取通道可训。不是scratch/full actionhead。
- none不加视觉监督；current用真实当前教师字段作为匹配控制；future沿用两future组near[2,4,6,8]/far[10,12,14,16]的绝对与delta监督。教师同为冻结V-JEPA2，仅loss；三臂相同policy结构、更新预算、valid mask和sample顺序。没有创新量W或数据增强，不读取Plus训练图像。
- 原模块LR1e-5，新模块1e-4，lambda固定0.1，AdamW(.9,.95)/clip1/batch1/4FM噪声重复，继承资格原动作/视频目标。四个噪声重复不是四个独立示范。
- clean验证full142/71episodes在0/1000/5000；中间固定short20/10episodes，明确分开曲线。保存共同真实未来读出、重复当前教师/零变化/零state head参照；none头未监督、current第二头目标是current，不能将不同目标MSE直接当整体信息量排名。
- 1000只保存全trainable推理/分析权重，**不含AdamW，不能当训练续点**。5000保留完整FP32AdamW/RNG。新文件gzip无损（实测约7%节省，不依赖该比例过容量门槛），有真实读回/参数/动作检查；5000另需optimizer/RNG一致。
- 中断不会自动从1000重置optimizer伪续训；资格16精确状态和源码仍保留，恢复方案须单独记录。既定cleanFM10倍退化/非有限值门槛停止异常运行，不能以增加步数掩盖。

## 预算与固定评测

运行时基于资格中位update实测约0.979/1.617/1.240秒估计；每臂请求4h Slurm wall，三个请求共720GPUrun分钟低于1920QoS限制。这是资源预约估计，不是GPU小时费用上限；最终GPU-hours由sacct实测。

本轮全部新checkpoint按未压缩上界3×150MB分析点+3×450MB最终点=1.8GB，另固定未来视频/metadata2.1GB和日志50MB，合计3.95GB。旧文件不删、不重写，不改变tensor/optimizer精度、不额外冻结视频主干。实际保存前再次检查硬cap400GB，不使用旧20GB软预留规则。

评测预先锁定step5000，每模型旧20clean+120Plus视觉开发案例、三类各40，cases和hash已在evaluation_protocol.json锁定。没有新rollout提交或成功率。一个seed的已暴露LIBERO10/Long子集，不是完整Plus或未见final；不把v3formal3278混入新结果，也不按新OOD挑checkpoint。

C0发布前见过libero_all；本轮后训练仅cleanLIBERO10，308训练/71验证独立。全目标OOD接近clean尚无证据完成。

[固定科学计划](plan.json) · [实际作业](jobs.json) · [CPU准入](CPU_admission_completed.json) · [固定评测清单](evaluation_protocol.json) · [已完成真实资格](../v91_parallel_predictive_qualification/findings.md)。
