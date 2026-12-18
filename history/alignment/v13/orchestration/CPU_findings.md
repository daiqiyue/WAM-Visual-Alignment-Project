# v13 CPU流程核验已完成；新GPU实验未运行

实际CPU作业6871975已COMPLETED/0:0，4分配秒、0GPU秒。它重读旧v12全部60条真实metadata/reset/action trace/动作数组/起点输入，复现30组配对及原8/10、10/20和10/10、11/20成绩。这是旧结果在新报告路径的重演，不是v13模型结果，也不是60条新rollout。

六种临时、明确标记的错误副本均被正确拒绝：counter、缓存条数、重置RNG、chunk动作seed、初始物理状态、首输入。临时副本只在本任务的/tmp内创建并清理，原记录不改写。实际提交入口在预算未授权时已于Torch与sbatch之前拒绝；141个冻结训练/评测/报告源码哈希匹配。

新流程分开核验Slurm终态与完整结果。仅COMPLETED或TIMEOUT且全部训练更新、权重/优化器有限、所有loss恢复一致、实际采样重复一致、source快照、固定验证身份和完整rollout均通过时，才能进入下一阶段。部分/缺失案例不冒充策略失败或完整成功率。不会因为观测超时重启已有作业；每阶段单个GPU提交句柄保留，失败成本计入新的7200秒上限。

本轮只有一个改动：readout辅助系数0.1→0.00015734272222998343，依据首样本H17梯度而非成功率确定。C0、teacher/目标来源、模型层、动作头、LoRA、增强、LR、训练划分与种子不变。初始梯度范数匹配不等于方向、直接action梯度或全程强度相同；该消融不能单独建立层位的因果解释。

新模型固定1000步，独立C0，不承接旧训练或smoke。验证0/500/1000，终点在运行前固定。只新增同30例旧开发rollout，并复用已完成的两组1000步参考（60条），不重复旧参考或v3正式、不访问预留评测。未来90行合并表必须区分30新+60复用；60组比较只有30个新的独立起点。

可执行流程（均从项目根目录，当前GPU入口会因未授权拒绝）：

1. 收到用户明确新增预算答复后，记录与原training plan哈希绑定的授权；不把自动goal续行或等待时间当作授权。
2. `PYTHONPATH=alignment python -m v13.orchestration.submit --phase smoke`：600秒上限、16更新、独立C0，自动依赖CPU artifact/成本准入。
3. 只有真实smoke准入通过后，`PYTHONPATH=alignment python -m v13.orchestration.submit --phase full`：3300秒上限、1000步、再次独立C0，前16更新精确复现该新smoke，并核查全部next-update loss恢复。
4. 只有真实full CPU核验通过后，`PYTHONPATH=alignment python -m v13.orchestration.submit --phase evaluation`：2400秒上限、新模型30例，自动依赖CPU逐例配对与统计。保留900秒总体失败/调度余量，所有实际费用记账。

当前新GPU smoke、full1000、30例评测均NOT RUN；无新loss、无新成功率、无排队GPU。新增2GPU小时答复待定，原cohort实际17944秒不重置，也不把新cohort费用称作整个项目费用。当前最好证据仍不足以说明OOD接近clean。

证据入口：evidence/CPU_reference_rehearsal.json、evidence/unapproved_submission_rejected.json、evidence/pipeline_plan.json。没有人类审阅声明。
