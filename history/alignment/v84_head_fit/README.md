# 最新：非零恢复通过，16步拟合未改善；512拟合未启动

2026-11-18T21:07:29.851091+00:00。GPU7161932/CPU7161933均通过，16保留更新+2次恢复重放，checkpoint已保存Shared。固定验证FM0.582542→0.779579；六组512仍notrun，先运行v85零更新模块拆分。

[实际结论与checkpoint](qualification_review/findings.md) · [逐窗口配对](qualification_review/paired_offline_windows.csv)。

# Clean动作头训练能力与非零优化器恢复诊断

UTC 2026-11-18T20:49:20.040185+00:00。上轮v83实际GPU/CPU的零更新接口、梯度与保存恢复检查已通过。本轮补缺少的真实更新证据，不续训旧失败分支，不启动新的大规模对齐实验。

## 预先固定的范围

- 训练只读clean LIBERO-10：固定20窗口/20episodes，10任务各2个episodes；验证20窗口/10独立episodes，各任务首个合格验证episode的25%/75%窗口，规则不依赖成绩。
- 原生784与learned32两接口；保留native action DiT、视频future-noise位置、相同噪声/时间/位置/归一化/动作协议。
- 动作范围明确区分reference_lora（475,136 action参数）、reference_full与random_full（163,548,680 action参数）。所有条件独立C0；random full种子82200。除action范围/初始化外，不改变各接口的非action优化器设置。
- learned32 state/supervision lr1e-4，video/action lr1e-5；native784 bridge/video/action lr1e-5；AdamW betas(.9,.95),wd1e-8,clip1。原action FM与video FM均保留，不加教师、对齐loss、Plus增强或创新量加权。

## 当前实际阶段

1. CPU7161924：学习率分组、实际dataset窗口和tiny CPU非零AdamW恢复检查。GPU仅afterok启动。
2. GPU7161932：learned32/reference_full，16次真实更新，保存含非零optimizer的Shared checkpoint；执行一次第17步、完全重建Runtime和优化器、从16恢复并重放第17步，要求全部trainables/optimizer/RNG/损失逐位一致。再恢复16端点。实际step调用18，保留16；重放2次不能当独立训练数据。
3. 独立CPU7161933：检查保存的checkpoint参数、非零moment和step、已执行记录及恢复结果。未运行不算完成。
4. 512步的小样本拟合暂为planned：两接口×三范围6条件，固定0/16/64/128/256/512点离线检查。只有GPU/CPU qualification通过并实际查看证据后，才写pilot_admission.json并提交；没有后台自动扩训练。

本轮小样本诊断不能当全部308训练episodes覆盖，不能据此宣称OOD收益；本轮不新增rollout，不用已暴露v3final选择参数或checkpoint。

## Checkpoint与空间

完整非零optimizer checkpoint永久保留在Shared。若进入6组终止性诊断，末端精确权重/RNG checkpoint不存optimizer moment，明确标记可评测但不能原样恢复训练；正式新训练不会从这些小样本端点开始。不会将BF16压缩权重或moment冒充精确恢复。

课程Shared上限400,000,000,000 bytes；先核验并为qualification+所有终止权重预留6.5GB增长量，失败记录与旧模型保留。没有GPU-hour人为预算；本轮16/512是诊断范围，Slurm壁钟按当前coe-ice权限申请。

[锁定计划](plan.json) · [实际提交回执](qualification_execution.json) · [代码](core.py) · [保存恢复](checkpoint.py)。最终qualification完成由qualification_completed.json记录，pilot实际完成由各条件GPU回执和独立汇总记录；排队不算完成。
