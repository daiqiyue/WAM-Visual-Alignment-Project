更新：GPU7115020 COMPLETED0:0/549s，16真实更新与保存恢复/原生采样通过；独立CPU7115021尚待terminal proof，不将主训练算已完成。新快照的Shared资产副本均校验后转为原资产链接，回收personal1.744GB；原模型/代码/结果不改。[成本和范围](GPU_qualification_review.json)。

---

# CSA空间监督：真实16次更新与恢复资格

前置只读GPU7114895和独立CPU7114896已完成：40CPU/GPU标签、16实际训练梯度、20验证读出、原生无教师采样通过。原489秒batch维错误和CPU回归均保留。

本目录独立从C0运行16次真实更新，不继承v56训练参数，也不训练四窗口512次。保留原warm动作DiT、8路reader、video LoRA、Theia点对齐(action/video FM + .1 point)，只把同mask/同系数0.00032764076018989034的uniform空间目标换成当前clean RGB及指令生成的CSA目标。340trainable张量不变。CSA冻结、不入runtime.model；只用于loss。推理移除Theia、CSA及loss projector后比较原生4步动作采样。

目标是验证全参数/optimizer/RNG/下一更新完全恢复、真实梯度和label-free采样，不用16步验证loss判断模型好坏。GPU7115020、afterok独立CPU7115021已提交；训练完成须看qualification_verified.json及sacct，不将排队等同完成。

Shared另预留2GB覆盖本候选资格、四段5k主训练、最多140视频及atomic保存峰值；包含所有固定在途的条件总预测395.662GB <400GB。不是实测峰值保证，保存前继续全目录扫描。当前主训练尚未准入。

[冻结身份](plan.json) · [作业](jobs.json) · [唯一方法改动](update.py) · [全状态恢复实现](train.py) · [前置实际只读证明](../v63/execution_batchdim_v2/probe_verified.json)
