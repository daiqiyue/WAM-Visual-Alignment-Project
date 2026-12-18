最新实际补测：旧Aug GPU6917349/664秒与CPU6917350/28秒完成并终审，142窗口/71episode，原20的313项标量精确复现。[报告](/path/to/Conv_AI/alignment/v21/validation71/old_aug142_completed_findings.md)。旧Memory142复用，新两组仍待完整训练。下方提交时状态保留为历史。

# v21 保留71episode的固定端点验证

协议 `cf55005bbfc5d26caf164cb3359e245ab28f74f6bda0f8554f6605485a460f46`，743 个固定来源。CPU6917288实际COMPLETED51秒并通过；从已终审的v20缓存复用全部142窗口，不重新render、不下载、不加入训练。

新补测三个固定seed0/5,000端点：原v16 Aug、新v21 Aug、新v21 Memory。原v16 Memory的142结果及其实际CPU6914249终审直接复用。旧Aug GPU6917349/CPU6917350已提交；新两组由CPU6917293在真实full5000终审后调度。排队不是完成。

保留原20 sparse索引、噪声和图像；所有原20窗口已有字段及均值必须逐项精确复现，才能接纳142统计。复用原验证函数，只适配checkpoint构建/恢复与common-C0诊断范围；不改loss、噪声、teacher读出或动作协议。

固定10个指标：四种条件动作FM、视频FM、own-clean optical memory误差，以及四种条件common-C0 memory误差。最后四项仅为只读表示诊断，实际Memory训练仍是moving detached clean；无对齐组权重0。四个端点给142-window micro与10 dataset-task等权macro，并保留窗口/episode/task配对差异。

原20学习曲线与142端点表分开，不填补未测点，不靠端点选checkpoint。dataset任务编号与闭环policy编号不同，沿用已核验映射。所有离线loss/相似度都不能冒充OOD控制收益。

三次新GPU只读验证单独记账；旧数据、旧Memory142不重计。代码/小日志personal，所有原始大资产与checkpoint仍在团队共享盘。当前状态：[conditional_jobs.json](/path/to/Conv_AI/alignment/v21/validation71/conditional_jobs.json)。
