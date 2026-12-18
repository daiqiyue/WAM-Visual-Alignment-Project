# 新只读诊断的失败范围与修订

原5000训练、原验证、80条新开发rollout和所有checkpoint均不受影响。两次错误发生在后来新写的诊断入口，没有模型更新。

1. GPU6906839，FAILED，271 GPU秒：诊断把20个固定窗口误映射为连续全局索引0–19。原生验证数据集仍包含71个episode，而固定20窗口对应10个episode，正确索引为 `[0,1,14,15,28,29,40,41,56,57,72,73,84,85,94,95,112,113,126,127]`。错误在index2请求未缓存的episode125:frame60时抛出KeyError。原训练循环独立计算并正确使用稀疏索引；不是原训练窗口错误。
2. CPU6907021，FAILED，15 CPU秒、0 GPU秒：新CPU实读预检调用系统Python，导入torch失败。依赖GPU6907022和后审6907023在pending状态取消、没有启动。旧代码和日志完整保留。
3. revision2只把CPU预检解释器改为现有 `phase1/envs/models/bin/python`，不新建或覆盖环境，不改指标。CPU6907159实际读取全部20原生窗口及20增强缓存、核对源RGB/proprio/instruction和增强像素哈希，COMPLETED122秒并通过。其后GPU6907160才获准读取已有C0/5000状态。

CPU最小复现（需项目已有环境、无CUDA）：在 `v16.data.Windows("validation")` 上比较 `data.spec(2)` 与 `data.spec(14)`；连续index2属于另一个未缓存episode，原固定第二任务窗口应使用14/15。不能只改名字却继续使用错误index种子：特征900+i、增强1900000+i必须保留原全局i。

源计划各自冻结：原失败 `feature_drift/plan.json`、环境失败 `feature_drift_revision1/plan.json`、当前 `feature_drift_revision2/plan.json`。不就地覆盖，不把诊断修订算作新方法贡献。失败271 GPU秒进入独立成本补充，不从预算或结果中消失。
