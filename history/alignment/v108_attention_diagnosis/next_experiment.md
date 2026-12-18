# 已准备但尚未获解除暂停的下一项匹配实验

这不是继续训练失败32-token模型。独立目录为alignment/v107_action_key_main；实际CPU/GPU资格已在v104–v106完成。当前TRAINING_HOLD.json active，CPU准备入口、主训练入口和GPU staging之前都会拒绝运行。未提交该主实验，不将自动goal续轮当作解除用户暂停。

候选三组：无辅助loss、V-JEPA2当前关系对齐、V-JEPA2近未来关系对齐。保留原生784时空memory、原动作DiT/QV LoRA、video LoRA及8个残差读取器。辅助loss对齐同一次action FM前向中8个实际冻结to_k输出的关系；真实未来只在teacher loss，推理不运行teacher。不新增actor预测头，不改教师、动作架构、LR或采样，不加Plus训练图像/扰动增强/动作创新量加权。

各组独立从相同C0开始。已完成各自16更新资格可严格恢复，计入每组总20000，新增各19984；不混用其他方法或旧raw-H17/32权重。固定seed0、全部308clean LIBERO10训练episodes，71validation episodes隔离；记录实际不同窗口覆盖和不同阶段。发布C0见过libero_all的事实保留。

AdamW LR1e-5、alignment lambda0.0028814234069235284与资格一致。每组相同总预算。固定完整142验证在0/2500/5000/10000/15000/20000，另有同20窗短验证；按四个完整里程碑的clean validation动作FM最低选择checkpoint，平局选更早，不用OOD挑点。保留5k/10k/15k/20k完整FP32 AdamW/RNG checkpoint。正常资源中断有临近walltime完整恢复点，必须审计旧job已terminal才恢复，不因观察超时重启。

候选资源：单H100/8CPU/96GB/10h，每组三组请求1800 GPU运行分钟，符合当前1920的QoS和16h分区上限；由Slurm调度，不修改别的项目作业。吞吐约1.16/1.40/1.41秒/更新只来自16步资格，不保证10h总时限。完整新checkpoint、guard、日志和未来eval预留共3.503GB；恢复训练前重新核实Shared≤400GB。

先完成三组主训练及恢复核验，再锁定并执行clean控制检查；通过后才准入原有已暴露LIBERO10/Long视觉开发子集，不冒称完整Plus/未见测试。不启动新三seed正式实验，不自动将20k延到更多步。新方法效果当前unknown。
