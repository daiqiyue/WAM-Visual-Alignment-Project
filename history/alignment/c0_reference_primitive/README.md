# 固定参数参考前向：仅CPU原语已验证

CPU7285875实际COMPLETED0:0/120秒，在项目原环境Torch2.7.1+cu128运行。小网络包含LoRA、bridge、dropout、可变buffer，以及绕过根forward的runtime别名；不是Cosmos，也没有加载V-JEPA2或LIBERO数据。3次小网络SGD更新，0策略更新/GPU调用/rollout/Shared写入。

实际通过八项检查：独立初始副本输出逐值一致；学生更新后参考保持初始权重；参数对象和学生buffer不受参考调用影响；已有梯度保持；零权重时主梯度及SGD更新一致；Python/NumPy/Torch CPU RNG保持；异常路径恢复；runtime别名访问与模型属性访问一致。原运行source与提交前SHA按同一绝对路径独立核对。

实现只缓存初始可训练FP32参数及buffer，在functional_call内传临时副本，共享未改变的冻结base。所有未缓存base权重必须保持固定。参考不注册到策略模型，不改变推理接口。这遵循[项目实际PyTorch2.7.1的官方API源码](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/_functorch/functional_call.py)；需注意参数/buffer原位操作与别名语义。

**未运行**：真实Cosmos GPU等价、CUDA RNG、实际动作输入/输出、非张量cache/私有generator、完整AdamW冷恢复和下一更新、额外显存/时间、新策略训练及闭环。CPU通过不替代这些门槛。

当前只准备参考前向原语，未固定新训练配置或启动新GPU实验。原nativeKV140条及完整结果报告须先完成；之后真实模型资格和400GB全共享上限仍是准入条件。不恢复历史hold、增强或旧正式评测。

[实际CPU检查](CPU_7285875/summary.json) · [独立Slurm/来源核验](independently_verified.json) · [源代码](reference.py)。

容量只读CPU7286215已实际完成111秒。观测全Shared398,327,228,928B；再加假设新1GB总资产和其他512MB预留，预计399,839,228,928B<400GB。只是观测与可行性计算，没有实际预留、训练或GPU准入；之后保存仍须实时持锁复核。原始statvfs的文件系统可用量不当作项目quota。[实际容量回执](capacity_CPU_7286215/summary.json)。

[下一项GPU实现范围（尚未运行）](NEXT_GPU_SCOPE.md)。
