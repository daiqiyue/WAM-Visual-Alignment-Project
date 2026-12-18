# 原生动作注意力只读检查

读取真实Q/K/V与SDPA输出，核对重算context、T0外部196格索引及state-prefix后的offset2动作query。保留实际原生前向/RNG，检查目标KL能到达实际H17、video LoRA、动作与reader。仅16个clean训练窗口校准梯度权重，20个heldout窗口只读，不使用OOD选系数。

没有构造优化器，没有策略更新或新rollout。GPU作业见jobs.json；probe_completed.json产生且Slurm成功后才算通过。任何新训练仍未准入。

原warm memory为H17 base加各层残差reader，最后cross route为H17+H27 residual；不是H27单层。教师只在loss侧，不是actor输入。探针结束移除hook/teacher/projector，再检查原生4步采样与重置。
