# Theia-H17：已完成原生GPU正确性与成本验证

本轮只把辅助Theia监督的输入从H8移到H17；保持v7未增强训练配方、相同冻结教师/投影器、loss权重0.1、学习率1e-5、rank8动作与视频LoRA、八层残差读取器和数据划分。H17本来就是每个动作memory的基础。H8也已经经残差读取与上游网络影响动作，因此这不是“修复旧特征完全没接入”的实验。发布C0见过libero_all；后训练仅LIBERO-10。

## 实际完成

smoke6866335，COMPLETED/0:0，602分配GPU秒。两个独立C0初始化分别更新16次；没有环境rollout。

- 旧H8的前16次，与已完成v7训练的sample、task/episode、action/alignment/video loss、梯度norm和权重全部精确相同。
- 两组固定窗口的初始8个动作memory都等于H17，原生4步采样动作最大差异0；初始动作/bridge哈希与旧v7一致。
- 真实冻结Theia输出不带梯度，只进入loss；改变teacher目标不会改变动作memory。未来mask关闭时对应392个future tokens的loss梯度严格为0。输入接口仍只接收当前观察、seed和可选层索引。
- 首窗口teacher-only梯度实际到达H8的video LoRA blocks0–8、H17的0–17；不是只训练被丢弃的projector。这里的“0–17”是该探针的梯度范围，不是后续动作训练冻结其余层。
- 两组checkpoint的相同下一次更新，全部训练参数最大差异0；所有采样/动作/辅助/视频loss与梯度norm相同。实际4步推理8×7动作、32次深度路由及相同seed重复通过。
- 去除诊断后的训练更新AST与原v6完全一致；只更换原诊断中冻结参数选择和测量的对齐层。85个复用/新源文件哈希锁定，完整源码快照已保留。

H17首窗口weighted teacher梯度norm1.0789554e-6，action梯度在同一H17为8.1749378e-5，比例约1.32%。这是一个初始窗口、一个张量位置的局部量，不代表整体参数梯度平衡、后期贡献或控制效果。不同层的梯度norm不直接排名。

## 成本与下一步执行

H8/H17更新中位数1.0117/1.0235秒；smoke中暂存、import及清理共361.5秒（整作业减去两组件运行时间），全部计入602秒，没有拿纯优化器秒冒充总成本。
保守2000训练估计3877.9秒，固定40例评测估计2945.3秒；当前上限7200/3600秒，连同已用602秒低于18000秒cohort上限。估计不是实际费用，旧v8/v9费用不清零。

预算与正确性通过后，6866481已开始独立H17总2000步，验证0/1000/2000，保留1000/2000权重；不继承smoke参数，不按rollout成绩选checkpoint。CPU gate6866515在其终态后检查，只有通过才提交锁定的10 clean+30旧开发Plus案例。匹配参考复用v7的无对齐与Theia-H8，各2000步；v9增强对照不能冒充匹配参考。

## 尚未证明

新2000训练尚未完成；新40条评测尚未运行，因此H17 clean/OOD均为空。局部梯度和16步loss不能证明鲁棒性收益。保留S-VAM及旧Theia当前配方不扩训的决定，不启动新三seed正式/预留案例，不改写v3/v4/v5/v7/v8/v9结论。目标OOD明显提升且接近保留的clean仍未达到。

证据入口：evidence/pilot_admission.json、outputs/H8_replay16_attempt0/warm_theia/seed0/H8_prefix_replay.json、两组teacher_gradient_probe.json及status.json。所有新模型、动作npy在团队共享区，个人目录通过原路径symlink访问；旧数据不删除或公开。
