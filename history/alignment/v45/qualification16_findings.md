# 两组16步及独立恢复核验均已完成

zero为原均匀Theia监督控制（λ=0.1），motion只替换外部相机的空间权重；两组各独立从同C0开始。两个GPU作业各591秒COMPLETED0:0，两个独立CPU审计各117秒COMPLETED0:0。

340个trainable张量、optimizer/RNG/下一更新逐项核验，原生4步8层路由/8×7动作重复一致。禁止teacher.targets与loss_weights回调后仍执行推理，未来RGB/权重图不进入动作输入。原均匀控制精确复现旧Theia前16条更新。

加权对齐梯度确实进入H17，首步action对H17梯度8.17494e-5、motion加权对齐梯度1.29891e-6；zero对齐梯度1.07896e-6。梯度不是OOD改善证据。空间权重生成未消耗RNG，腕部保持1；静止目标可能被欠强调，因此仍保留0.5均匀成分。

两组512四窗口资格的依赖门槛已通过，继续独立C0拟合；20k全数据主训练尚未准入。没有新策略rollout或成功率。GPU资格成本合计1182秒（0.3283GPU小时），含加载/验证，CPU检查另计；20案例mask检查用CPU，不算GPU成本。

[不可改写的控制证明](zero_smoke16_verified.json) · [motion证明](motion_smoke16_verified.json) · [全部mask审阅](mask_review.md) · [真实作业](jobs.json)。
