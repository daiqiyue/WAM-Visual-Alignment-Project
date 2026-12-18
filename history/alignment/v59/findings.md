# 几何位置目标的只读GPU检查已完成

GPU7110992实际COMPLETED0:0，370分配秒（0.1028GPU小时），含156秒C0 staging；无optimizer更新/rollout。所有训练参数指纹不变。16个clean训练窗口上，观察真实Q/K/V后原生动作loss与RNG逐项相同；重建native context最大相对RMS0.007935（FP32与BF16近似比较，不是attention逐元素同一）。目标梯度实际到达动作读取的H17、视频LoRA和action/readers；移除capture、teacher、projector后的原生4Euler8×7动作重复精确。

仅clean16窗口按预定组中位数规则得到λ=0.00021384427546209826。加权梯度/原生action+video梯度比的实际中位数：video 0.026774，action/readers 0.103495，并非每样本精确10%。20验证窗口来自独立10个episodes/全部10任务，各2窗，仅只读、均符合几何mask，未拟合系数。144个旧Theia payload读取核对、新编码/磁盘特征写入0。

候选保留Theia视觉监督，额外使用clean未来末端XYZ与官方clean相机标定；这是几何/运动学读取对齐，不是物体mask或单纯视觉教师替换，也不使用Plus状态。60例未来/当前末端位移平均4.009px=0.219patch，全部小于一patch。因此uniform对照只能检验空间关注的价值，不能单独证明未来预测或anticipation。

据此只准入新v60的独立C0点监督/同mask uniform/kinematic三组16训练恢复和512小样本资格；不自动准入主20k或闭环。原v56固定20k与全部旧结果保留，不串接已训练参数。

[全部16梯度/20读出/精确测试](probe_completed.json) · [位移限制](../v58/future_current_displacement.json) · [真实训练资格](../v60/README.md)。
