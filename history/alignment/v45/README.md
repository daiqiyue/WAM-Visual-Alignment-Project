# v45 当前：20k clean-only motion-weighted Theia已准入

全部资格和真实Policy/IPC部署检查已完成，实际512曲线已查看。这个候选能拟合，但验证指标未优于均匀Theia，尚无OOD收益。按预锁规则准入一次20k全数据试验，独立C0起步，首段GPU7092960已RUNNING，主训练/新闭环尚未完成。

仅改外部相机teacher patch loss权重，保留0.5均匀成分；不作RGB增强，腕部均匀。沿用warm C0 nativebase/动作LoRA、video LoRA、八层残差读取、Theia H17、LR和动作协议。它有自己的匹配warm控制，不与v37/v38/v39随机全head/P结构混作因果对照。

[准入依据和全部不利指标](admission_findings.md) · [状态](STATUS.md) · [固定训练/闭环协议](main_protocol.md) · [主作业](main_jobs.json) · [执行器](main_controller_status.json)。

以下为最初候选的CPU检查记录（保留）。

---

# v45：clean训练画面的运动权重检查

这是尚未准入训练的新候选检查，不是已实现有效的新方法。只运行CPU，固定原训练sampler前20窗（每任务2窗），读取既有Theia教师缓存和clean RGB。新PNG在共享assets，0GPU/0策略更新/0rollout，不使用任何Plus图像。

假设：在原绝对Theia对齐上增加空间关注，可能比直接回归微小未来变化量更有用。拟仅修改外部相机的patch权重；腕部相机运动会产生大范围背景变化，因此保持其原均匀监督。教师/层/动作head/LR/归一化/动作协议不变，不继承v44四窗口权重。

先检查全部20个固定外部相机案例的RGB+2变化图是否实际强调机器人/操作物体；不得把权重图直接当GT目标mask或鲁棒性证据。没有自动训练资格。原v44失败及v37/v38/v39/v42正在运行的匹配路线保留。

[预锁检查](qualification_plan.json)；完成后图表链接为mask_qualification。
