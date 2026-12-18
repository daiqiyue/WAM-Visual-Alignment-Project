# 动作输出一致性接口审计

审计对象是当前实际执行的v21 uniform Memory训练，不重做已经通过的native未来token、归一化、时间精度与位置协议审计。

- `v16.objective.update`在干净和扰动动作FM前均调用相同`set_action_noise(index + seed*1000000)`；`v12.readout.same_action_noise`逐元素核对action encoder实际收到的noisy action与离散时间，不只比较seed。
- 两路视频前向都使用`100000 + noise`。当前RGB可不同；其余future Gaussian slots相同，已有GPU检查继续保留。
- 官方`ActionDiT.forward`使用相同真实动作监督，抽样noise和时间，预测`velocity = noise - actions`。`action_decoder`输出包括一个state和八个动作位置，官方loss只取末八个动作。
- 新hook只观察该decoder输出末八个位置，并从native实际forward取得重复后的mask。它不替换输出、不调用额外前向、不抽随机数，退出时撤销hook。
- 新项在FP32中计算`sum(mask * (v_aug - stopgrad(v_clean))²) / sum(mask)`，不使用相对MSE归一化；它与native action FM是同一速度单位。mask覆盖有效的动作维度与时刻，padding不参与。
- 教师是当前训练模型本步的干净分支，不是冻结教师。干净预测在backward前detach；目标会随训练改变。保留干净／扰动真实动作FM和原视频FM，不能把一致性下降等同于控制收益。
- 训练仍以真实未来动作产生原生监督FM样本，正如未改动的基线；没有真实未来图像、未来环境状态或未来动作进入执行路径。推理仍只使用当前观察、未来噪声和原action sampler。

新增损失应直接产生native action LoRA梯度，也通过实际读取路径更新video LoRA与readers。三组非零梯度必须由真实GPU smoke验证，不能只根据连接图推断。原Memory辅助项的直接action LoRA梯度为零是已核实的设计，并非遗漏训练。

CPU数学和hook透明性已在6933541完成（102秒），证据见CPU_qualification.json，计划SHA为c6b79ee073172242814167ef8b61d1a9e694f6e0adc334d7147b8f317ba4ee61。GPU6933595已完成517秒，CPU6933596已完成17秒并通过终审：两段各16步、完整参数／优化器／RNG的下一次更新精确恢复、lambda0基线精确回归和native动作重复均实际通过。详情见smoke_completed_findings.md。

GPU中已观察到的新分支首更新：速度输出`[4,8,8]`，有效mask元素224（4×8×7）；最后一个填充维度不参与loss。4是同一训练窗口的四次diffusion噪声重复，不是四个独立episode。未加权速度MSE为0.24848035，加权0.12424017；动作FM为0.17270061。新增项初始非零梯度涉及32个action LoRA、16个reader、72个video LoRA张量；不意味着所有336个张量在零初始化时都有非零梯度，也不是控制收益证据。λ0分支的16步参数／optimizer／native action与旧v21精确一致。
