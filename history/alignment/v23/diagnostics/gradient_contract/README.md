实际终态更新：历史四模型80窗口已由GPU6929477实际完成551秒，CPU6929478终审10秒；CPU6929772图表16秒，两图已实际AI查看。全部参数／version／RNG／modes／hooks保持或恢复，无训练、无新rollout。发现见historical_findings.md。v23模型的只读阶段仍排队，尚无新模型诊断或控制成功率。

# 只读梯度诊断：对齐目标是否与动作学习方向冲突

目的：补足旧记录仅在初始化／少数训练点有梯度比例的缺口。已有控制结果负向，不能只靠loss是否下降猜测应该增强、减弱或延长对齐训练。这里测量固定checkpoint上的局部梯度方向与强度，不训练新模型，不改变当前v23。

预先固定C0、v21背景增强无对齐、v21均匀Memory、v22全局加权、以及实际完成后才允许加载的v23时间均衡。旧四模型在同一个独立H100作业中顺序测量；v23的只读作业严格等待原5,000训练CPU终审。不因某个模型控制成绩或梯度好看而选择窗口／公式。

取每个dataset task最早合格的背景增强和官方光学训练访问各一个，共20窗口／20训练episodes。dataset task index与suite rollout case task index不是同一编号，计划保留raw_task_id及指令。没有验证、旧正式、预留140或LIBERO-Plus案例用于选这些输入。

每个固定模型都计算均匀、全局动作梯度、按两个latent时间分别归一化的三个辅助目标。未实际训练过的目标只称反事实局部梯度。原自身clean memory停止梯度，lambda仍0.1；不引入Theia或其他新教师。

实际actor memory维度1×784×2048：两个latent时间各14×28，两相机左右14列。当前RGB0，future latent聚合RGB2/4/6/8。动作读取这八份memory，分别测量当前／未来、外部／腕部的梯度；没有移动原PE、改变归一化或提供真未来输入。

参数侧分为video LoRA224、readers48、action LoRA64，以及共享表示272和全部336个张量。参照梯度既报告0.5clean＋0.5augmented动作FM，也报告再加可用原future视频FM的完整主任务目标。memory侧比较λ0.1辅助与0.5augmented动作FM，因为视频loss来自另一前向，不能伪称它也作用在同一个actor memory张量上。

保存norm、dot、cosine、比例和负dot计数。零范数时cosine／冲突为unavailable，不填0。FP64累加只提高统计数值稳定性，不修改模型精度。梯度是在global clip和Adam动量／预条件之前的局部量，不等于实际优化器步，也不是控制退化的因果证明。

只调用autograd.grad，不创建optimizer，不调用backward／step／predict_action／rollout。真实future RGB只用于原视频FM loss，真实动作只用于原监督。每模型结束实际检查全部336参数相等、所有参数id／version、模式／hook／RNG恢复；不得把只读诊断写成新增策略训练。

CPU资格6929464实际COMPLETED212秒；数学、undefined cosine、固定样本与禁止更新调用检查已通过。GPU历史诊断6929477已运行，CPU6929478等待终态接纳。v23只读GPU6929479及CPU6929480仍等待原训练CPU6928492，排队不是结果。

冻结协议hash：d2181758865322be61788ee851b74ae9658fe14ebead7598d44dd15be44667e9。源码／样本／指标在新梯度结果出现前固定；原v23训练与正式开发评测协议只读。实际状态见jobs.json和outputs各phase的status.json，终审见admission.json。

成本独立记录：两个只读GPU作业不得隐入原训练费用，也不重复收费旧checkpoint。不会因用户取消软预算而省略真实GPU用量、失败尝试或未运行项。不将当前诊断结果混入v3正式成功率或宣称新的OOD成绩。
