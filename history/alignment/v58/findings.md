# Clean训练数据的几何目标：真实CPU可用性检查

CPU7110854已COMPLETED0:0，146分配秒；无GPU、无新渲染RGB、无教师编码、无策略更新、无rollout。使用20个预先按哈希选择的clean训练episodes，10任务各2个；每episode的25/50/75%窗口全部保留，共60。所有schema/元数据仅8D末端状态和7D动作，没有完整物体/仿真状态或深度，不能伪造分割/深度标签。

可行的更窄目标是已有proprio中的末端世界XYZ：将t+2末端位置投影到T0外部相机。相机标定来自官方clean LIBERO ControlEnv的CPU模型构造，明确禁用camera observations/两个renderer；没有设置任何eval物理起点、没有step/render，没有使用Plus package、状态或图像。**这些相机参数是额外clean标定元数据，并非8D数据本身；后续方法必须披露这一差异。**

60/60未来点在相机前且位于图像内。这是可见范围统计，**不是投影准确率**。10面板/60例已全部AI查看，无人工像素标注；相对robosuite OpenCV投影helper，flip_x与可见夹爪位置一致。原生opengl图像及既有策略双轴翻转的源码支持该坐标推断。所有四种flip仍保存在原始面板中，不覆盖原结果，不筛掉遮挡或不理想例。

未来末端位置不是任务物体位置或接触标签。关注夹爪可能仍不能解决背景扰动；本轮不声称控制收益，也没有准入主训练。下一项只允许无参数更新的native attention接口/梯度资格：训练-only未来XYZ仅进入loss，旧Theia point监督和native actor/videoFM保留；uniform控制必须使用相同future/可见性mask。需核对GPU实际原生动作/RNG不变、时间/像素/patch映射与梯度、teacher移除及精确恢复后，再决定是否资格训练。

Shared本次实测367.768GB/400GB，新10MB预留通过；既有在途加本检查条件预测390.192GB不是实测峰值。未新增模型/缓存，不改v56/v57科学配置，不延长任何旧失败分支。

[所有原始数据和相机标定](results/summary.json) · [全部图像及AI查看记录](visual_review.json) · [锁定输入/选择](plan.json)。
