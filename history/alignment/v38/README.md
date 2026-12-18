# 与随机多层 action head 匹配的 Theia 对齐

这一轮补齐旧实验留下的比较缺口。此前v6的随机完整head+Theia只训练500步；已有20k Theia结果来自保留发布动作初始化的warm路线，不能代替这组比较。当前v37正在继续随机head无对齐基线；v38独立恢复自己的Theia500 checkpoint，不继承v37或v36的训练参数，也不改写它们的冻结计划。

两条路线都从同一视频C0和同一随机动作初始化出发，完整head/bridge为167,287,560个参数，八个cross-attention读 `[0,4,8,12,15,19,23,27]`，视频使用rank8 Q/V LoRA。相同308个clean LIBERO-10训练episodes、71个独立validation episodes/142窗口、相同任务/阶段采样、head LR1e-4、video LR1e-5、batch1/accumulation1、原动作/视频FM目标及原四步采样/八动作协议。

唯一方法差异是原v6的H8 Theia patch对齐损失及其监督projector，权重0.1。H8对应动作实际读取的第三份memory，不能只训练一个独立projector后称为策略对齐。Theia CDiV冻结，输出768维patch；真实RGB offsets[0,2]只进入loss，两相机按原14×28网格排列。未来latent组覆盖[2,4,6,8]，RGB+2只是代表性目标，未实现对四帧动态的完整监督。它是Cosmos/原生DiT-B/小视频LoRA的明确改编，不是AGRA原论文完整复现。

教师和监督projector不作为动作输入，部署时移除。恢复资格已经实际验证：完整参数/优化器/RNG/下一更新精确一致、原生动作8×7重复一致，并在禁止教师标签回调的条件下成功采样。独立CPU核验通过后从原500文件开始主训练，不能从资格516开始。首16条主更新须精确复现资格运行。

按20k匹配预算规划，先执行500→5000段，并用相同142窗口检查真实拟合和梯度。后续10k/15k/20k段须经过这次5k审阅，不因loss下降就直接推断OOD受益，不依据旧正式测试选择配置或checkpoint。20k是计划中的检查端点，不是预先证明的收敛上限。

所有后训练图像来自clean LIBERO，没有Plus图像、扰动算子或针对评测的增强。视频C0发布前见过libero_all；Theia为既有冻结预训练模型。代码/小日志在个人scratch，权重、教师cache和生成资产在课程共享目录。整体上限400GB，预计每段增长预检查、每250更新以及每次checkpoint写入前检查实际容量；不缓存全数据集的多层视频hidden states。

一个窗口的四次扩散噪声训练仍只算一个观察窗口，不是四个独立示范。原生仓库示例配置写100k步、per-device batch16和libero_all；它不是发布checkpoint实际训练日志，数据/设备规模也与本实验不同，不能按步数比例宣称训练已经充分。

[真实状态](STATUS.md) · [冻结训练计划](training_plan.json) · [旧500来源核对](checkpoint_audit.json) · [与基线的机制对应](METHOD_MAPPING.md) · [作业](jobs.json)
