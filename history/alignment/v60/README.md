最新：三组16/512训练资格和CPU终审全部完成；完整曲线已AI查看，几何目标只微弱拟合、验证动作无优势。主训练暂不准入，新增rollout0。[结果与决定](qualification_findings.md)。

# 几何位置目标：独立C0的真实训练资格

[锁定配置](plan.json) · [实际作业](jobs.json) · [动态状态](controller_status.json) · [先前只读GPU通过证据](../v59/findings.md)。

三组：原Theia point_control；point+uniform_attention；point+kinematic_attention。三组分别独立C0，16步训练及完整恢复全部通过后，512步资格仍各自从C0开始，不串接16步参数。512只循环同4训练窗口；20个独立validation窗口来自10个heldout episodes/10任务，两阶段都只检验正确性、拟合和稳定性，不代表收敛或控制。

kinematic目标使用clean已有t+2proprioXYZ和额外官方clean相机标定，投影到T0 external的14×14网格，Gaussian标准差1patch；未来XYZ仅loss。uniform使用完全相同可见性/future mask和系数0.00021384427546209826。Theia point监督0.1和原action/videoFM保留，同LR1e-5/batch1/accum1、原actor/videoLoRA/readers340张量。点监督控制首16必须精确复现旧C0资格基线；两个位置目标控制间不改头、层、teacher或学习率。

保存/恢复检查全部340参数、optimizer/RNG、下一更新，以及各目标对动作实际H17/videoLoRA/action读取梯度。推理检查暂时移除geometry calibration、teacher、loss projector并确认原生4Euler8×7/replan8重复精确；无新增策略参数。数据仍只clean LIBERO-10、308train/71episode-level validation，无Plus输入或生成RGB。

**额外clean相机标定是有意增加的元数据，不是数据集8Dproprio自带信息。** 末端位置不等于目标物体mask/接触。未来+2平均只移动0.219patch，uniform比较只能检验空间关注，不能单独证明未来anticipation。后续若进入主训练必须保留相同mask的匹配uniform，并检验相机扰动下是否因固定标定先验退化。

CPU7111108已COMPLETED128秒，251来源/只读GPU证据/初始actorSHA/308与71划分/容量通过。point_control16 GPU7111170已实际RUNNING；其他条件及独立CPU检查由执行器在真实Slurm槽位内继续提交，不能把计划/排队算完成。原v56两组20k、raw/P50k和相机150开发评测持续，不修改其他项目作业，不自动GPU重试。

新增资格资产预留1.5GB，连同现有固定在途条件预测391.697GB/400GB，不是实测峰值。最新CPU实测369.931GB；保存继续查整个Shared。checkpoint/动作数组在课程Shared，代码/小日志在personal，保留全部旧模型/结果/失败。当前没有准入主20k、正式评测或新几何策略rollout。
