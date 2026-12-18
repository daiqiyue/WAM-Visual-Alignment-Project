## 2026-11-24T04:55:23.648697+00:00 仅修正原待运行评测的资源请求，结果不变

GPU7270767还是原同一请求，当前4CPU/MinCPUsNode4/60分钟/96G，仍等待Slurm；没有取消重投或新增case。实际观察到H100+4CPU资源碎片，前三个评测峰值RSS约63–65GiB，因此不减内存。旧两个CPU辅助器会强制改回40分钟，已只替换这两个本实验的1CPU helper；新CPU7271036真实运行，scope/4CPU60min/8CPU40min检查通过。原评测主控制器7260528不动，科学source52和后续source83哈希全部不变。4CPU实际吞吐和严格GPU检查尚未运行，不能称已通过。

当前实测成绩仍clean20/20、原顺序前40OOD24/40（匹配24/40，共同起点29/40）；剩80未完成。独立权重0.01后续继续等待原完整140报告及实际容量准入。

[实际资源更改与冲突证据](evaluation_cpu_fragment/README.md) · [已完成的逐例子集](development/first40_OOD_findings.md)。

# 当前原生 K/V 关系对齐：实现范围与证据

这是已授权的当前 K/V 配对续训，保持 Cosmos-Predict2.5-2B、原生784-token接口与原动作DiT。
本页记录实际代码，不把这一轮称为原论文完整复现，也不把它与旧S-VAM、Robust-WAM或AGRA训练串接。

## 当前模型实际读到什么

两臂共同加载已有v184的10k权重及完整AdamW。发布底座见过`libero_all`；本轮后训练只使用clean LIBERO-10。
动作memory保留两个原生latent时间位置、双相机和原八个residual readers。
“当前监督”指新loss选择T0，不表示actor失去了未来噪声token。
实际损失取动作训练前向中reader 4–7的真实`to_k`、`to_v`输出，目标参与loss，教师不作为actor输入。

可训练部分是视频LoRA、八个bridge和原动作Q/V LoRA，共8,160,256参数。
该轮不是从头训练完整action head；这项早期请求仍未由本轮完成。

代码入口：[真实训练前向](update.py)、[实际K/V hook与目标](../v508_paired_visual_training_path/losses.py)。

## “当前教师”是当前结束的因果短片段

这里的教师并非仅编码一张当前RGB。代码取dataset frames
`[t-12,t-8,t-4,t]`，序列开头将负索引夹到0；两台相机分别编码。
原始V-JEPA2 encoder接收`[2,4,3,256,256]`，教师参数冻结，FP32/关闭TF32，沿用原GPU入口。

其输出每相机512个1024维tokens，被重排为两个时间组、每组16×16空间tokens；
`pool_video_tokens`先对两个时间组取均值，再空间平均池化至8×8，最后使用原clean训练统计标准化。
因此，得到的是**当前结束的历史片段在固定图像网格上的语义场**，不能简写成精确的单帧当前patch特征。

| 项目 | 已确认的实现 |
|---|---|
| 教师输入的时间支持 | 过去与当前四帧；无当前之后的帧 |
| 时间聚合 | tubelet=2产生两个时间组，沿时间取均值 |
| 空间聚合 | 每时间组16×16，最终8×8 |
| 双视角顺序 | external、wrist |
| 教师统计 | 标记为train-only的已锁定均值/标准差 |
| 推理中的教师 | 不运行 |
| 目标磁盘缓存 | 不写全数据特征；仅有最多64条CPU target缓存 |

依据：[因果取帧](../v66_arps/temporal.py)、[时间及空间池化](../v66_arps/teacher_fields.py)、
[实际当前教师调用](update.py)、[原GPU参考逐值复验](../v516_teacher_reference_gpu/findings.md)。

名义空间位置按教师292→256中心裁剪的网格中心，从Cosmos的14×14相机格上双线性采样到8×8。
这对齐的是名义网格中心，不是精确的感受野边界或跨时间的世界坐标。
当前代码没有对历史图像做光流补偿或重投影后再取时间均值。
在移动的腕部相机上，时间聚合可能引入额外预测难度；这是待验证的限制，尚未证明它解释当前训练曲线或OOD表现。
本轮没有据此改教师、池化、统计或训练配置。

## 监督目标与训练

K决定64个当前patch的邻域权重，V提供被这些权重聚合的内容。
去掉对角自检索后，聚合V，再计算它与源V的关系矩阵。
教师以自身特征同时作为K和V，构造对应的关系目标。
“双向KL”指沿关系矩阵的行、列分别计算teacher-to-student KL后平均，随后聚合四个reader和双视角。
这套K-K邻域检索是训练期的辅助关系算子；actor继续使用原有Q-K attention读取原K/V，辅助检索权重没有被注入推理。

总梯度保留原动作flow-matching与视频flow-matching目标，加0.001倍该关系KL。
视频目标仍按原future-valid mask执行，真实未来RGB仅用于原视频训练目标。
AdamW学习率1e-5、betas(0.9,0.95)、weight decay 1e-8，global gradient clip为1。
教师数据没有进入`action_loss`的输入；实际teacher loss由原生action前向捕获的K/V计算。

依据：[关系目标](../v506_paired_visual_readout/objective.py)、[行列KL与网格映射](../v97_temporal_correspondence/objective.py)、
[原更新代码](update.py)、[锁定执行协议](segmented_plan.json)。

## 对照、已核验项与未完成项

无新增K/V损失的对照使用相同v184起点。按预先规定的代码等价和17步前缀验收，复用已有匹配15k模型及140条开发记录；不算新seed。
旧基线日志1250个非空`auxiliary`属于额外clean窗口的零权重接触诊断。
它们未反传，也不是本轮V-JEPA关系KL。首次图表误标签已修复，原文件与错误记录保留。

实际H100资格保存/恢复、共同起点142个窗口动作误差复现、10016点20个窗口全部指标复现均已通过。
12500 checkpoint的全部336个FP32tensor、AdamW、RNG及指纹已由独立CPU核验，336个optimizer计数均为12500。
实际跨分配12501更新也已通过：在另一台H100节点新建模型和教师后，loss记录及更新后的全部可训练参数/AdamW/RNG SHA与原探针逐值一致，见[独立读取核验](segmentation/cold_resume_independently_checked.json)。
最终15k模型、140条新增开发rollout和可信OOD收益仍未完成。

当前20窗KL仅下降约0.102%，10条验证示范中9条方向改善；动作MAE的71条验证示范中31条改善、40条退化。
这些是相对共同起点的描述，不是同预算方法胜负或控制成功率，也不足以判断训练进入平台期。

[实际学习记录](learning_progress.md) · [逐窗口变化](clean_progress_12500/findings.md) ·
[checkpoint独立证明](segmentation/boundary_cpu_verified.json) · [原图表错误及修复范围](learning_review/CPU_7262993/analysis_erratum.json)。

## 2026-11-24T01:38:17.161600+00:00 独立scratch head的真实后续证据

旧v111/v112部分状态入口停留在待评测，但完整140开发rollout已实际完成：新头clean18/20、Plus20/120，当时匹配native为20/20、65/120。当前已从原始CSV/来源SHA/CPU完成记录核对，不再将其描述为缺少闭环评测。该6.54M随机初始化全参数多层头具有实现和控制证据，但不是完整原151.9M动作头复刻，AGRA/S-VAM真实集成仍未完成；新头低OOD不能归因单一因素。它和本轮native784实验不同协议/训练配置，不能合并分母。[纠正后的证据入口](head_history_readback/findings.md)。
