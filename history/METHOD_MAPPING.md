## 松爪前双相机视觉残差

冻结 DINOv2 并沿两相机投影到本体估计附近。监督读出拟合原始 clean 示范中物体相对本体输出的世界平面偏差。保持原动作和控制，分别测量原始示范与真实执行的相同控制时点。冻结的全分辨率候选在原始独立 clean 示范上改善，未通过实际执行状态准入。未修改策略或正式分数。[同结构对照与执行状态证据](/path/to/reports/cosmos_late_visual_residual_dec07/findings.md)

## 首次放置的时间与物体相对手腕误差

保持原生 Cosmos 动作接口及放置诊断所用的示范和原指令。观察重试使用当前本体状态和首帧视觉，判别器用原 clean 训练划分拟合。模拟器坐标和目标谓词只用于物理诊断。同一示范且稳定抓持的配对回放显示，首次失败已经有松爪前水平偏差。独立 clean 原始示范标签已经准备好，含仅本体、角色中位、检索示范三组对照。动作侧新权重和 Plus 成绩为空。[协议与实际配对结果](/path/to/reports/cosmos_first_placement_retry_dec07/findings.md)

## 同任务画面的区分能力

固定任务和示范进度，将当前动作读取的 K/V 均值分别与正确教师目标及其他示范的教师目标配对。共同 v184 输入已经携带可区别画面的信息。10,000 步图像教师组的匹配优势在全部任务和两个相机上均处于两个对照之间。指标只描述 pooled K/V 对应的 clean 画面，闭环控制收益由最终评测判定。[测量定义和结果](alignment/research_week_20261204/image_specificity_GPU_7534443/findings.md)

## 10,000 步的图像教师与任务均值对照

对同一任务的不同观察，图像教师可产生不同的对齐目标。三组使用同一固定图像教师计算验证读出。任务均值对照的外部和腕部教师 MSE 分别为 0.576654 和 0.432196，低于图像教师组的 0.579208 和 0.433655。较低的教师误差本身不足以辨别策略是否使用图像特有的信息。动作闭环对照按锁定的 20,000 步终点评估。[原始验证点](alignment/research_week_20261204/matched_midpoint_CPU_7533016/clean_validation.csv) · [读出方向的逐示范分解](alignment/research_week_20261204/matched_midpoint_CPU_7533016/teacher_direction_by_episode.csv)

## 均值对齐的实际参数梯度

相同的辅助损失权重在视频 LoRA、桥接、动作 value 上产生强度不同的梯度。共同起点 30 个 clean 训练窗中，教师梯度范数相对任务均值对照的中位比为 0.864、0.772、0.773；动作 query 的两种直接辅助梯度为零。梯度是在 AdamW 之前测量。[实测方法和结果](alignment/research_week_20261204/parameter_gradient_GPU_7532462/findings.md)

## 12 月 4 日 · 同训练窗口的计算成本

三组在相同 clean 窗口上新增第 17–5,000 次更新。无新增对齐、任务均值、V-JEPA2 均值组的 4,984 次同步更新耗时分别为 6,841、6,805、7,429 秒。各组跨节点运行，差值包含硬件和输入读取波动。前两组仅在验证阶段编码教师目标，累计各 1,420 个相机片段；教师组各训练段合计 11,394 个，包含验证与丢弃的恢复探测。三组部署时均移除教师。

[分支成本与原始记录哈希](alignment/research_week_20261204/matched_5000_costs.json)

## 新增 5,000 步权重的部署路径

无新增对齐与 V-JEPA2 均值组均由开发评测的原生推理入口恢复。两组均能逐值复现训练边界记录的 8×7 物理动作，随后在四种已曝光扰动下按 8 步重规划运行。教师和固定参考均未进入执行路径。[逐例核验](alignment/research_week_20261204/transport_GPU_7531525/verified.json)

# 12 月 4 日 · 三组共同完成新增 5,000 步验证

三组均已用相同顺序训练 5,000 个不同的 clean 窗口，覆盖 308 条示范。三个永久权重快照逐一通过哈希核验，三组保存阶段的完整恢复与动作重算均通过。当前已保存进度分别为 10,000、5,000、5,000 步，各自固定终点为新增 20,000 步。

在 71 条独立验证示范上，教师组腕部表示相对任务中心对照有 68/71 条沿教师方向移动，相对无新增对齐基线只有 1/71 条。三组的归一化动作 MAE 介于 0.012022–0.012047。420 条开发评测尚未开始。最终汇总完成后，CPU 7531273 将使用项目原有的任务配对区间计算，已用旧实验五组区间完成复算验证。

[实测验证曲线](alignment/research_week_20261204/readback_20261204T072653Z/matched_validation.png) · [逐条配对诊断](alignment/research_week_20261204/readback_20261204T072653Z/findings.md) · [训练窗口与快照核验](alignment/research_week_20261204/verified_matched_5000.json) · [七类候选曝光核查](alignment/research_week_20261204/exposure_CPU_7530907/summary.json)

# 2026-12-04T06:50:48.874614+00:00 — 一周研究轮次恢复，三组原GPU实际运行

目标已恢复active，按2026-12-11前形成可支撑投稿的证据包推进；当前未达到“顶会结果”或可信OOD改善，不以正结果为既定结论。

暂停期间实际保存进度：mean_none新增10000/20000，mean_task/mean_teacher各4000/20000。三组源更新顺序、保存checkpoint哈希、全部145份科学源码和已有验证点已CPU读回，未重训旧模型。本次三组跨节点冷恢复已真实通过：GPU完整状态和第一步loss/更新逐值相同，CPU另核对首条记录与保存探测结果一致，均已继续产生真实更新。证据：alignment/research_week_20261204/RECOVERY_VERIFIED.json。

已修复实际执行阻碍：个人scratch达到300GiB硬配额，释放22913024+256839680B可再生Python字节码；不改包源码、二进制库或版本，不删模型/日志/结果/源快照。旧审计副本扫描节约0B，未虚报。当前用户剩余空间后来增加，不能全部归因于本轮缓存清理。Shared实际398511777280B，计入既有预留399899759360B<400000000000B。

按真实训练段2178–3999秒，把三组时限统一为2h。原GPU ID7296283/7296337/7296340均已在COE/H100实际RUNNING；原CPU审核/开发/汇总依赖保留，仅合法调整QOS。新资源观察器7530292处理真实数组任务总额，不再错误要求GPU运行额度空闲才允许排队。Slurm仍在启动时限制运行分钟；没有修改其他项目，也没有重交/取消原GPU。

新三分支曲线仅在共同0/16/1000/2000真实点比较，较长基线点另保留。动作与对齐变化小，task-mean也会降低部分教师读出误差，不能当作V-JEPA2特异收益。新clean/Plus成绩仍为空。固定20k终点、clean数据、初始化/AdamW、784-token、原动作头、alpha/beta、LR与420条开发评测均不改。

[本轮入口](alignment/research_week_20261204/README.md) · [实际三组曲线](alignment/research_week_20261204/readback_20261204T064624Z/matched_validation.png) · [阶段数据](alignment/research_week_20261204/readback_20261204T064624Z/summary.json) · [固定研究清单](alignment/research_week_20261204/research_manifest.json)

---

# 2026-11-25T02:20:12.864158+00:00 — 基线新增2000步完成保存，冷恢复待下次分配

mean_none已完成2000个不同clean窗口/308训练episodes（含已验收16步），1939次有效未来视频更新；原主段保留1984步，额外1次恢复探测更新被丢弃。所有更新顺序、145份冻结源码、4个固定验证点与checkpoint哈希经CPU读回核对。新报告不是只生成脚本，已实际运行并产出CSV/图表。

固定142窗/71验证episodes：动作FM0.003039511253→0.003053301637（+0.454%），六维归一化动作MAE0.01205062703→0.01204077407（−0.082%）。外部/腕部教师均值MSE0.59143825/0.43788448。这只是无新增均值损失基线的小幅波动，不能判断收敛或对齐收益。

新增2000/global12000完整FP32参数、AdamW/RNG恢复文件已实际提交，gzip90738011B，SHA270ab9f7da61f3e48bb20b9be28e0b88a9fa04684ed96e42971131632786a379；保存后hot状态/物理动作精确恢复通过。原7296283按预定边界自行requeue，job ID不变；下一分配cold next-update尚未运行，不冒充通过。此文件是声明的滚动恢复lease，不是新的永久中间快照；原16步永久weights保留。

实际首段allocation3873秒（1.075833 GPUh，含初始化/验证/容量检查/保存/恢复），训练更新计时总2680.84秒/中位1.32762秒；两种时长范围分开，不以纯更新时间冒充全部费用。容量检查：Shared398450793984B，计入固定预留399899759360B<400000000000B，旧结果不删。新闭环成绩仍unavailable，其余两组尚无主训练结果；20k总预算/同序数据和后续开发清单不变。

[阶段报告](alignment/teacher_mean_alignment/progress_readback/mean_none_boundary2000_20261125T021902Z/findings.md) · [完整验证曲线](alignment/teacher_mean_alignment/progress_readback/mean_none_boundary2000_20261125T021902Z/validation_losses.png) · [实际保存/来源证据](alignment/teacher_mean_alignment/progress_readback/mean_none_boundary2000_20261125T021902Z/summary.json) · [首段实际Slurm费用](alignment/teacher_mean_alignment/progress_readback/mean_none_boundary2000_20261125T021902Z/actual_allocation_accounting.txt)

---

# 2026-11-25T02:02:28.265726+00:00 — 修正资源观察器，原GPU作业继续

旧CPU观察器按sacct重建的运行预留与控制器实际值不一致。独立只读检查显示实际控制器预留110760 GPU秒、会计重建89759 GPU秒；在115200秒上限和3600秒余量下，当前只有840秒可申请，不足6小时长段。差异来源未证明，不能继续用重建值冒充控制器准入额度。

新CPU观察器7299930已实际RUNNING，采用控制器实时用户QOS预留与会计估算两者较高值，同时核对50作业名额；4个CPU解析/拒绝歧义案例通过。旧7299320仅CPU观察器已停止、日志/源码/状态快照保留。三个GPU ID不变、无重启/重交，145份冻结科学源码哈希一致；只管理本项目待运行作业的合法分区/QOS，不修改其他项目。基线继续训练，任务/教师两组仍排队。无新增闭环成绩。

证据：alignment/teacher_mean_alignment/resource_queue/controller_observer_active_verified.json；quota_v3_submission.json；controller_quota_verified.json。

---

# 2026-11-25T01:55:31.176589+00:00 — 新增1000步CPU读回完成，尚无新闭环成绩

无新增均值对齐的基线已完成1000个不同训练窗口、覆盖308个训练episodes，971次有效未来视频更新。固定独立验证为142窗/71episodes，0/16/1000三个真实测量点：动作FM 0.003039511253→0.003066100105（+0.875%），归一化六维动作MAE 0.01205062703→0.01206534084（+0.122%）。没有早期验证改善证据，也不足以判断收敛。外部/腕部教师均值MSE为0.592257/0.437529；该组没有新增均值损失，不能称其辅助目标学会。

CPU核对冻结源码145份哈希均一致；原始训练点、验证CSV、图表和读回源快照已保存。主训练仍在运行，另外两组排队；没有同预算对齐结果和新success rate。未到2000保存边界，本读回时最新完整恢复点仍是新增16步，不把日志进度冒充checkpoint。保留独立同序20k终点及已固定开发清单，无新增配置、权重或测试集选择。

[真实曲线和限制](alignment/teacher_mean_alignment/progress_readback/baseline1000_20261125T015056Z/findings.md) · [验证图](alignment/teacher_mean_alignment/progress_readback/baseline1000_20261125T015056Z/validation_losses.png) · [原始训练图](alignment/teacher_mean_alignment/progress_readback/baseline1000_20261125T015056Z/training_losses_raw.png) · [源码核验](alignment/teacher_mean_alignment/progress_readback/baseline1000_20261125T015056Z/source_integrity_verified.json)

---

## 2026-11-25T01:38:53.741587+00:00 — 基线实际新增600步，时限据实测调为2h以释放队列额度

7296283运行中，最新已记录600/20000；436条计时中位1.3297秒/P95 1.5025秒，已将基线每段申请6h降为2h，另两组保留6h，释放4GPU小时申请额度。GPU不重启，20k预算/数据/算法/边界/评测不变。新CPU观察器7299320实际运行，其他两组仍排队；完整恢复点仍16，新闭环结果0。[当前状态](alignment/teacher_mean_alignment/STATUS.md)。

## 2026-11-25T01:33:16.928112+00:00 — 基线20k长训练已实际更新至新增283，其余两组等待

原7296283实际RUNNING，已读回267条主段更新，连同资格16为283/20000，样本顺序逐项匹配；初始142窗指标复现，16步状态恢复及验证已完成。当前完整恢复点仍为16，未到2000保存边界；不把日志当作checkpoint或把早期loss当OOD收益。另两组ICE排队，quota观察器7298672运行，新闭环结果0。[实际进度](alignment/teacher_mean_alignment/progress_readback/actual_training_20261125T013037Z/findings.md)。

## 2026-11-25T01:29:18.016202+00:00 — 基线已运行且142窗初始化复现通过；额度观察器已修正

7296283在COE H100实际RUNNING，初始142窗/71episodes动作指标与旧共同v18410k逐项一致。尚未完成20k或新增闭环结果。旧仅查提交名额的CPU7298232已保留记录后停止；新CPU7298672同时检查1920GPU运行分钟限制，实际把超出共同可容纳范围的7296337退回ICE；另两组仍排队。只调原本项目待运行作业队列，不重交/重启GPU、不改配置/数据/预算/案例/其他项目。[实际状态与证据](alignment/teacher_mean_alignment/STATUS.md)。

## 2026-11-25T01:03:40.087594+00:00 — 原基线作业成功切换授权COE队列，模型仍等待资源

CPU观察器7298232在真实空名额出现时将原7296283切换至coe-gpu/coe-ice，保留原ID/6h/单H100/训练配置/依赖；另两组仍ICE等待。没有重交、重启或修改其他项目。三组尚PENDING，新训练/rollout结果仍未完成。[真实队列变更](alignment/teacher_mean_alignment/resource_queue/first_COE_transfer_verified.json)。

## 2026-11-25T01:01:21.200735+00:00 — 原三组GPU作业继续等待，授权队列观察器已实际运行

CPU7298232 RUNNING，每30秒只检查原7296283/7296337/7296340，COE名额实际释放时才尝试把待运行作业切换到已授权的COE队列。检查用户/账户/工作目录/原脚本/单H100/6h时限；不提交或重启GPU、不改其他项目。复用原已用观察器，模型源码、20k预算、数据、案例及依赖不变。名额50上限和Slurm所有资源限制照常执行。排队不是训练完成，新rollout0。[观察器范围与真实状态](alignment/teacher_mean_alignment/resource_queue/README.md)。

## 2026-11-25T00:51:03.429907+00:00 — 按实测吞吐调整三组长训练资源，实验配置不变

资格task/teacher中位约6秒/更新，原90分钟不足2000步；已将原7296283/7296337/7296340待运行作业上限统一改为6小时（分区允许16小时），三组1080GPU分钟请求低于coc-ice1920限制。未重启/重交、未改模型/数据/20k预算/边界/评测清单，排队仍不计训练完成。原始16点和真实资源覆盖记录已存，none耗时unavailable不补造。[资源与实测依据](alignment/teacher_mean_alignment/resource_readback/20261125T004132Z/measured_throughput/findings.md)。

## 2026-11-25T00:36:40.408572+00:00 — 三组16步与冷恢复全部验收通过，20k配对训练已准入

GPU恢复7297048 COMPLETED1114秒、CPU7297051 COMPLETED131秒，原17步零权重逐步回归及三组16更新/完整冷恢复/下一更新/物理动作全部通过。旧失败1038秒保留，真实调用94次、保留48、丢弃46。准入CPU7296282 COMPLETED184秒；三组原GPU7296283/7296337/7296340已解除依赖，等待资源，不计作完成训练。三组同20000不同clean窗/308episodes、原784-token和动作头；无增强或Plus训练。Shared实际398450793984B、全部预留后399899759360B<400GB。新rollout0，新OOD收益未测；旧67/120对64/120负结果不改。[当前状态/证据/冻结配置](alignment/teacher_mean_alignment/STATUS.md)。

## 2026-11-25T00:12:31.438677+00:00 — 新目标17步回归通过；基线16已保存，验收trace顺序错误正在独立恢复

原GPU7295764 FAILED1038秒；这是新验收脚本在训练后检查推理trace的顺序错误，未修改策略/动作接口。已完成17步lambda0全状态回归，基线16完整/weights-only前缀经CPU核对保留。恢复GPU7297048与CPU7297051已提交；旧未运行CPU7295773取消，原准入7296282改依赖新CPU，三组20k/420开发评测原链保留。长训练尚未准入/运行，新rollout0，不计排队为完成；400GB总cap继续执行。固定旧配对280结果仍为clean均20/20、OOD67/120对64/120，无额外对齐收益。[当前状态与恢复证据](alignment/teacher_mean_alignment/STATUS.md)。

## 2026-11-24T23:25:56.691678+00:00 — 新目标优化器资格已提交，未视为训练完成

GPU7295764与依赖CPU7295773已提交；三组各16更新/17步零权重回归/冷热恢复待实际执行，20k长训练仍not run/not admitted。容量准入实际398087759360B，含新1.3GB与其他512MB预留后399899759360B<400GB。原两组5k及280条完整结果已完成，67/120对64/120无额外OOD收益。[验收入口](alignment/teacher_mean_alignment/README.md)。

## 20261124T232311Z — 固定配对实验280/280完成；无额外OOD收益，新均值损失进入优化器验收

两组各5000个保留更新、完整FP32参数/AdamW/RNG保存恢复和独立审核均完成。主报告CPU7287569、共同起点上下文CPU7290312真实COMPLETED。匹配参考对照clean20/20、OOD67/120；参考+V-JEPA2当前空间K/V对齐clean20/20、OOD64/120。相同120个OOD案例5赢8输，净−2.5个百分点；光照均34/40、传感器均20/40，背景13/40对10/40。没有可信额外对齐收益，不据此继续延长旧目标。此为seed0、已暴露的LIBERO10/Long Plus视觉开发子集，不是新正式测试或完整Plus。

共同v184 global10000含既有clean腕部定位监督，并非原发布C0。原生784位置、原action DiT、同8160256个FP32可训练参数保留；两组同初始化/AdamW、同308训练episodes/4880独立RGB窗口/更新噪声顺序，仅clean训练，无视觉或latent增强、无Plus训练。主要因果对比是两组同样带beta1参考约束；共同10k的OOD72/120只作预算不同的上下文。推理不使用教师或参考。

独立clean均值读出已经完成：GPU7293657因新诊断误读历史验证JSON字段失败332秒，原记录保留；仅schema恢复GPU7294037完成767秒，CPU7293658完成319秒/2CPU。924训练窗口来自308episodes，142验证窗口来自71独立episodes；五折训练episode CV选ridge=1。相对训练任务均值参照，外部/腕部验证MSE为0.5450/0.4241，两者71/71验证episodes均优于任务均值和任务内乱配教师。只证明当前均值信息可预测，不证明OOD不变性或控制收益。两份新统计/固定读出资产共154219469B，未存全数据集多层空间hidden states。

新均值目标实际GPU7294939完成190秒：1066缓存目标FP64/FP32最大误差2.98e−6；30个预固定clean训练窗口均有videoLoRA/bridge有限非零梯度；future RGB/动作标签毒化及清缓存后的仅过去教师检查通过；参数/AdamW/RNG与8×7物理动作不变，0优化器更新/rollout。仅按这些训练窗固定单一lambda=0.0009132105546016616，不用OOD选权重，无动作创新量加权。以上读出+梯度准备实际1289GPU秒，包含原失败，不能说新策略已训练完成。

下一候选固定三个同结构独立组：无均值目标、任务均值目标、V-JEPA2预测均值目标。新20k clean窗口计划覆盖308episodes、20000不同当前帧、19384有效未来video窗口，与上轮4880窗口零重叠、0验证episodes；“新”仅相对上轮schedule，不是相对已见libero_all的发布基座。先做原参考更新对新增lambda0的17步全状态逐步回归，以及各16个真实更新/热冷恢复/物理动作验收，长训练尚未准入或执行。实际容量准入与Slurm状态见独立新目录，旧120GB软限不用，400GB总硬上限仍执行。

[固定完整结果](alignment/policy_reference_alignment/reports/CPU_7287569/findings.md) · [共同起点上下文](alignment/policy_reference_alignment/initialization_context/final_CPU_7290312/findings.md) · [真实学习曲线](alignment/policy_reference_alignment/training_report/CPU_7291472/findings.md) · [clean读出独立审核](alignment/absolute_kv_teacher_feasibility/audited_20261124T223927Z/findings.md) · [新目标/验收入口](alignment/teacher_mean_alignment/README.md)

## 2026-11-24T21:29:13.898227+00:00 首20个配对OOD均16/20、逐例相同；clean均20/20，新均值读出GPU已提交

两组固定5k和完整恢复/审核已完成。本轮累计100/280条有效rollout：匹配参考对照clean20/20、OOD前40为26/40；参考+V-JEPA2当前K/V对齐clean20/20、OOD前20为16/20。相同前20个OOD对照也是16/20，0赢0输、逐例结果相同；不能拿不同前缀直接比较或声称已有额外鲁棒性收益。原调度7291936/7292440继续，现GPU7293114/7293375运行；固定140/组与原报告/上下文依赖保持，不重跑真实失败或据中途结果改训练。已终态本研究GPU分配合计24342秒/6.761667GPUh，排除未完成分配和旧复用研究。

独立新增clean均值可学性检验已锁定并实际提交GPU7293657、afterok CPU7293658：冻结共同v18410k/现有教师，从924训练窗/308episodes和原142验证窗/71episodes提取后四实际reader的当前两视角K/V均值。仅小型统计量，不存全层空间hidden states。训练episode五折选ridge，与任务均值/任务内乱配教师比较；验证不选参数，0策略更新/新增rollout/Plus输入。CPU独立primal-dual数学检查已完成；GPU提交尚非执行完成，真结果unavailable。它检验当前关系loss直接忽略的均值分量能否泛化预测，不把不辨识性说成OOD根因，也不自动开始新策略训练。

准入真实Shared397879726080B，保留旧配对剩余reservation、新500MB与其他512MB后399316999424B<400GB；每次写入仍持锁复查，旧资产不删。模型/教师与数据已存在，不重复下载、不覆盖环境/旧checkpoint或正式结果。主训练和主评测源码锁保持。

[逐案例配对与费用](alignment/policy_reference_alignment/progress_readback/development_20261124T212711Z/findings.md) · [新检验、判据和真实执行](alignment/absolute_kv_teacher_feasibility/README.md)。

## 2026-11-24T21:12:50.096116+00:00 两组clean均20/20；对照OOD前40为26/40，固定评测继续

两组已完成各5000新增更新及完整保存/恢复/独立审核。对齐GPU7292531实际COMPLETED0:0/927秒，严格reset、恢复、IPC和动作/counter/RNG计量资格全通过；20条clean逐案例独立审核，20/20成功。匹配参考对照也20/20。对照GPU7292584实际COMPLETED0:0/1182秒，第二批20 OOD审核10成功，累计OOD26/40（光照13/16、背景7/12、传感器6/12）。两组累计80/280有效评测；这是固定已暴露开发前缀，不能叫完整/未见LIBERO-Plus或直接跨不同前缀比较。

对齐首批OOD GPU7292870实际RUNNING；对照下批7293114实际PENDING/Priority；调度7291936/7292440运行，原报告7287569和上下文7290312等待原固定依赖。旧真实520-step失败保留，不重复、不加步数或据中途成绩改教师/头/权重/案例。资格、两组主训练全部allocation、已终态评测/失败及129秒诊断合计23506 GPU秒（6.529444 GPUh）；运行/排队费用尚未计作终态费用，旧复用控制、此前primitive和旧完整头codec排除。

CPU只读补充完成：全部10000条原始JSON与CSV逐值相同。后半程reference MSE均值对照3.185e-5、对齐8.498e-5；两组只有相同4个更新的clip前norm>1，不支持普遍clipping解释。reference是训练噪声条件下有效坐标flow velocity，标量占比不是梯度/AdamW比例，更不是执行动作漂移；reference验证损失未测，保持unavailable。本轮308训练episodes全覆盖，但只用82651个可用当前帧位置中的4880个（5.904%），不是模型历史总曝光；尾部mask原规则保留。没有validation进入训练、没有新增GPU前向/训练/Shared写入，也不据此自动扩步。

只读进度脚本遇到新排队GPU的空AllocTRES时曾错误assert，旧失败源码/sacct保留；现已明确按0已分配GPU/0秒处理并成功复算80案例。此修复仅影响观察器，不影响模型、评分或队列。两组各103训练来源、两份评测13来源、报告/计量锁均重新核对通过。

[80案例原始表与真实费用](alignment/policy_reference_alignment/progress_readback/development_20261124T211201Z/findings.md) · [参考约束与数据覆盖CPU分析](alignment/policy_reference_alignment/anchor_objective_readback/CPU_20261124T210142Z/findings.md) · [完整学习曲线](alignment/policy_reference_alignment/training_report/CPU_7291472/findings.md)。

## 2026-11-24T20:53:16.017315+00:00 两组训练完成；对照clean20/20、OOD前20为16/20，对齐恢复评测中

两组独立5000新增更新和完整保存/冷恢复已完成并独立审核；固定原生784-token接口、现有action DiT、共同v18410k及完整AdamW、同样本/噪声顺序。v184有既有clean腕部定位监督，不能叫原发布C0或从头训练action head。推理移除teacher/reference，训练只clean LIBERO-10，未加增强或Plus训练。

终点对齐组相对同样带参考的对照：验证KV KL低1.2130%，动作MAE高1.1593%、FM高1.8926%；这不是OOD收益。资格+主训练全部5个真实分配含requeue共18091 GPU秒。学习曲线、10000原始训练行和10个验证点已保存。

新增已审核40/280条：对照clean20/20，固定OOD前20为16/20（光照8/8、背景6/8、传感器2/4）。只是开发前缀，类别/任务覆盖尚不完整；对齐组当前无有效评分，不能做两组控制结论。对照GPU7292193已完成且原reset/IPC/计量与逐案例检查通过；后续7292584运行，调度7291936运行。对齐GPU7292531在先前通过同协议的01010 H100/COE上运行，调度7292440运行，未完成结果unavailable。

零策略基础设施失败7291500/7291543/7292023共1302 GPU秒保留：两次严格RGB reset失败、一次大写模型标签被旧小写锁接口拒绝。锁问题CPU复现并以仅锁命名空间alias恢复，科学代码/模型标签不变。RGB根因未知；129秒独立诊断在另一获配GPU完成8/8精确reset，不能据设备关联认定硬件故障。没有放宽检查、重跑真实520-step失败、覆盖旧结果或新增训练。主报告原7287569依赖已修为7291936/7292440，后续7290312不变，全部模型/评测/报告来源锁重新核对通过。

[真实进度与逐案例](alignment/policy_reference_alignment/progress_readback/development_20261124T205153Z/findings.md) · [完整学习/成本](alignment/policy_reference_alignment/training_report/CPU_7291472/findings.md) · [验证曲线](alignment/policy_reference_alignment/training_report/CPU_7291472/validation_losses.png) · [故障、最小复现与恢复](alignment/policy_reference_alignment/recovery_render_7292023/README.md)。

## 2026-11-24T20:04:04.310213+00:00 两组完整5k训练/恢复/独立审核完成，首批开发评测已提交

原7287300/7287301真实COMPLETED0:0，分别两次allocation4132+4821秒、4120+4110秒；最终CPU7287407/7287408 COMPLETED71/57秒。各5000个保留动作更新、4834次有效video FM、308训练episodes/4880不同RGB窗、每任务500次、0验证episodes进入训练。两组所有6份16/2500/5000状态仍保留完整FP32参数及AdamW/RNG，冷12501和实际物理动作恢复通过；不是只出现5000行日志。

终点对照动作FM/归一化六维MAE/验证KV KL=0.003073196/0.0120620907/2.39288604；对齐组=0.00313136034/0.0122019262/2.36386061。对齐组KL低1.2130%，MAE高1.1593%、FM高1.8926%。辅助目标仍有验证进展，不能称已平台或由loss推断控制收益。CPU7291472实际COMPLETED9秒，全部10000原始行、10验证点及5个实际GPU allocations独立核实；本轮资格+两组主训练18091GPU秒=5.025278GPUh，包含加载/验证/保存/丢弃探针，不含旧复用组、此前reference primitive、新开发评测或旧head codec资格。未按曲线改终点或选checkpoint。

开发调度7287410/7287411运行，首片clean20 GPU7291500/7291543已提交，当前尚无新增有效rollout或成功率。每组仍固定20 clean+120已暴露LIBERO10/Long Plus视觉开发案例，主报告7287569及共同起点上下文7290312原依赖保持。未运行结果保持unavailable，不混入v3正式表格，不重跑旧真实失败。两组共同从已有clean腕部定位监督的v18410k开始，不叫原始发布C0或新action head从头训练。

独立旧完整头codec资格：CPU7290758 COMPLETED124秒，GPU7290775在合格H10001218实际COMPLETED630秒。170728200个FP32可训练参数的旧v6完整状态，1,730,066,740B字节平面gzip在全新runtime冷恢复后，全部参数/AdamW/RNG的实际5001更新及更新前后8×7物理动作逐值相同。两次探针均恢复丢弃，0保留更新/新模型/rollout/Shared资产，原2.049GB文件SHA不变。仅证明这份旧完整头的格式和一个窗口；未采用新格式于当前实验，未新增完整头正式训练。内测GPU allocated峰约8.71GB只属此单窗口，不能直接与其他Slurm采样峰比较。

只读CPU7290934 COMPLETED723秒，新增4KiB–1MiB范围169691 inode/39.247GB完整SHA、0错误，2402个字节相同组的未核权限/写者上界888180224B；0合并/回收，不当容量信用。先前实际释放1.0216GB仍有效；最新dispatch实际容量见快照，保持400GB硬上限。另CPU7291376 COMPLETED12秒，真实当前关系loss对合成每视角均值/正尺度/通道旋转不敏感，而普通attention可改变。是损失可辨识范围的数值证明，不是实际策略干预或OOD根因，动作/reference及共享参数仍能间接约束这些方向。当前训练源码103/组与主报告锁保持不变。

[完整学习/成本报告](alignment/policy_reference_alignment/training_report/CPU_7291472/findings.md) · [验证曲线](alignment/policy_reference_alignment/training_report/CPU_7291472/validation_losses.png) · [原始训练曲线](alignment/policy_reference_alignment/training_report/CPU_7291472/training_losses.png) · [损失范围CPU证明](alignment/policy_reference_alignment/loss_invariance/CPU_7291376/findings.md)。

## 2026-11-24T19:03:52.541687+00:00 实际释放1.0216GB、379原路径校验通过；两组5k继续运行

原GPU7287300/7287301均仍RUNNING，最新持久新更新3700/5000与3450/5000。两组冷恢复12501已通过；本轮新增有效rollout0，成功率unavailable。第二段更新中位1.432/1.396秒，已读取前缀所有loss/gradient norm有限；不是5000完成。固定主审计→各140开发案例→主报告的原依赖不变，未扩步或修改教师/头/损失。

新增CPU7290311实际COMPLETED2秒，完整140例checkpoint SHA、protocol、任务/扰动字段核对：共同v18410k为clean20/20、Plus72/120；旧无辅助15k为20/20、66/120；旧KV.01为19/20、65/120。共同10k仅作不同续训预算的描述参照；主因果比较仍是新同样带参考的两组。独立上下文报告7290312已依赖原主报告7287569，预先锁定全部案例和来源，不改主报告源码，不额外跑rollout。不能将恢复续训丢失的分数当作新的encoder alignment收益。

CPU7290446实际COMPLETED379秒，独立审核7290528 COMPLETED8秒：9组历史冻结源码/metadata的379个路径SHA、size/UID/GID/mode/ACL/xattrs全部保留，370个重复inode原子合并，原元数据及回滚日志保留。Shared实际398690150400→397668582400B，实测净降与释放重复inode blocks均1021568000B；0唯一内容删除、0 checkpoint/主评测改变。合并后的快照共享inode及canonical mtime，原身份和mtime在manifest中保留，后续独立编辑须先复制。两组各103训练来源及主报告锁全部不变。此前0秒CPU7290434因准备阶段网络不可达、计划未生成而在任何Shared修改前失败；修正后同源重交，旧日志未删。

[共同起点上下文](alignment/policy_reference_alignment/initialization_context/historical_CPU_7290311/findings.md) · [空间独立审核](alignment/policy_reference_alignment/asset_catalog/preservation_audit_CPU_7290528/summary.json) · [当前执行](alignment/policy_reference_alignment/current_result.md)。

## 2026-11-24T18:42:37.361200+00:00 两组中点保存与真实跨节点冷恢复通过，5000步仍运行

固定2500步CPU7290220实际COMPLETED10秒，读取全部5000条真实更新和8个验证点，独立SHA/来源核对通过，图已查看。对照动作FM/MAE/KV KL=0.00307049072/0.0120542511/2.39258821；对齐组=0.00311324193/0.0121718598/2.37579638。相对对照KL−0.7018%，动作MAE+0.9757%、FM+1.3923%；当前仅表示目标学习，不能说明控制收益、平台或收敛。保留固定5000终点，训练源码两组各103项及主报告锁均未变。

两组最终审计7287407/7287408→开发调度7287410/7287411→主报告7287569的afterok依赖完整。新增有效rollout仍0，成功率unavailable；每组预锁20 clean+120已暴露Long/10 Plus视觉开发子集，不能叫完整或未见正式测试。共同v18410k包含既有clean腕部定位监督，现有784-token动作专家保留，并非发布原始C0或从头训练动作头；对照衡量新增阶段的增量。未据中点改权重/步数/案例。

[中点报告](alignment/policy_reference_alignment/learning_midpoint/CPU_7290220/findings.md) · [验证曲线](alignment/policy_reference_alignment/learning_midpoint/CPU_7290220/validation_losses.png) · [实际状态快照](alignment/policy_reference_alignment/progress_readback/20261124T184237Z/summary.json)。

## 2026-11-24T17:23:16.686496+00:00 共享v184历史与新增KV效应区分

共同v18410k含先前clean腕部定位监督：实际1250非空辅助槽，179训练episodes/六任务，冻结读出训练用、推理移除。新四格都共享这个历史；本轮alpha0/.01、beta0/1的比较仅针对新增继续训练阶段。新1000步KV目标改善而动作offlineMAE略高、区间含0，不能当OOD收益；当前5k与固定开发评测继续。

[学习曲线实测](alignment/policy_reference_alignment/learning_prefix/CPU_7288544/findings.md) · [共同起点来源](alignment/policy_reference_alignment/baseline_lineage/findings.md)。

## 2026-11-24T16:55:30.625320+00:00 固定参考约束实际进入注册参数，控制收益仍待评测

两组已实际进入主训练，原生784/8reader/现有DiT/原动作视频目标保持。common142点逐项相同，早期参考约束/对齐均改变video LoRA、bridge及action Q/V LoRA；16步原始FP32参数差不是有效B@A、BF16表示、动作或OOD收益。仍是共同初始化独立的匹配alpha0/.01、beta1对照，不是完整随机新head。

[真实更新与来源](alignment/policy_reference_alignment/current_result.md)。

## 2026-11-24T16:37:27.560806+00:00 固定C0参考与当前K/V对齐：真实训练资格完成

共同v18410k+完整AdamW；两组beta参考1、KV alpha0/0.01，原生784/原action DiT不改。真实训练mask shape4x8x8，仅有效坐标；reference detached，video LoRA与bridge梯度10/10，17原生零权重更新全状态相同，两组16完整冷恢复及teacher/reference移除实际动作不变。5000训练和控制收益尚无新结果。

[实际记录与执行链](alignment/policy_reference_alignment/current_result.md)。

## 2026-11-24T16:17:41.375269+00:00 固定参考约束下的当前V-JEPA2对齐独立对照

两组共同v18410k完整AdamW、beta固定参考1、KV alpha0/0.01。不是新教师、不是同策略动态自蒸馏、不是梯度投影、不是新动作头。保持784 tokens/8reader/原目标与clean数据；尚无新策略训练或控制收益证据。

[真实执行状态](alignment/policy_reference_alignment/current_result.md)。

## 2026-11-24T15:55:34.461427+00:00 新参考约束对照配置锁定，mask梯度CPU检查完成

新独立目录policy_reference_alignment锁定两组：C0参考系数均1，K/V系数分别0/0.01；共同v18410k+完整AdamW独立续5000计划，教师/层/784接口/动作头/LR/样本噪声顺序保持。不是从头训练完整head，不加增强/动作创新量权重，不混旧正式集。

CPU7286933实际COMPLETED0:0/109秒，原padded8维/4draws的mask loss通过有效梯度、padding/无效时刻零梯度、teacher无梯度与NaN边界检查。此前真实参考GPU80项仅NoGrad/eval通过；新训练模式、17步回归、16更新/完整AdamW冷恢复及两组5000均未运行。没有新增策略或OOD成绩；下一工作是实现并执行这些真实资格，未经门槛不启动主训练。[锁定配置与真实边界](alignment/policy_reference_alignment/README.md)。

## 2026-11-24T15:40:39.131585+00:00 真实固定C0参考80/80通过，尚无新训练或控制成绩

GPU7286476实际COMPLETED0:0/398秒，4端点×20clean窗口的普通FM80/80复现、固定共同C0参考80/80逐元素一致，student参数/buffer/注册冻结base/optimizer状态及全局RNG保持；未来RGB毒化2项通过。首次新脚本取消203秒保留，两次新资格分配合计601GPU秒。0优化器step/评分/Shared资产，不计为新策略或OOD收益。

raw summary硬编码shape7错误明确拒用；实际动态guard与固定loader证明训练padded8维/4draws，环境7维。raw未mask的全输出差异不当有效动作误差，mask后差异保持unavailable；原始source/JSON不覆盖。这是NoGrad/eval参考工具资格，训练梯度、零权重前缀、16更新及完整AdamW冷恢复仍未运行，下一步按此准入新方案。

[真实报告、报告字段纠错与下一门槛](alignment/c0_reference_primitive/gpu_check/findings.md)。

## 2026-11-24T15:19:12.998200+00:00 真实C0参考GPU验收已运行，保留一次新脚本纠错成本

GPU7286476实际RUNNING、H100/012-23/ece/ICE-coc，严格恢复模型权重已完成。固定四点/20clean窗口，0新增策略更新/评分/Shared资产，旧140报告保持。首次7286422在0测量时因发现新脚本错误batch1断言而取消，203GPU秒如实计费；已保留源码、plan和日志，新断言要求原4次diffusion重复，未修改原模型协议/案例。

训练8维（末维mask0），环境7维；新worker核心按实际item形状检查。硬编码summary shape7的元数据错误单独记录，独立报告须修正并保留原始结果；未掩盖为模型问题，也不把未mask全输出差异当控制收益。验收仍未完成。[实际计划、状态与纠错范围](alignment/c0_reference_primitive/gpu_check/README.md)。

## 2026-11-24T14:59:47.246527+00:00 后续容量只读检查完成，未准入新训练

CPU7286215实际COMPLETED0:0/111秒，全Shared观测398,327,228,928B；加假设新总资产1GB与其他512MB预留=399,839,228,928B<400GB。0Shared修改/旧资产删除。该结果是观测，不是实际预留或训练准入；后续写入必须持锁实时复查。原140评测/报告全部完成；真实C0参考GPU验收尚未实现或提交，下一步按独立范围执行，不重新补跑旧评测。

[真实容量、源码与Slurm](alignment/c0_reference_primitive/capacity_CPU_7286215/summary.json) · [下一GPU范围与未完成门槛](alignment/c0_reference_primitive/NEXT_GPU_SCOPE.md)。

## 2026-11-24T14:56:49.270988+00:00 固定5000更新与140条开发评测/报告全部完成，无OOD净收益

原最终GPU7285687实际COMPLETED0:0/1158秒，全部7分片140案例已审核；调度7284010、监督7284011和结果CPU7286116均COMPLETED0:0。高权重clean19/20、OOD65/120；0.001为20/20、65/120；匹配无新增KV20/20、66/120；共同10k20/20、72/120。高权重相对匹配6赢7输，相对低权重6赢6输；不追求正结果、不重新评测正式集或真实失败。

0.01相对0.001验证KL−1.502%、动作MAE+2.740%（58/71 episode变差），相关参数确已变化，但无控制净收益。所选高权重完整分配共4.79361GPU小时，含原失败/零策略诊断，不冒充全项目费用；旧控制复用，不计新seed。下一步为真实C0参考GPU验收，CPU小网络通过不是准入训练；新容量只读CPU7286215已提交，不删除旧资产或恢复历史hold。整体目标仍未达成。

[完整四组表、逐例/成本与下一决定](alignment/native_kv_weight_followup/current_result.md) · [英文图](alignment/native_kv_weight_followup/progress_readback/fixed_prefix_OOD120_20261124T144800Z/four_arm_success_rates.png)。

## 2026-11-24T14:41:57.318035+00:00 固定C0参考前向小型CPU原语完成，真实策略未准入

CPU7285875实际COMPLETED0:0/120秒；小网络8项状态/别名/RNG/梯度/异常检查通过，含3次合成SGD更新，0策略更新/GPU调用/rollout/Shared写入。源码按同一绝对路径核对提交前与执行后完整SHA。它只验证工具，不代表真实Cosmos/CUDA/AdamW/动作通路已通过；新GPU或训练尚未启动。

当前原140评测继续。后续任何C0参考方案仍须等待完整结果、真实模型资格与400GB容量；旧hold/增强不恢复。[CPU原语的真实边界与全部回执](alignment/c0_reference_primitive/README.md)。

## 2026-11-24T14:30:08.871110+00:00 OOD前100已审核：高权重61/100、低权重62/100、匹配64/100

新增累计120/140条有效评测；高权重clean19/20，其余三组20/20。固定OOD前100/120，高权重61/100、低权重62/100、匹配无新增KV64/100、共同10k69/100。相对匹配3新增成功/6失去成功，相对低权重4/5；仍无净收益。高权重三类光照33/36、背景10/32、传感器18/32，前缀不等同完整Plus或新正式测试。

原GPU7285369实际COMPLETED0:0/815秒，20案例和原严格reset/IPC审核通过；最后原GPU7285687已实际RUNNING，调度7284010/监督7284011运行。剩余20个固定OOD，不重跑真实失败、不改权重/教师/头/LR或新增训练。

已完成前缀评测7210GPU秒（含失败842秒与诊断449秒），训练8889秒，所选已完成分配合计4.47194GPU小时，不计未完成分配、复用控制或旧研究。[全部逐案例/来源和费用](alignment/native_kv_weight_followup/progress_readback/fixed_prefix_OOD100_20261124T142906Z/findings.md) · [旧机制与实际状态核对](alignment/native_kv_weight_followup/prior_method_review/findings.md)。

## 2026-11-24T14:21:31.642621+00:00 旧方法只读核对完成，未恢复历史hold或增强

核对已有终态记录而非README计划快照：v123旧DINO投影OOD67/120、限幅62/120，描述区间含零；v126未来噪声一致性61/120、匹配65/120。v72实际到10k后hold，不是20k已完成；其anchor为视觉读出监督。不同历史配方不混入当前四组表。v370生产7238640/另一历史7241684仍JobHeldUser，不释放；取消的v417不冒称已训练失败，旧Plus外观训练配方不复用。

本次0新训练/GPU申请/rollout/Shared写入，当前7285369固定评测继续。[关键机制、实际状态与来源SHA](alignment/native_kv_weight_followup/prior_method_review/findings.md)。

## 2026-11-24T14:15:17.537395+00:00 OOD前80已审核：高低权重46/80，匹配对照48/80

新增累计100/140条有效评测，clean19/20（其余三组20/20）；固定OOD前80/120，0.01与0.001均46/80（57.5%），匹配无新增KV48/80（60%），共同10k53/80（66.25%）。相对匹配3新增成功/5失去成功，相对0.001为4/4；相同总分不代表逐案例结果相同，仍无可信净收益。高权重光照25/28、背景8/28、传感器13/24，是前缀而非全120或完整Plus。

原GPU7284625实际COMPLETED0:0/1115秒，原reset/IPC与20案例审核通过；较慢启动未改worker或重启，一次只读CPU观察未得到进程映射，不作为原因解释。下一原流水线GPU7285369已实际RUNNING，调度7284010/监督7284011运行；剩余40个固定OOD继续，不改因素、不新增训练或重跑真实失败。

本前缀评测含失败842秒/零策略诊断449秒共6395GPU秒，训练8889秒，所选已完成分配合计4.24556GPU小时；尚未完成分配、复用控制和其他研究排除。[全部逐案例配对及真实费用](alignment/native_kv_weight_followup/progress_readback/fixed_prefix_OOD080_20261124T141416Z/findings.md)。

## 2026-11-24T13:59:59.052103+00:00 完整5000步终点参数差异CPU实测完成

CPU7284885实际COMPLETED0:0/46秒，四个已有checkpoint的336个FP32张量/8,160,256参数读取并核对指纹，0模型/仿真/GPU调用、0训练或Shared写入。相对匹配原生15k，video LoRA数学B@A差值/原生自身更新范数：0.001为9.48%、0.01为97.01%；bridge原始参数对应8.90%/72.65%。不能再把未观察到控制收益简单归结为对齐完全未改变模型。

上述是完整训练轨迹差，包含主loss与AdamW交互，不是单独辅助梯度、整个视频主干变化百分比、BF16表示变化或控制贡献。固定140条评测继续；不据此新增训练、加权或修改方法。[原始数据、中文解释与限制](alignment/native_kv_weight_followup/parameter_readback/interpretation.md)。

## 2026-11-24T13:46:28.026191+00:00 OOD前60已审核：高低权重35/60，匹配对照36/60

新增累计80/140条有效评测，clean19/20（其余三组20/20）；固定OOD前60/120，0.01与0.001均35/60，匹配无新增KV36/60，共同10k41/60。三类各20个案例：高权重光照18/20、背景7/20、传感器10/20。相对匹配1新增成功/2失去成功，相对0.001为1/1，未证明OOD净收益；仍是单seed已暴露开发子集。

原GPU7284009实际COMPLETED0:0/983秒，严格reset/IPC和逐案例审核通过；下一原流水线GPU7284625实际PENDING，调度7284010/监督7284011运行。剩余60个固定OOD，不重复真实失败、不改模型因素/终点或案例。前缀评测含失败842秒及诊断449秒共5280GPU秒，训练8889秒，所选已完成分配合计3.93583GPU小时；不包含未完成分配、复用控制或旧研究。

[真实逐案例配对与成本](alignment/native_kv_weight_followup/progress_readback/fixed_prefix_OOD060_20261124T134504Z/findings.md) · [既有clean验证逐episode分析](alignment/native_kv_weight_followup/validation_readback/CPU_20261124T134331Z/findings.md)。

## 2026-11-24T13:44:24.931881+00:00 已有clean验证逐episode分析完成：较强对齐动作误差普遍上升

新CPU分析只读取锁定终点的142个验证窗口/71个episode，六组预先固定配对，0训练/模型/仿真/GPU调用，不选checkpoint、不使用OOD输入。权重0.01相对0.001 MAE+2.740%，58/71 episode增加；相对匹配原生15k MAE+2.688%，53/71增加。已有平均动作误差退化不只是少数窗口拉高；这不是闭环成功率或多训练seed显著性，不能用作已证明的OOD因果解释。固定140条开发评测继续，不改变任何因素。

[全部指标、逐窗口差值与固定分析协议](alignment/native_kv_weight_followup/validation_readback/CPU_20261124T134331Z/findings.md)。

## 2026-11-24T13:35:34.679064+00:00 恢复分配原严格reset/IPC全部通过，真实计分中

GPU7284009实际RUNNING；该分配4次canonical reset逐字段/图像精确，IPC的8×7物理动作逐字节一致，worker进入scoring。调度7284010与监督7284011运行。该结果证明本次执行资格，不证明历史渲染差异根因，也不算新任务成功。原模型/方法/83科学源码、固定案例和随机数规则保持；此前60条审核结果保留，80个OOD仍待完整执行和审核，不因中途结果调参或重跑真实失败。

[实际reset、IPC和Slurm凭据](alignment/native_kv_weight_followup/progress_readback/qualified_scoring_20261124T133534Z/observation.json)。

## 2026-11-24T13:16:46.901130+00:00 零策略诊断16/16通过，原OOD评测请求在合格节点恢复

实际诊断7283401 COMPLETED0:0/449秒，A/B原环境与C/D固定Python hash均4/4 canonical精确；对应31场景数组、编译XML、GL一致。没有复现原差异，不支持hashseed解释；根因仍未知，不改生产随机设置。16次reset不是任务rollout。原失败842秒与449秒诊断都真实计费，不记策略失败。

新GPU7284009当前PENDING，ICE/coc/H100、指定已测试012-18节点、保留原8CPU/96G/40分钟；新分配仍须完整原reset/IPC验收。调度7284010/监督7284011已RUNNING，资源入口及原body SHA另存，83科学源码保持不变。只提交剩余shard3–6，已有60有效结果不重复；80OOD尚未完成，不新增训练或改方法。

现有效clean19/20、OOD前40为24/40（匹配/0.001均24/40），整体收益仍未证明。已完成本前缀及基础设施4297秒+训练8889秒=3.66278GPU小时，当前未完成分配费用保持未完成。

[完整实测诊断、恢复入口与实际费用](alignment/native_kv_weight_followup/renderer_reset_diagnosis_7282829/README.md)。

## 2026-11-24T12:46:30.279813+00:00 第三批OOD再次零动作reset失败，零策略GPU诊断PENDING

原GPU7282829在同一010-30节点的另一GPU分配上canonical RGB失败，物理状态/proprio/指令逐值一致，0策略执行；471秒费用和原路径错误记录保留。此前该节点另一分配已通过并产生有效20例，所以节点排除本身未解释原因。调度7282391与监督7282392均已因终态退出，不再标running。

现有60有效结果不变：clean19/20、OOD前40为24/40（匹配及低权重也24/40），剩余80OOD未执行。实际新诊断7283401为PENDING，同一H100上四个独立进程检查继承环境/固定Python hash，0模型加载/动作推理/训练；四条件结果未测保持unavailable。原canonical gate、案例及83科学源码不变，未据中途成绩改参数。

两次失败累计842GPU秒，不计策略失败。已完成前缀及失败费用3848秒+训练8889秒=3.53806GPU小时，诊断与后续未完成费用不填。只读报告所有计数和逐例配对复现，新增来源快照可追溯。

[实际失败、图像对比、诊断方案与费用](alignment/native_kv_weight_followup/renderer_reset_diagnosis_7282829/README.md)。

## 2026-11-24T12:14:36.556834+00:00 OOD前40已审核：新旧两权重和匹配对照均24/40，下一批PENDING

新增累计60/140条有效评测：clean19/20（0.001、匹配对照和共同10k均20/20）；固定OOD前40/120，新0.01为24/40（60%），0.001及匹配对照也均24/40，共同10k为29/40。相对匹配及低权重均1新增成功/1失去成功，没有净收益；仍只是单seed已暴露开发前缀，不称完整Plus或最终OOD结论。

恢复GPU7282390实际COMPLETED0:0/1119秒，原严格reset/IPC及20条逐案例审核通过；原失败7282034的371秒保留，不混作策略失败。下一GPU7282829当前PENDING，恢复调度7282391与监督7282392继续，剩余80OOD固定案例。83科学源码及另外记录的节点排除wrapper保持；不改参数、加训练或挑案例。

实际已完成前缀评测3377GPU秒（含失败371秒），训练相关8889秒，所选已完成分配合计3.40722GPU小时；不含正在排队/运行的后续分片、复用对照或其他旧研究。只读通用汇总已在真实20/40前缀执行，旧20前缀四组计数/逐例配对完全复现，0新增GPU调用或训练。

[全部计数、逐案例CSV、费用及源码快照](alignment/native_kv_weight_followup/progress_readback/fixed_prefix_OOD040_20261124T121325Z/findings.md)。

## 2026-11-24T12:02:35.161827+00:00 恢复GPU精确reset与IPC均通过，OOD实际scoring继续

替代GPU7282390在010-30 H100实际RUNNING，原四次canonical初始化逐字节一致、进程间物理动作逐字节一致；worker进入实际scoring，调度7282391/监督7282392运行。全部检查与83原科学源码未变，恢复入口wrapper SHA另核对。已有40有效案例保持，剩余100OOD继续原计划；新分片尚未审核，不能把恢复资格通过算作新增成功。

原GPU7282034的0动作图像检查失败、原路径日志/数组及371GPU秒费用保留；原始差异根因尚未确定。本次操作恢复不计为alignment方法贡献，也未重跑真实策略失败。

[实际恢复资格与完整失败记录](alignment/native_kv_weight_followup/renderer_reset_recovery_7282034/README.md)。

## 2026-11-24T11:54:54.466762+00:00 第二批OOD零动作reset失败已归档，恢复作业已提交

原GPU7282034在010-20节点canonical初始RGB检查失败，物理状态/proprio/指令逐值一致，尚未加载策略、0scored rollout；371GPU秒计入基础设施成本，不记策略失败。失败图像差异为外部5.33%/腕部2.11%的RGB元素，不能忽略；根因尚未确定。旧日志和失败运行目录保持原路径，已有40有效结果保留。原调度7281203/监督7278371均FAILED并归档。

实际新提交GPU7282390（已RUNNING，H100/010-30节点）、调度CPU7282391/监督CPU7282392（运行）。只增加该节点排除，复用原GPU入口、模型、140案例和全部严格reset/IPC/动作检查；恢复入口wrapper另记SHA，83原科学源码不变。本地0GPU范围fixture通过，不重复已完成shard0/1；新的GPU资格仍待验明，不能提前写恢复成功。原6个资格/训练/审核ID保留。

当前已审核仍clean19/20、首批OOD16/20（匹配及低权重17/20），剩余100OOD未完成，不续训或改参数。

[实际错误、像素对比、恢复入口与提交凭据](alignment/native_kv_weight_followup/renderer_reset_recovery_7282034/README.md)。

## 2026-11-24T11:39:42.072557+00:00 首批OOD20已审核：16/20，对照均17/20；下一批运行

本轮已审核40/140条：clean19/20（对照和0.001均20/20）；固定OOD前20为16/20（匹配无新增KV及0.001均17/20）。首批OOD光照8/背景8/传感器4，不是全部120或完整Plus。相对匹配和低权重，OOD0新增成功/1失去成功plus_t01_c1_v0_i07；clean失去clean_t05_i08。保留原失败，不重跑。

原GPU7281640实际COMPLETED0:0/1020秒；下一GPU7282034实际RUNNING，调度7281203及监督7278371运行。剩余100旧Plus开发案例继续固定计划；83科学源码SHA不变，没有依中途成绩改因素、续训或挑案例。当前未证明整体OOD收益，目标仍未完成。

[完整首批表格、逐例配对及作业凭据](alignment/native_kv_weight_followup/progress_readback/OOD20_verified_20261124T113942Z/findings.md)。

## 2026-11-24T11:22:21.515504+00:00 新权重clean20审核完成：19/20；原OOD作业已运行

新权重0.01固定终点clean为95%（19/20），GPU7281258实际COMPLETED0:0/867秒，20案例、checkpoint、protocol逐条审核通过。同预算无新增对齐与0.001均20/20；新失败clean_t05_i08保留，不重跑。这里只是单训练seed/20例已暴露开发集差异，不扩大为因果或普遍显著性。

原首批OOD_GPU7281640短暂配额等待后已实际RUNNING，COE/ece/H100，CPU调度7281203与监督7278371继续运行。剩余固定120旧Plus开发案例尚无审核成绩，继续原计划，不根据clean结果改教师/头/LR/权重、加步数或选中途checkpoint。83科学源码SHA保持。

[clean完整结果与真实OOD状态](alignment/native_kv_weight_followup/progress_readback/clean20_verified_20261124T112221Z/findings.md)。

## 2026-11-24T11:06:47.836306+00:00 第一批固定clean开发评测GPU已运行，成绩未出

独立审核7273786/87/88均COMPLETED0:0，完整5000更新与checkpoint/FP32参数/AdamW/RNG验明，训练/验证曲线已生成。CPU调度7281203和监督7278371运行；第一批GPU7281258已真实RUNNING，ICE/coc/ece、H100一张、8CPU/96G，对应固定20clean案例。尚无完成shard或新成功率；后续固定120个旧Plus开发案例，不把GPU启动当完成。

评测plan `92e29a277cfd46f0d11ae9fa0aca98f55e211e214b9f7fcd08bf0469967c3884`，checkpoint `ce65a58eda7216223ea9ac2eb0504f7f89c7dc4112a3bca05311748d19ed85c5`。全部140案例与原contract一致，83科学源码SHA不变；只用clean LIBERO-10训练，旧控制按固定协议复用，不计新seed，不混入旧v3正式表。

[真实评测启动/固定清单凭据](alignment/native_kv_weight_followup/progress_readback/development_started_20261124T110647Z/observation.json) · [完整学习曲线](alignment/native_kv_weight_followup/learning_review/CPU_7273788/learning_progress.md)。

## 2026-11-24T11:04:29.612324+00:00 全部独立审核和曲线完成，开发评测调度运行

CPU7273786、7273787、7273788均实际COMPLETED0:0，分别267/10/15秒。完整5000次同序更新、308训练episodes/4880窗口、分段checkpoint、完整FP32参数/AdamW/RNG及实际冷恢复均验明；83科学源码SHA不变。现有动作头和784-token保留，只改变辅助权重，不是从头训练完整action head。

实际训练相关8889GPU秒=2.46917GPU小时，包含资格1109秒、首段3665秒、CUDA失败105秒和末段4010秒；不冒充全项目费用或后续评测费用。训练原始点和全部固定验证点已生成曲线。0.01比0.001最终验证KL−1.502%、动作MAE+2.740%，这些不是控制成功率。

监督7278371已在真实前置完成后提交CPU7281203，现RUNNING。固定20clean+120已暴露Plus开发清单不变；截至本记录尚无新增闭环结果，不把调度运行当作rollout完成，也不启动额外训练或按中途结果选checkpoint。旧v3/v4和原低权重结果保留。

[实际审核/成本凭据](alignment/native_kv_weight_followup/progress_readback/CPU_audits_completed_20261124T110429Z/observation.json) · [完整学习曲线](alignment/native_kv_weight_followup/learning_review/CPU_7273788/learning_progress.md)。

## 2026-11-24T10:57:55.762696+00:00 固定5000更新与GPU保存恢复完成，独立CPU审核中

原GPU7273785实际COMPLETED0:0，最后分配4010秒；此前首段3665秒和CUDA初始化失败105秒须一并计费，不能只报最后一段。新增5000次保留更新已全部完成，308训练episodes、4880不同窗口。全局15000 checkpoint已保存91,007,425B，SHA `ce65a58eda7216223ea9ac2eb0504f7f89c7dc4112a3bca05311748d19ed85c5`。GPU内完整参数/AdamW/RNG和动作恢复通过，跨分配实际12501逐值验收通过。83科学源码SHA保持不变，教师/头/LR/数据/噪声/原生784-token与冻结终点未改。

固定验证142窗口/71episodes；辅助20窗口/10episodes。同预算0.001→0.01：actionFM0.003106715→0.003180603（+2.378%），MAE0.012054923→0.012385240（+2.740%），原始KL2.390258014→2.354348707（−1.502%）。辅助拟合变化不能直接作为控制收益。独立CPU7273786运行，7273787/7273788待依赖，监督7278371运行；终点尚未通过全部CPU审核，固定20clean+120旧Plus开发评测尚未运行。

新保存时程序已执行原持锁额度检查；此前只读Shared快照398,194,906,624B及含预留399,134,703,872B不冒充保存后的当前du。没有删除旧资产或重跑旧v3正式评测。

[实际终点与来源凭据](alignment/native_kv_weight_followup/progress_readback/endpoint_gpu_completed_20261124T105755Z/observation.json)。

## 2026-11-24T09:56:07.261539+00:00 第二段真实冷恢复通过，原5000步实验继续运行

原GPU7273785在ICE/coc的H100节点compute-node实际RUNNING（Restarts2，4CPU/96G）。CUDA检查、C0暂存和模型加载均通过；已加载12500 checkpoint，实际更新12501的loss记录和完整参数/AdamW/RNG摘要与上一分配预存探针逐值一致。83项冻结科学源码SHA一致，没有从头训练、放宽容差或修改方法。

本次观测实际已写至全局12524，即本轮累计2524/5000保留更新；这不是5000完成。原CPU审核7273786–7273788仍等依赖，监督7278371运行；固定20 clean+120旧Plus开发评测尚未运行。已有低权重完整结果仍20/20 clean、65/120 OOD，对照66/120，不能据当前loss变化宣称新收益。

[真实冷恢复与Slurm凭据](alignment/native_kv_weight_followup/progress_readback/cold_resume_20261124T095607Z/observation.json)。

## 2026-11-24T09:46:10.504359+00:00 真实完整头编码成本已CPU测量，未采纳格式或启动新训练

CPU7278803实际COMPLETED0:0/359秒。旧v6完整170,728,200可训练参数状态（动作及bridge167,287,560）原文件2,049,511,589B；普通gzip3为1,890,672,022B，字节平面重排+gzip3为1,730,066,740B。CPU解码后参数/dtype/shape/AdamW/RNG逻辑值哈希完全一致，原checkpoint文件SHA不变；这是RAM大小测量，0Shared新资产/0GPU/0新更新/0rollout。

新的编码不保留原archive字节布局，实际完整模型GPU冷恢复/下一步尚未验明。用已有Shared快照再加单份状态与其他512MB预留已400,436,973,364B，尚不含当前剩余资产和原子保存副本，因此没有据此启动完整头新训练或改当前格式。当前0.01分支仍2500已保存、原7273785在ICE/coc等待，新7278371监督运行；5000和新140评测未完成。

[实际完整头大小与容量边界](alignment/checkpoint_codec_feasibility/full_action_head/README.md)。

## 2026-11-24T09:23:15.893021+00:00 同一主训练请求改用已授权ICE/coc，新监督器已运行

原GPU7273785仅在PENDING且核对UID/ece/本项目命令后从coe-gpu/coe-ice迁到ice-gpu/coc-ice；Slurm已接受，ID/Restarts2/4CPU/96G/实际01:22:00和2,500步checkpoint不变，0新GPU请求。该队列当时本用户无运行GPU，且有处于MIXED+PLANNED状态的H100空闲计数（CUDA可用性仍须在真实分配中检验）；不保证即刻获配，当前PENDING（Priority）。没有改其他项目作业或使用未授权QOS。

旧监督CPU7277917会将主请求自动迁回COE，已只替换本项目这一监督器：先归档、核验取消终态和锁释放，原监督代码加明确主请求豁免wrapper；新CPU7278371真实RUNNING。双份代码SHA与本地0Slurm调用scope检查保留；所有原六阶段ID、终态/依赖/额度重试逻辑保持。83科学源码及方法因素、原5000终点/140开发案例均未改。实际跨分配恢复和第2501更新仍待验收，新闭环成绩仍空。

[迁移与真实监督证据](alignment/native_kv_weight_followup/ice_queue_preference_recovery/README.md)。

## 2026-11-24T09:07:35.738742+00:00 CUDA初始化失败已归档、同ID恢复；731MB保全已真实完成

原GPU7273785第二次分配在011-28节点CUDA初始化失败，105秒、退出1:0，尚未进入segments模块或加载模型，0新增更新；2,500步checkpoint及全部83源码保留。已成功requeue同一ID（Restarts2），排除该节点并保留历史010-25/013-3排除列表；原三个CPU审核依赖重新挂接。当前PENDING（Priority）、4CPU/96G，实际TimeLimit01:22:00处于原75–90分钟范围。跨分配第2501实际更新仍未验收，不能写5000完成。

旧监督CPU7274045因正确检测失败而退出，错误/源码/状态归档；相同代码的新CPU7277917已RUNNING。没有新GPU作业或从头训练，也没有改教师、权重、LR、数据、噪声、动作协议或容差。旧失败JSON是历史记录，当前状态以新监督器的实际Slurm及tail_status为准。

空间保全CPU7277756已COMPLETED0:0/324秒：71组旧初始观察重复数据的4,402原路径、全部SHA和UID/GID/mode/ACL/xattrs前后核验，4331重复inode改硬链接，0独有内容删除。真实Shared398,925,985,280→398,194,906,624B，节约731,078,656B；原每路径mtime归档，合并后共享规范mtime，不宣称全部元数据未变。只处理旧v100–350评测NPZ，正式/增强/当前资产与checkpoint均排除，训练数据划分未变。

[真实CUDA失败与恢复](alignment/native_kv_weight_followup/cuda_initialization_recovery/README.md) · [空间保全完整证据](alignment/storage_preservation_20261123/initial_observation_preservation/README.md) · [当前2500验证曲线](alignment/native_kv_weight_followup/progress_readback/validation_12500/early_validation.png)。

## 2026-11-24T08:41:47.820373+00:00 教师背景诊断已存在：复用完成证据，未追加GPU

只读核对了旧v102的120个静态起点配对和v511的40个真实历史片段背景配对；7个原Slurm作业均COMPLETED0:0。教师并非严格背景不变：静态背景patch cosine中位外部0.7458/腕部0.6634；动态相对背景漂移较原生小，但时序方向保持较弱。已有证据不能证明策略失败因果，也不支持直接扩大未来动态监督或修改标准化。没有重新编码、训练、render或计分。

本轮固定0.01仍待原作业7273785第二次分配，2500已保存，CPU4资源override已记录；5000与新140评测未完成。继续同一实验，不追加重复教师诊断，83科学源码不变。[现有教师证据与全部来源SHA](alignment/native_kv_weight_followup/teacher_existing_evidence/README.md)。

## 2026-11-24T08:33:45.249859+00:00 原第二段待运行请求适配4CPU碎片；数值冷恢复验收仍必需

原作业7273785（2500步已保存、Restarts1）仅在PENDING且核对用户/ece/本项目命令/目录后，CPU6→4、CPUsPerTask4、MinCPUsNode4；96G、H100一张、75–90分钟和合法QOS保持，未新增GPU请求或动其他项目。实际010-15节点当时余4CPU+1H100，增加可利用组合，不保证立刻获配。当前PENDING（Priority）。

模型/教师/层/损失/精度/LR/样本及噪声顺序/原5000终点与140案例不变，83份source SHA一致；Torch/OMP仍8线程。原SBATCH6CPU声明保留，实际override另记。旧4CPU评测固定chunk不等于训练普遍等价；新worker必须通过原有完整参数/AdamW/RNG、动作和第2501实际更新逐值验收，未通过不继续或放宽容差。无新增闭环成绩。

[准入、实时资源与实际更新证据](alignment/native_kv_weight_followup/second_allocation_cpu_fragment/README.md)。

## 2026-11-24T08:21:05.793166+00:00 首2500更新已保存并原地恢复；第二次GPU分配等待中

候选累计2500保留更新（资格16+首段2484），全部步骤/样本/权重/有限loss和梯度核对通过；2485个不同窗口、308训练episodes、每任务250次更新。第2501步边界探针已丢弃，不额外计作保留训练。保存checkpoint90,714,997B，压缩SHA已独立重读核验；原地完整参数/AdamW/RNG及动作恢复一致。状态摘要`6f9c46b95ab51d90548a024094b63921683898999e64c6eef26675794121a0dc`。

同一原作业7273785首段实际3665秒，按计划自requeue，当前PENDING（Priority），Restarts1；没有新增GPU作业或重做前2500步。日志中的CANCELLED DUE TO JOB REQUEUE是计划中的allocation结束，不是模型失败。跨分配恢复及实际第2501更新还未验收，不能提前写完成。CPU7274045继续运行监督后续链。

2500步实际验证：对低权重同预算点，KL2.390943766→2.371138310（−0.828%），动作FM0.003083071→0.003121727（+1.254%），MAE0.012088669→0.012273391（+1.528%）。辅助20窗口/10episodes均改善；动作MAE按71episodes均值21改善、50变差。辅助目标改善未转化为已证控制收益，新权重仍无rollout。继续固定5000终点和140开发案例，不改教师/头/LR/权重或挑中途checkpoint。

保存前真实Shared398,835,269,120B、自己的181,486,592B；含剩余本轮700MB和其他512MB预留的预计399,865,782,528B<400GB。此为保存前观测，不假称当前du；旧文件未删除，保存时强制复查cap。

[完整2500验证与原始拆分](alignment/native_kv_weight_followup/progress_readback/validation_12500/findings.md) · [当前验证曲线](alignment/native_kv_weight_followup/progress_readback/validation_12500/early_validation.png) · [实际保存与恢复凭据](alignment/native_kv_weight_followup/progress_readback/first2500_saved.json)。

## 2026-11-24T07:47:28.230759+00:00 新增1000步验证已实际完成：KL改善、动作误差略升

固定0.01实验已完成预定第11000步离线验证。对同样新增1000步的0.001分支：KL2.392589545→2.382377601（−0.427%）；动作FM0.003059392→0.003077681（+0.598%），动作MAE0.012047942→0.012110931（+0.523%）。所有20个辅助验证窗口/10episodes的KL均降低；动作MAE按episode均值26改善、45变差。不能把辅助loss降低当作控制收益，也不把本小幅动作误差变化直接当闭环成功率。

前1000次训练更新按冻结顺序/权重及有限值全部核对，访问全部308个训练episodes、1000个不同窗口，每任务100次更新；不是1000个独立示范。动作验证142窗口/71episodes与训练独立，教师KL仅20窗口/10episodes。当前GPU7273785继续RUNNING；新权重尚无rollout，继续固定5000终点和原140开发评测，不中途改因素或选有利checkpoint。旧v3正式结果不动。

[真实中途指标与逐窗口/episode配对](alignment/native_kv_weight_followup/progress_readback/validation_11000/findings.md) · [已测验证点图](alignment/native_kv_weight_followup/progress_readback/validation_11000/early_validation.png) · [完整随机头旧结果补充](alignment/native_kv_weight_followup/full_head_history/README.md)。

## 2026-11-24T07:38:47.449156+00:00 随机动作头历史补充核验完成，当前训练不变

旧v6确实训练过完整随机初始化动作模块及多层bridge，动作侧167,287,560参数，另video LoRA3,440,640；原生DiT内核151,922,176只是动作模块的一部分。无对齐基线完成过5000更新，在原四任务clean开发集0/4；当时5k完整OOD未运行。后来v111/v112的654万参数/20k/18-20clean是另一条路线。准确未完成项是“尚无控制充分的完整随机头配对对齐研究”，不能误写成“从未训练完整头”。

本次CPU7275133只读核验实际2.0495GB checkpoint完整SHA/参数表/optimizer与RNG及原Slurm/metadata，COMPLETED0:0/12秒。初次只读统计断言失败7275086已归档，未影响训练；旧文件/协议不改。当前固定0.01训练7273785真实RUNNING，已超过750新增更新，尚无新闭环结果；83科学source hash不变。

[三条路线及完整证据](alignment/native_kv_weight_followup/full_head_history/README.md)。

## 2026-11-24T07:18:20.477175+00:00 0.01分支通过GPU与独立CPU资格；5000步训练已真实获配

GPU7273783已COMPLETED0:0（1109秒），独立CPU7273784已COMPLETED0:0（13秒）。两个分支各16次保留更新、完整参数/AdamW/RNG冷恢复、恢复后动作和下一步逐值一致、无新增对齐的原生前17步一致均已验明。教师未进入执行策略。

原定训练7273785已在H100节点compute-node真实RUNNING，6CPU/96G/coe-gpu+coe-ice；之前运行分钟上限排队是历史状态。保留同一原请求，没有重复提交或修改其他项目作业。当前处于加载/初始验证，不能称5000更新已完成。新权重暂无rollout；旧0.001完整结果仍clean20/20、OOD65/120，对匹配66/120没有可信收益。[资格与实际分配凭据](alignment/native_kv_weight_followup/submission_recovery/qualification_passed_main_running.json)。

## 2026-11-24T07:13:09.508649+00:00 完整140条已完成；单因素权重后续正在GPU验收

| 设置 | clean | 已暴露LIBERO-Plus开发子集 |
|---|---:|---:|
| 共同v184 10k | 20/20（100%） | 72/120（60.0%） |
| 匹配无新增K/V对齐15k | 20/20（100%） | 66/120（55.0%） |
| K/V对齐0.001、15k | 20/20（100%） | 65/120（54.2%） |

原定新增5000更新、checkpoint/完整AdamW/RNG恢复和140条评测均已完成；最终CPU报告7266430已COMPLETED。相对匹配对照4例新增成功、5例失去成功，净−0.83个百分点，没有可信额外收益。光照35/40、背景11/40、传感器19/40；这是一个训练seed、已暴露的LIBERO-10/Long视觉开发子集，不是完整Plus或未见最终测试。无新增对齐的继续训练也低于共同起点，不能把全部退化归因于对齐。

唯一已预登记后续只改辅助权重0.001→0.01：独立恢复同一v184权重及完整AdamW，原生784-token、现有动作DiT、教师/层/学习率/clean数据与噪声顺序不变。独立CPU准入7273886已完成，预计整个共享空间399,865,782,528B<400,000,000,000B。GPU7273783真实RUNNING，两个分支均已执行16次更新，但冷恢复及17步原生前缀资格尚未审核；5000步GPU7273785仍PENDING依赖。不能把资格步数或排队当作正式训练完成。

原launcher7270413曾因CPU提交数上限失败；错误和旧源码均保留，已有六个作业ID保留，只修复资格依赖。CPU7274045正在合法额度内等待并只补交尚未提交的后续评测/报告阶段，不重新训练旧模型。mocked CPU重试测试全部通过，不代表GPU资格。所有旧结果与正式协议保留，训练不使用Plus或增强。

[完整结果与逐例得失](alignment/native_kv_alignment_followup/results_review/CPU_7266430/findings.md) · [训练曲线](alignment/native_kv_alignment_followup/learning_review/CPU_7262994/learning_progress.md) · [单因素后续](alignment/native_kv_weight_followup/README.md)。

## 2026-11-24T06:11:51.193550+00:00 前100个OOD已完成：62/100，匹配64/100；仅剩20

GPU7272380已COMPLETED0:0/841秒，原控制器完成20条逐例审核；累计原顺序前100：新KV62/100、匹配无新增KV64/100、共同10k69/100。对匹配2胜4负，当前没有收益证据；不是完整各类40case或完整Plus，最后20未完成。clean此前三者均20/20。

最后原作业7272894已在compute-node真实RUNNING，实际8CPU/96G/00:40:00；观察到已运行后没有做CPU/时间更新或重投。后续0.01独立权重实验仍0GPU训练，严格等待全部140及报告、实际容量准入。

[前100完整得失与来源](alignment/native_kv_alignment_followup/development/partial_reviews/first100/findings.md) · [最后请求观察及未改动记录](alignment/native_kv_alignment_followup/evaluation_cpu_fragment/last_shard_resource_7272894.json)。

## 2026-11-24T05:55:10.181706+00:00 原定前80个OOD已完成：46/80，匹配48/80；还剩40

GPU7271796已真实COMPLETED0:0，4CPU共1232秒，原控制器已逐case审核完整20条。本原顺序前80汇总为新KV46/80、匹配无新增KV48/80、共同10k53/80；对匹配2胜4负，当前没有额外收益证据。类别分母分别28/28/24，只是开发前缀，不是完整各类40或完整Plus。clean此前三者均20/20。

下一片7272380已在compute-node真实RUNNING，实际8CPU/96G/80分钟；没有为统一资源而修改或重投这个运行中作业。剩40个固定OOD尚未完成。0.01独立权重实验仍0GPU训练，继续等待原完整140及结果报告，数据/模型/案例/科学source52和后续source83均未改。

[前80真实配对、所有得失与来源](alignment/native_kv_alignment_followup/development/partial_reviews/first080/findings.md) · [下一片真实分配及保留原配置](alignment/native_kv_alignment_followup/evaluation_cpu_fragment/next_original_8CPU_already_running_7272380.json)。

## 2026-11-24T05:28:51.745588+00:00 前60个OOD已完成：35/60，匹配36/60，共同起点41/60

GPU7270767已COMPLETED0:0/840秒/4CPU，原调度器逐例审核了本片20条；新只读汇总器亦已核验原顺序前60案例/三个checkpoint与协议/真实Slurm完成和完整得失清单。新KV35/60、匹配无新增KV36/60、共同10k41/60；对匹配1胜2负，净-1例，尚无额外OOD收益。本前缀只含任务0–4，各类20case，不当作全120或完整Plus。剩余60未完成；clean仍20/20。

4CPU分片14分钟不是CPU速度因果比较，case和I/O条件不同；还复用现有IPC记录核对同一训练current/seed7，8CPU与4CPU下该固定8×7物理动作SHA完全相同，不能扩大为所有输入等价。下一原请求7271796已按真实4CPU完整验收依据改4CPU/MinCPU4/96G/45–60分钟，未重投或改模型/case。后续0.01训练仍等待完整140及报告。

[真实前60逐例配对与来源](alignment/native_kv_alignment_followup/development/partial_reviews/first060/findings.md) · [已有4vs8固定动作核对](alignment/native_kv_alignment_followup/evaluation_cpu_fragment/existing_IPC_four_vs_eight_exact.json)。

## 2026-11-24T05:14:30.933412+00:00 4CPU实际严格部署检查通过，原OOD分片正在计分

GPU7270767真实RUNNING；原四重置exact、C0 fixture、IPC物理动作bitwise以及固定15k checkpoint/fingerprint均通过，持久状态scoring。当前快照记录3条trial，整片20尚未完成/审核；已出现的真实520step失败保留，不为提高分数重跑。4CPU完整分片耗时仍未知，不能由部署fixture宣称全面4vs8数值等价或更快。

完整已审核结果仍clean20/20、前40OOD24/40；剩80尚未完成分片审核。下一权重实验仍0GPU训练，等待原全部140及报告。科学源码/模型/案例/RNG不变。

[真实4CPU部署与捕获快照](alignment/native_kv_alignment_followup/evaluation_cpu_fragment/four_core_deployment_verified.json) · [当前已审核子集](alignment/native_kv_alignment_followup/development/first40_OOD_findings.md)。

## 2026-11-24T05:09:40.039139+00:00 原GPU7270767已真正获配H100/4CPU，正初始化

同一个原定OOD分片3请求已RUNNING于compute-node，实际4CPU/96G、TimeLimit01:00:00；授权H100 preflight通过。尚未完成四重置、C0/checkpoint/IPC及20case计分，不能称4CPU等价验收或评测完成。此前PENDING是历史状态。

已有结果仍clean20/20、前40OOD24/40（匹配24/40，共同10k29/40），后80尚未完成；原140固定清单、case/RNG/模型/动作协议不改。后续0.01训练仍等待完整报告与容量准入。

[真实分配凭据](alignment/native_kv_alignment_followup/evaluation_cpu_fragment/actual_four_CPU_GPU_start.json) · [已完成子集](alignment/native_kv_alignment_followup/development/first40_OOD_findings.md)。

## 2026-11-24T04:55:23.648697+00:00 仅修正原待运行评测的资源请求，结果不变

GPU7270767还是原同一请求，当前4CPU/MinCPUsNode4/60分钟/96G，仍等待Slurm；没有取消重投或新增case。实际观察到H100+4CPU资源碎片，前三个评测峰值RSS约63–65GiB，因此不减内存。旧两个CPU辅助器会强制改回40分钟，已只替换这两个本实验的1CPU helper；新CPU7271036真实运行，scope/4CPU60min/8CPU40min检查通过。原评测主控制器7260528不动，科学source52和后续source83哈希全部不变。4CPU实际吞吐和严格GPU检查尚未运行，不能称已通过。

当前实测成绩仍clean20/20、原顺序前40OOD24/40（匹配24/40，共同起点29/40）；剩80未完成。独立权重0.01后续继续等待原完整140报告及实际容量准入。

[实际资源更改与冲突证据](alignment/native_kv_alignment_followup/evaluation_cpu_fragment/README.md) · [已完成的逐例子集](alignment/native_kv_alignment_followup/development/first40_OOD_findings.md)。

## 2026-11-24T04:38:09.154195+00:00 原定前40OOD已完成：24/40，匹配对照24/40；仍余80

新KV15k模型前40OOD24/40，同预算无新增KV对照24/40，共同10k29/40。相对匹配对照1新增成功/1失去成功，非逐例完全相同，净差0；相对共同点0胜5负。这只覆盖按原顺序前三任务全部及第四任务4例，不能外推全120/完整LIBERO-Plus，后80未完成。新clean此前20/20。GPU7269410已COMPLETED0:0/1153秒并被原控制器审核，下一片7270767已提交。

容量整改CPU7270635已完成339秒：59组旧诊断中460份完全相同副本改硬链接，全部519原路径及内容SHA保留，0独有内容删除，不触碰v3正式、增强或活动试验。团队实测398.628GB，加入下一轮700MB及其他512MB预留约399.840GB<400GB；原路径时间戳共享的限制在保全报告明确记录。独立权重0.01后续仍0GPU训练，CPU7270413等待原完整报告7266430，保存/准入仍实际重测cap。

[前40真实配对结果](alignment/native_kv_alignment_followup/development/first40_OOD_findings.md) · [字节不变保全证据](alignment/storage_preservation_20261123/small_reset_preservation/README.md) · [后续固定方案](alignment/native_kv_weight_followup/README.md)。

## 2026-11-24T04:20:23.511059+00:00 原配对模型继续评测；单因素权重后续仅完成CPU准备

原模型新增5000更新与恢复审核已完成，clean20/20；已审核首20OOD17/20，与匹配15k对照逐例相同。剩余100OOD尚未完成，其中下一片7269410真实RUNNING，不能发布全120成绩。原140与报告控制器保持，不重跑旧case。

唯一预登记后续固定辅助权重0.001→0.01已在独立目录完成CPU7270289（42秒）：数值训练/教师/恢复代码逐字相同、同308train episodes/4880窗口、零权重等价及0.01的非零AdamW下一步恢复通过。它不是Cosmos GPU验收，0新权重后续训练更新。CPU7270413严格等待原完整140报告7266430后，重新核对真实容量≤400GB，才可提交16步GPU资格→CPU→同序5000→开发评测依赖链。缺容量则在GPU提交前失败，不删旧资产、不放宽cap、不改教师/层/动作头/LR。

[后续独立入口](alignment/native_kv_weight_followup/README.md) · [实际CPU与排队凭据](alignment/native_kv_weight_followup/queued_admission.json) · [原配对实时进度](alignment/native_kv_alignment_followup/execution_progress.md)。

## 2026-11-24T01:33:04.380134+00:00 原生KV配对实验仍在运行

新增4050/5000更新，跨节点下一步逐值恢复已通过。最终checkpoint审核和固定140开发评测尚未完成，新clean/OOD成功率为空；所有科学配置保持锁定。[当前入口](alignment/native_kv_alignment_followup/execution_progress.md)。

## 2026-11-21 保留原注意力输出的工作台降权残差

v225 的实际零偏置掩码改变 BF16 推理动作。v226 使用原生注意力输出为基准，将两个同格式掩码注意力的差值加回。半权重仍固定为 0.5，先验仅从原始 clean 拟合。保持 142 个隔离窗和固定动作门槛，随后才开始独立开发评测。[方法与执行](alignment/v226_anchored_workspace_attention/README.md)

## 2026-11-21 工作台注意力半权重

在原生交叉注意力 softmax 前，向 v224 原始 clean 先验标出的当前腕部工作台键加 `log(0.5)`。只有当前所选 784 格子子集的相对权重变化，保留全部值向量及动作路径。真实 Diffusers CPU 验证通过，同动作噪声的 H100 检查单独测零偏置数值行为和半权重动作。通过固定 clean 准入才直接评测暴露 Plus，无新策略训练。[实际实验](alignment/v225_workspace_attention_bias/README.md)

## 2026-11-21 当前末端位姿工作台先验

此项从原始 clean 示范的已配准分割拟合工作台可见位置，使用当前末端位姿和任务指令从不同训练示范取近邻，只保留一致预测的腕部工作台内部。冻结 v184 权重，在当前腕部八层 value 做局部替换。独立 clean 标签测量、固定动作保留和同 checkpoint 的直接开发对照分别有实际入口。不用 Plus 观测或成功率拟合先验。[实际方法与作业](alignment/v224_pose_surface_prior/README.md)

## 2026-11-21 原生八层工作台一致性

把 v221 的一致性目标施加到八个原生视觉读取层，并使用 v222 修订的原始 clean 标签。仍只给现有视频 LoRA 施加额外梯度。与 v216 复用同一个起点、AdamW 状态和全部 5,000 个主更新。v223 相对 v221 同时扩大标签和层数，因此两者差值不能归为单一因素。固定 15k 终点直接闭环使用 20 clean 与 120 个已暴露 Plus 开发案例。[训练与评测](alignment/v223_all_reader_surface/README.md)

## 2026-11-21 扩充原始工作台几何覆盖

原桌面标签的选择器遗漏了客厅桌和书房书桌的固定渲染网格。v222 从实际原始 XML 和编译模型确认机体、网格、渲染组和无关节祖先，复用原始专家状态及配准补标。部署输入、动作专家和正在运行的 v221 不涉及此次标签修订。新增数据只来自原始 clean。作业在覆盖验证后才对冻结 v184 做首层、八层与等量控制的动作保持和梯度检查。[验证和实际作业](alignment/v222_clean_surface_coverage/README.md)

## 2026-11-21 训练桌面一致性的配对策略

沿用 v184 原生 784 动作接口，固定 v216 无额外对齐臂的相同 5,000 个普通动作／视频窗口和同一个 AdamW 状态。每四步在另一条原始 clean 训练观测中，保持同噪声的动作去噪速度在纯桌面 value 平滑前后尽量一致。参考输出停止梯度，附加更新仅施加到视频 LoRA，不新增部署模块。权重按真实 clean 训练梯度校准，固定 15k 终点直接评测 140 条，并引用同训练量 v216 原生的逐案分数。训练和评测已设置真实依赖，标签仍在生成。[续训合同与作业](alignment/v221_surface_consistency/README.md)

## 2026-11-21 直接检查静态背景的动作注意力贡献

固定原始 clean 示范，用已配准的录制状态区分墙／地板和真实工作表面。辅助机制先只改变第一读取层中同一当前相机的 value，使用相同数量的表面格作为对照，原动作采样及键保持不变。这个比较测量局部空间变化对动作的作用。未来若训练一致性，同一原始观测的未改动作输出可提供目标，仿真标签仅用于定位训练辅助范围。当前 GPU 标签和固定动作诊断已提交，尚无此路线的策略训练或 OOD 成绩。[真实作业和约定](alignment/v217_visual_proprio_reliability/static_context/README.md)

## 2026-11-21 在上抬之前测试接触条件重采样

冻结原始 clean 拟合的本体读出之后，比较同一 v184 的原生执行、上抬时无门控重采样、上抬时仅在估计空夹才重采样。两组重采样都从相同的两个固定视频种子抽选，保持动作种子，挑选保持闭合且前四步上抬较低的动作。干预只使用现有的本体、当前观测和策略自身的动作计划。在已暴露的背景回放中，固定触发规则覆盖 v184 27 条失败中的 2 条。原始 clean 数据显示，大部分首次测为空的闭合段在原动作下继续形成稳定接触。真实重开后达到稳定的示范较少，尚缺可用于训练闭环重抓的覆盖。未来物理接触只用于离线标签，与部署输入无关。[方法及当前证据](alignment/v217_visual_proprio_reliability/contact_observability/lift_policy/README.md)

## 2026-11-21 用本体历史识别稳定双指接触

从原始 clean 示范已验证的物理重放提取同一个可移动物体的持续双指接触。读出本身只接收部署可见的夹爪开度变化、末端运动和已发出的闭合命令。按原始 episode train 和 validation 分开拟合与检查，带历史的线性读出与只看开度的对照比较。未来仿真接触只用于 clean 标签检查。十任务提取实际运行，读出尚未验证。[对应原始数据与作业](alignment/v217_visual_proprio_reliability/contact_observability/README.md)

## 2026-11-21 计划动作块中的夹爪命令

对原始示范与配对背景闭环逐步复算夹爪命令。只在当前已生成的 8 步动作块内能观察到回退，才过滤持续 1–3 步的短反转。动作专家不变，不加延迟给持续的开合命令，不用 Plus 数据训练任何参数。原始 clean 独立示范的已存动作不触发。已启动同节点三臂标准仿真，读取完整原生动作轨迹，三臂共用 v184 10k 及完全一致的实际起点。[方法与离线范围](alignment/v220_gripper_chunk_filter/README.md) · [三臂直接闭环](alignment/v218_proprio_memory_projection/paired_coc_plan.json)

## 2026-11-21 使用本体约束投影单个视觉槽

v218 消费 v217 从原始 clean 读出的训练阈值和当前机器人的真实测量。单个相机槽偏离时，只改当前第一动作读取记忆中该视角的物理读出方向。保留全部其他视觉输入、原动作采样、动作专家和重规划。没有测试图像拟合、策略参数更新或新接触点标签。先按独立原始 clean 检查动作，再决定是否直接评测 Plus。[冻结动作测试实现](alignment/v218_proprio_memory_projection/README.md)

## 2026-11-20 以真实夹爪开度校准视觉可靠度

v217 从原生 v184 的当前动作读取槽分视角读出真实末端位置及夹爪开度，训练使用原始 clean 示范，并按 episode 交叉拟合一致性阈值。腕部只使用物理可观测的开度，外部同时使用末端位置。留出的 clean 验证保留同一条示范错时的真实记忆对照，不制造训练画面。由于共用一个视频模型，此检查只能验证某个相机索引槽是否含有读出信息。后续仍需要直接闭环才能确认可靠度能否低风险地调节相机贡献。[固定数据与方法](alignment/v217_visual_proprio_reliability/README.md)

## 2026-11-20 双指热图检测实际控制收益

v216 的两组都从同一个 v184 的 10k 权重和优化器出发，各使用相同的 5,000 个原始 clean 动作窗口、视频损失、种子和终点。候选加入经 v214 核对的当前腕部双指热图。起点验证和前 768 次更新需复现各自 v215 记录。两个策略独立执行同一批 20 个 clean 和 120 个旧 Plus 开发案例，使用真实模拟器成功判定。规划目前处于训练准入依赖。双指热图标签覆盖现有候选在三方背景共同失败中未形成双指接触的 18／20 案对应任务。持出触点验证标签覆盖其中 16／20 案对应任务，后续底线仍以实际控制判定。[正式两臂](alignment/v216_contact_direct/README.md) · [已有背景诊断](alignment/v208_query_free_background_mechanics/verified_mechanics.json)

## 2026-11-20 双指接触热图用于视频表示对齐

冻结九任务已经证实可微的双指热图，将原始示范中两指接触位置作为局部目标。原动作头按原生 784 token 推理，只给训练的当前腕部表示施加辅助 loss。两组从同一已训练策略及优化器出发，共用原始 clean 数据、动作 loss、视频 loss 和随机种子。过去的中心点定位与整个物体轮廓都可作为机制诊断，本次对照框定为是否添加双指热图损失。实际 Plus 控制收益需直接评测。[配对实现](alignment/v215_contact_policy/README.md)

## 2026-11-20 从原始 clean 示范重放双指接触

监督从物体中心和整块轮廓扩展到重放中两侧手指与同一物体确实接触的位置。用真实碰撞、后续位移及原始观测配准来确定标签。当前进行两种冻结读出，分别检验物体内平均特征和腕部局部特征的边际价值。两侧拥有同样的已知轮廓和本体信息，位置错位是独立视觉对照。两项读出都使用真实动作第一层的原生 784 路径。只拟合原始 clean 训练示范，独立 clean 示范用于验证。标签和掩码用于诊断，部署输入不变。[物理标签](alignment/v212_clean_bilateral_grasp_targets/README.md) · [冻结读出](alignment/v213_bilateral_contact_readout/README.md)

## 2026-11-19T23:14:19.124866+00:00 同2500预算full142实测，方法未变

full142/71中none/current/future actionFM分别0.004309009/0.004312509/0.004319249；current/future辅助目标下降2.185%/1.761%，未带来更低的完整动作FM。对应同20均值趋势与full142不同，两套scope分开、不混算、不据此判断控制/过拟合或更改教师/头/LR。仍固定clean训练与20k，full142选里程碑，旧formal与所有模型不改。[真实点](alignment/v107_action_key_main/training_review/validation_latest.md)。

## 2026-11-19T23:09:56.623683+00:00 实际验证流与未完成的新head要求

只读汇总实际执行，当前三组共同step2000同20窗/10episodes，full142共同点仅C0；全部8reader×2视角/来源/不可变快照保留，不把不同预算/窗口均值混为一个对照。aux目标下降与动作FM不单调分开报告，无控制收益结论。模型/教师/损失/LR/预算未变。[动态验证](alignment/v107_action_key_main/training_review/validation_latest.md)。

当前是已发布actionDiT/QVLoRA原生784控制实验，原来的全新完整head、多层输入与S-VAM兼容任务仍未完成充分训练/闭环；512步小样本资格和native恢复都不能替代。后续必须独立匹配baseline/对齐、先clean资格，不续失败32的LoRAcheckpoint。[开放要求](alignment/v107_action_key_main/training_review/OPEN_REQUIREMENTS.md)。

## 2026-11-19T22:52:16.494643+00:00 基线5k状态一致性与实验独立性

v107none5000已实际保存FP32完整AdamW/RNG、GPU动作恢复通过，CPU7179401核验真实coverage308episodes/4877windows和全部336参数/optimizer。它与旧v99none5000参数及optimizer精确相同、142actionFM逐点相同；因此只是相同baseline确定性前缀，不能当新方法或额外训练seed。新旧科学计划/序列化SHA不同不等于策略参数不同。旧v100rollout不转成v110成绩、不合并重复cases统计；新20k匹配控制继续，尚未取得新OOD改善。[证据](alignment/v107_action_key_main/training_review/first5000_findings.md)。

## 2026-11-19T22:39:39.062373+00:00 固定1000点实测更新，方法和选择协议未改

当前有效三组真实1000步同20窗/10episodes验证齐全；自己的current/future辅助目标不同，降幅分别0.611%/0.510%，共同future指标保留8reader×2视角。current共同futureKL略低而future动作FM略低，不能以loss排名代替控制结论。全部原始点/来源/episode配对：[实测报告](alignment/v107_action_key_main/training_review/matched1000/findings.md)。没有新teacher、head、LR、目标、数据增强或预算修改；仍clean308train/71val，发布C0见过libero_all。原32不续训；新闭环未运行。

## 2026-11-19T22:21:13.453411+00:00 原生key训练恢复的实际行为核验与曲线口径

当前有效三组实际C0完整142/71验证和各自16prefix FP32AdamW/RNG/下一更新重放已通过；CPU7178701完成current280/future138步实际GPU日志所有锁定loss/gradientnorm/diagnostics精确比较，不能扩大成这418步全部参数状态证明。原151训练/188评测源码未改，独立9源执行清单只修无效近未来debug断言。实际15k窗口尚未到达；新增CPU7178819真实排队作完整训练后独立检查，clean准入额外等待它。

同20与完整142曲线分别生成；当前新对齐轨迹尚无训练后验证点，旧中断点不补入。自己的current/future辅助目标不同，不按KL大小排名。共同futureKL按全部8reader×2相机输出；C0外部视角差于重复当前teacher，腕部方向相反，不泛化为全部视角弱于repeatcurrent或控制结论。无新增数据划分，仍308cleantrain/71val、C0见过libero_all，teacher仅loss，无Plus训练图像或增强。[报告](alignment/v107_action_key_main/learning_progress.md)。

## 2026-11-19T22:02:51.742588+00:00 Native key: diagnostic-only execution amendment and selected-model deployment

原32clean低主要直接证据为同权重恢复784的5/20→20/20；32分支只训练475136动作QVLoRA，不能称完整scratchhead。压缩/坐标/尺度/时间/适配范围尚未逐项隔离，不把恢复记成alignment收益。

v107科学计划SHA43bd63556be7c8bfc6d7ab1edbe411f15098160fdb114ad1912255fc4472fe88不变。原151冻结源码不改；新的独立执行清单SHA1654649cc92ffd06da016bc17b3141aef8e0f374e857a3b7d7e3a4921466840e只在完整near target无效时豁免非零aux梯度debug断言。mask/loss/optimizer/sampler/C0/数据/20000预算不变；原aborted轨迹费用单列。CPU真实update4测试和执行3测试已完成，实际15000GPU路径尚未运行。

v110不训练新方法，仅部署三组真实完成且按full142clean验证FM选中的v107里程碑。CPU7契约完成、60clean待依赖；新OOD尚未提交。原生784当前+future-noise、原actionDiT/QVLoRA/videoLoRA/8残差reader、4采样/8执行/重置规则保留，教师仅loss且部署移除。当前监督不等于无futuretokens。已暴露LIBERO10/Long视觉开发子集不称完整Plus或未见final。[完整入口](alignment/v110_key_selected_evaluation/METHOD_MAPPING.md)。

## 2026-11-19T21:06:24.329793+00:00 三组均已进入真实主训练，启动错误已独立恢复

none7177286、current7177160、future7176963全部Slurm RUNNING，并逐组通过真实C0完整142窗/71episodes验证、各自16checkpoint冷恢复/FP32 AdamW/RNG及下一步两次精确重放；三组C0 actionFM完全相同。最近快照总step分别72/703/104，包括各自原16prefix，不等于20k已完成。所有冻结策略源码SHA不变。

原none7177018 CUDA busy/unavailable失败0更新已保留并单列424GPU秒，替代作业先真实CUDA算术再原冻结主脚本。未改方法、动作头、教师、LR或预算，未动其他项目。独立CPU7176964等待全部分配及替代none完成，仍严格核验三份真实模型。0新闭环/0新成功率，下一步看固定验证节点与最终选点，然后clean资格及开发OOD；不能把启动/losspoints当控制收益。[真实三组启动证明](alignment/v107_action_key_main/actual_main_startup_all3.json) · [实时进度](alignment/v107_action_key_main/STATUS.md)。

## 2026-11-19T20:58:34.896660+00:00 当前对齐已有真实更新；基线0更新CUDA失败独立恢复，未来组已分配

原none7177018已FAILED1:0/424秒，在C0搬入GPU时busy/unavailable；0optimizer/0保留更新，原错误/源码/旧status已保留，不记策略失败。替代none7177286已提交：先分配GPU算术，再原冻结脚本/同C0/自身16prefix/总20k；仅调度排除原失败节点。future7176963_2已RUNNING准备C0，current7177160不重启。CPU7176964依赖已改原数组afterany+替代noneafterok，仍严格要求三模型真正完成。

当前组已实际通过C0完整142窗/71episodes验证(actionFM0.004338923800)、自身16冷恢复和第17步精确重放；最近快照新增315更新、总step331，实际299训练episodes/331不同窗口。仍在训练，无新clean/OOD成绩。当前同节点GPU2算术及训练正常，原失败GPUUUID未知，根因未定，不归因整机硬件。全部冻结策略源码SHA不变，不改方法/LR/权重，不碰其他项目。[真实进展](alignment/v107_action_key_main/live_progress.json) · [错误与恢复](alignment/v107_action_key_main/runtime_recovery/findings.md)。

## 2026-11-19T20:35:08.880500+00:00 v107主实验真实提交：CPU准入完成，三组H100等待调度额度

CPU7176786已COMPLETED0:0/297秒，7项契约/全部源码/308train与71val划分/20k预测覆盖/完整容量通过。共享实测396316767232B，加3503000000B全部模型与评测预留后399819767232B<400GB；账号ece/coe-ice可用、分区16h和1920GPU运行分钟上限实查。

新GPU数组7176963（0none/1current/2future，最多3并发，各单H100/10h）及独立CPU7176964 afterok已实际提交。当前7176963全部PENDING，原因MaxGRESRunMinsPerUser：同账号其他项目GPU作业在运行；它们不作修改，预算不缩短、不重复提交。当前新增主更新0，不算20k完成或新控制成绩。[作业回执与实时快照](alignment/v107_action_key_main/live_progress.json)。

三组保留原生784、8残差reader及原动作DiT/QVLoRA/videoLoRA，在实际冻结to_k输出上做同V-JEPA2当前/近未来关系监督；只变辅助目标，教师仅loss。独立同C0，沿各自真实16prefix到总20000（每组新19984），预算包括原16步。四个完整恢复点5k/10k/15k/20k，用独立clean142窗动作FM选点；新OOD未运行，旧3278及rawH17旧420结果不改。原失败32不续训，整个OOD接近clean目标仍未达到。[锁定执行入口](alignment/v107_action_key_main/README.md)。

## 2026-11-19T20:26:57.574544+00:00 人类将目标恢复active：已解除训练hold，v107真实CPU准入运行

收到明确user_goal状态active事件，已保存恢复依据并解除原训练hold；旧hold/blocked记录与源码快照原样归档，不再重复询问。CPU7176786经Slurm已RUNNING，正在重新核实7项CPU契约、资格源码、308/71episode划分、20k采样覆盖、400GB完整容量预留及当前Slurm权限。尚未提交GPU，不算新增训练完成。

拟启动原生784 action-key三组none/current/future，独立同C0且沿用各自已核验16prefix，总预算各20000（新增19984），同结构/LR/lambda/数据，不续失败32，不混用旧raw-H17/别的方法。完整里程碑5k/10k/15k/20k，仅按独立clean验证动作FM选点；OOD用于后续开发验证，不选checkpoint。所有检查通过后直接执行，无需再次确认。[恢复依据](alignment/v107_action_key_main/USER_RESUME.json) · [已准备协议](alignment/v108_attention_diagnosis/next_experiment.md)。整体OOD接近clean目标未达到。

## 2026-11-19T15:18:37.016622+00:00 目标状态blocked：等待人类解除训练暂停，项目未宣布完成

已连续三个goal turn核实相同阻碍：最新明确人类要求先不加训练步数，解除暂停问题尚未收到人类答复；所需接口/GPU诊断及CPU就绪检查均完成，当前没有本项目运行中作业。实际update_goal已返回blocked，停止自动重复检查，不把goal续轮视为恢复训练许可。

无新增训练/rollout/成绩，整体OOD接近clean目标未达到。保留既定native784三组独立C0/总20k方案；收到明确恢复训练指令后，先重新核实容量、源码及Slurm准入，再执行。旧失败32仍不续训，旧模型与正式结果保留。[完整就绪证据](alignment/v109_main_readiness/findings.md) · [三轮阻碍核实](alignment/v109_main_readiness/training_release_blocker_audit.json)。

## 2026-11-19T15:14:59.418527+00:00 未运行主训练的成本累计问题已修正；CPU采样预测与5项回归实际完成

v109 CPU7172138已COMPLETED0:0/158秒。修正仅在未提交v107：教师计数按验证/冷恢复重放/保留更新拆开，跨resource-resume allocation累加并核对原始日志；原资格16+2probe计时无法拆分的部分保持unavailable。5项CPU合成回归及真实Windows coverage restore通过，没有新GPU资格声明。138份已通过资格的策略实现/配置SHA全部未变。

实际采样器20k元数据预测：308train episodes、17788不同窗口，各任务2000更新，每episode50–84次并覆盖早中晚；19389有效完整近未来/视频FM窗口，71validation隔离。这是forecast，0真实新训练更新/0新rollout/0新Shared资产。v107主训练仍未提交，最新人类训练hold有效，解除暂停问题仍待答复。[实际完成报告](alignment/v109_main_readiness/findings.md)。整体OOD接近clean目标未达到，旧正式结果和模型不改。

## 2026-11-19T14:58:57.702235+00:00 全部8读取层只读诊断已GPU/独立CPU完成；没有新增训练或控制成绩

v108 GPU7171990 COMPLETED0:0/430秒、CPU7171991 COMPLETED0:0。固定旧none20k、20clean验证窗/10episodes、3输入路径×8reader×4采样步共1920行；60配对动作/RNG精确、60FM旧点误差0、SDPA重建误差0、全部模型state_dict指纹不变。学习32的归一化attention entropy均值0.995111（全行范围0.987928–0.998312），原生784为0.564566、池化32为0.692562。value跨token变化相对RMS分别0.390/0.974/0.847。近似均匀读取与接口不适配相符，但不能称没有看图或唯一根因；池化32有选择性而FM仍差，单纯锐化attention不是已证修复。逐层例外保留。

同权重784恢复clean5/20→20/20仍是主要闭环证据，不计作alignment收益。原32只训475136 Q/V LoRA、未完整从头训练head的实现差距保留。0新训练更新/0新rollout/0新checkpoint；旧3278正式表、旧模型/协议/哈希未修改。430秒含stage/load/观测/指纹/cleanup，非纯推理。图已实际查看：[逐层图](/path/to/shared/assets/cosmos_visual_alignment/v108_attention_diagnosis/completed_figures/attention_diagnosis.png)。

v107 20k主训练仍未提交，训练入口有active hold检查。因最新人类指令要求先不加步数，已询问是否解除暂停，未收到答复前不运行依赖训练。已准备的784同结构三组方案不是旧失败32续训。[完整解释](alignment/v108_attention_diagnosis/interpretation.md) · [匹配下一项方案](alignment/v108_attention_diagnosis/next_experiment.md)。存储CPU7172080已COMPLETED0:0/123秒；完整Shared396,316,767,232B（396.317GB）<400GB，本项新增1,786,368B；不使用被终止的登录节点du部分输出。

## 2026-11-19T14:45:19.862688+00:00 低clean后续诊断：CPU通过，只读GPU运行；新增训练继续hold

v108 CPU7171960已COMPLETED0:0/344秒，原生vendor缩小宽度16block/8reader/4step观测动作及RNG精确、exception hook清理和SDPA重建通过；memory重排/均匀复制输出差1.19e-7/2.38e-7，仅架构性质，不证明pooling无损。Shared396.315GB+64MB<400GB。

只读GPU7171990已Slurm RUNNING；同旧none20k、原20clean验证窗，对native784/pooled32/learned32补查全部8读取层的注意力/value统计。独立CPU7171991等待afterok。尚无完整矩阵，不发布新机制结论；0新训练更新/0新rollout/0新checkpoint。v107训练hold有实际入口检查，不会自动执行20k。旧正式结果和其他项目作业不修改。[诊断入口](alignment/v108_attention_diagnosis/README.md)。

## 2026-11-19T14:31:56.778451+00:00 用户要求先排查低clean：复核完成，所有新增训练保持hold

同一none20k权重32→原生784零更新，逐案例重统计5/20→20/20、15胜0负。失败32只训475136个Q/V LoRA，并未从头训练完整动作head；表示路由/尺度/空间压缩的各自贡献尚未隔离。限定推理/恢复/位置/归一化/RNG及完整视频train/eval检查未支持协议故障，不能保证全代码无错。最新另三组native5000 clean20/20、19/20、20/20已核验，不能归为接口的同权重alignment收益。

本次0新更新/0新rollout/0新作业。未提交v107，20k候选计划明确暂停，不继续加步数；其他项目现有作业不修改。旧模型和结果不覆盖。[本次完整复核](alignment/clean_interface_diagnosis_20261118/review_20261119T143156Z/findings.md)。

## 2026-11-19T14:14:20.624350+00:00 新key三组16资格GPU/CPU已实际通过；原420结果完整

新GPU7171312/7171313/7171246各16保留更新、独立CPU7171247全部COMPLETED0:0；FP32参数、真实AdamW/RNG和第17更新精确重放，教师移除动作一致，共同C0 b530。共48保留/54实际step调用、0新闭环；分配0.435H100小时含加载/保存，非纯训练。最后8步计时中位1.162/1.405/1.413秒，全部慢点保留，仅资源估计。[实际资格与checkpoint](alignment/v106_action_key_qualification/findings.md)。

旧32继续停止；新方法匹配单seed主预算目标每组总20000，尚未提交/未运行，不算20016或声称收敛。下一步冻结验证/checkpoint选择与容量/Slurm计划后执行，无需再重复已经通过的零更新审计。

原rawH17全420已CPU核验：clean20/20、19/20、20/20，OOD65/120、68/120、67/120。未来相对none+2例、相对current−1例，区间跨零；未有可信普遍OOD收益，目标未达成。旧v3正式3278、checkpoint/协议/哈希不变。[完整结果](alignment/v100_native_relation_evaluation/completion_review/decision.md)。

## 2026-11-19T13:55:35.076176+00:00 原定420已全部核验：clean恢复，OOD尚无可信普遍收益；新key已通过完整C0接线

CPU7170051 COMPLETED0:0/50秒，60clean+360OOD完整。none/current/future clean20/20、19/20、20/20；OOD65/120、68/120、67/120。future相对none8胜6负，+1.67pp，任务描述95%区间[-3.33,+7.50]；相对current5胜6负，−0.83pp，区间[-6.67,+5.83]。背景27/40三组共同失败，目标未接近clean。旧v3正式3278及所有旧模型/哈希保留。[完整解释和原始证据](alignment/v100_native_relation_evaluation/completion_review/decision.md)。

新v104 CPU7项通过；v105 GPU7170839/CPU7170840完成全部C0实际key/梯度/新验证/参数恢复，0优化器更新，不能当新策略收益。实际336参数tensor组为video224/bridges48/actionQV64，commonb530不变，20/20投影与H17梯度重放精确。旧32不加步数。

基于已完成420与新机制接线，v106仅启动三组独立C0各16保留更新资格：CPU7171245通过，GPU7171246三任务已RUNNING在C0加载，CPU7171247等待；未完成16模型，主训练/新评测未提交。后续候选匹配主预算20000，须先完成资格/吞吐/容量，不承诺收敛。Shared最新396.037GB+0.9GB资格预留<400GB。[新资格实际状态](alignment/v106_action_key_qualification/README.md)。

## 2026-11-19T12:27:54.077049+00:00 OOD首个缺失分片已完整恢复，维持四路实际评测

GPU7170258已COMPLETED0:0/706秒，原定20案例完成并释放claim/预算。7170259已从1提高到2并发，原7170050仍最多2，两者共最多4策略trial；新current恢复7170269通过严格预检查。当前OOD进程完成137/360，60clean已CPU核验；全量独立CPU7170051仍等待，不发布不完整OOD总率。本轮没有新训练/新GPU提交，旧32不加步数，整体目标未达成。[实际结果与作业证据](alignment/v100_native_relation_evaluation/ood_input_recovery/findings.md)。

## 2026-11-19T12:18:50.096430+00:00 原定OOD恢复实际运行；不追加训练

CPU7170215已完成8个terminal零动作失败审计与完整Shared扫描：395.235GB+2.15GB预留<400GB。独立GPU7170220完成UUID/PCI匹配与两新进程共8次严格canonical重置，0策略动作；实际是GPU0，未覆盖原失败GPU1，根因仍未知。

恢复GPU7170258和7170259已提交并各自通过原4次输入检查、加载锁定none5000执行缺失案例；原日志/错误/输入与有效step-limit保留。两恢复合计最多2GPU，原评测最多2GPU；CPU7170051依赖已包含全部恢复。当前进程完成OOD 95/360，尚未全量独立CPU核验，总体OOD率保持空。60clean已核验20/20、19/20、20/20。本轮0训练更新/0新训练作业，旧32不续步，目标未达成。[实际回执与报告](alignment/v100_native_relation_evaluation/ood_input_recovery/findings.md)。

## 2026-11-19T12:02:09.344462+00:00 低clean排查复核：旧32接口恢复证据明确，停止续步

同一none20k权重零更新把learned32切回原生H17784，clean5/20→20/20，配对15胜0负；旧32只训练475136动作Q/V LoRA，未完整从头训练动作头。输入完全替换与有限适配是主要定位，空间/时间/通道/尺度贡献未分离，不能归咎单纯token数或alignment。推理/恢复等限定核查未发现对应协议错误。[详细复核](alignment/clean_interface_diagnosis_20261118/latest_interface_diagnosis_20261119.md)。

最新另外三组原生关系5000的60clean已由CPU7169991完成核验：none20/20、current19/20、future20/20，唯一current clean_t02_i08真实520步失败保留；不把clean恢复说成OOD收益。旧32不续步，本次0新训练/0提交GPU/0提交评测。现有OOD7170049/7170050为此前已提交任务，部分0动作RGB资格失败，整体OOD仍未完成，不发布不完整汇总率，保留旧错误与结果。

## 2026-11-19T11:13:59.504924+00:00 三模型5000已GPU与独立CPU完成，最终曲线真实生成

原none/current/future三组各5000、合计15000所选更新，均覆盖308train episodes/4877窗口；CPU7168948 COMPLETED0:0/8秒核验全部源码、压缩/未压缩checkpoint SHA、FP32/AdamW/RNG/动作恢复和共同初始化。旧baseline没有复用，旧future额外218中断单列，0新rollout。[最终训练报告](alignment/v99_native_relation_main/completed_training_findings.md)。

完整142验证actionFM分别0.004297896/0.004594138/0.004516961；两个辅助目标各下降约7.04%，但共同未来KL上current仍低于future，复制当前参照仍更好。不是控制收益或训练充分证据，不自动加步数。CPU7169765 COMPLETED0:0/21秒导出15000真实训练点、33同20点和9完整142点，两PNG已AI查看，旧图与源码保留。

所选主模型分配7.258056H100小时，含原资源中断共7.629167，教师编码另拆分，不称纯训练费用。现在CPU7169111实际复核Shared容量；clean60数组7169112及summary7169113等待，成功率保持空，OOD未提交，未混入旧正式表。v103仅可行性通过未训练。整体OOD接近clean目标未达成。

## 2026-11-19T10:51:38.635311+00:00 未来组完整5000已正常结束；仅当前对照仍训练

未来GPU7168947_2已COMPLETED0:0/8222秒，完整FP32参数/AdamW/RNG/物理动作恢复精确，覆盖308clean episodes/4877窗口；原放弃218更新与1336秒另列，未算5218步。none/future两模型完成GPU，current有效日志4629仍运行，全模型CPU7168948未执行完，0新closed-loop成绩。[真实完成和成本](alignment/v99_native_relation_main/future5000_progress.md)。

未来完整142验证的辅助KL3.245923→3.134286→3.017455，动作FM0.004338924→0.004436461→0.004516961。验证仍改善不等于平台或控制收益，暂不加步数。训练/验证教师编码成本用实际counter差额分开，不把整个GPU分配算蒸馏成本。

CPU7169765已排队afterok7168948，仅生成最终全部实际曲线和同142比较，不训练或评测。旧图和源码保留；图注修正为100条可用loss，不改变原始点或任何策略源码。clean60与容量/恢复依赖仍原样，OOD未提交。整体OOD接近clean目标未达成。

## 2026-11-19T10:37:11.391812+00:00 新固定K空间候选：完整C0零更新GPU与独立CPU已完成

CPU7169586/GPU7169587/CPU7169588全部COMPLETED0:0。40clean窗口真实K/V重放精确，20/20训练窗H17两时间位置与bridge梯度为正；两预定窗videoLoRA梯度为正且固定seed实际动作前后精确相同。独立CPU重算全部关系最大差4.768e-7；原40窗H17和20窗actionFM与v97差均0，可训练参数fingerprint未变。0训练更新/0新checkpoint/0rollout，不是已训练新策略。[真实结果](alignment/v103_action_key_relation/findings.md)。

候选保留原784及原动作架构，在8个真实固定to_k输出上对齐同V-JEPA2当前↔近未来关系，不加独立loss头或actionhead。验证腕部6/8读层未来KL优于复制当前、外部0/8；这只是C0读出且含相机运动，不称新学会未来或控制收益，不按结果挑层。监督路径比rawH17多进入8个实际残差memory，差异已说明。当前不自动提交候选训练。

原v99有效none/current/future日志为5000/4197/4857；只有none5000完成GPU，另两组仍运行，clean60等待真实全模型完成与核验，OOD未提交。新候选分配611GPU秒含301.8秒C0复制，不称纯训练费用。Shared容量保守398.041GB<400GB，旧模型/结果不改。整体OOD接近clean目标未达成。

## 2026-11-19T10:29:50.151243+00:00 新候选仅做真实K/V空间零更新可行性；既定训练继续

CPU7169586已COMPLETED0:0/361秒，固定复用v97 clean20train/20validation及全部源码/容量核对。GPU7169587已在分配H100校验并复制完整C0，实际进入加载；独立CPU7169588等待，尚无完成梯度/动作一致性结果，不算新训练模型。

候选保留784原动作memory和8多层残差，监督动作真实固定to_k投影后的跨时间关系；仍是同一V-JEPA2教师/统计/未来组。to_v只作诊断，不另加动作head或32接口，不把teacher真实未来送进策略。计划实测实际K/V重放、20窗H17/bridge梯度、两窗videoLoRA梯度及固定seed动作前后相等；之后独立CPU重算所有关系指标。即使通过也不等于控制收益，当前0新optimizer更新/0rollout，不自动提交新方法训练。[候选实际范围与作业](alignment/v103_action_key_relation/README.md)。

原v99 none5000已完成，current/future仍按既定5000运行；clean60等待三组实际完成和独立CPU/容量证明，OOD未提交。旧32不续步，旧结果不改，所有新增仍受Shared400GB限制。整体OOD接近clean目标未达成。

## 2026-11-19T10:05:02.990863+00:00 教师140起点诊断GPU/CPU已完成；原生基线5000已正常结束

新增CPU7169428/GPU7169429/CPU7169430及CPU7169516全部COMPLETED0:0。140旧起点、120/120与clean状态/proprio/指令匹配，0新策略训练、0新rollout。背景标准化patch cosine中位数外部0.7458/腕部0.6634，教师本身也敏感；传感器腕部24/40原像素根本未变，不能把其cosine1称抗噪。原始/标准化对照相对变化方向混合，不据此更换归一化或认定控制故障。[完整诊断](alignment/v102_teacher_visual_shift/findings.md)。

无对齐none GPU7168745已COMPLETED0:0，实际5000更新、308episodes/4877窗口；完整FP32参数/AdamW/RNG和物理动作恢复精确通过。完整142验证actionFM0.004297896。current/future有效日志为3188/3500，仍运行；全部三组独立CPU7168948与clean60尚未执行完。OOD未提交，不混入旧正式表，不据单臂或loss宣称控制收益。

本项165分配GPU秒；Shared容量准入394.621GB+保守3.222GB=397.843GB<400GB。旧checkpoint/结果/协议不改，旧失败32不续步。下一步仅完成既定5000→严格恢复/clean→审阅原锁定OOD。整体OOD接近clean目标未达成。

## 2026-11-19T09:43:35.518774+00:00 共同2500验证已齐全；OOD启动检查实际完成，尚未启动

三组同142窗/71后训练独立episodes的0/2500六记录已逐项核对。动作FM为none0.004309009、current0.004468715、future0.004436461；辅助目标各改善约3.4%，但共同真实未来KL上current略优于future，两个视角各142/142窗如此。不是控制收益或平台证明，不自动追加步数。[完整比较](alignment/v99_native_relation_main/full142_2500_findings.md)。

新CPU7169355已COMPLETED0:0/7秒，18分片覆盖三组各120原定OOD案例，无clean混入；真实未审阅clean时拒绝启动。没有提交OOD或新训练。主训练有效日志更新none/current/future为4691/2562/2589，仍运行；clean60数组7169112及CPU7169113等待真正5000完成，当前0新rollout。旧32不续步，旧所有checkpoint/结果不覆盖，Shared400GB保持。[OOD检查回执](alignment/v100_native_relation_evaluation/ood_execution/README.md)。

RUN_PLAN顶层主实验/验证/评测字段已明确指向本轮v99/v100，避免旧v93/v94/v80的完成5000/成功率被误读为新完成；更新前四文档原样保存在[历史快照](alignment/documentation_history/native2500_and_dispatch_20261119T094335Z/RUN_PLAN.yaml)。整体OOD接近clean的目标仍未达成。

## 2026-11-19T09:28:55.312471+00:00 学习曲线已实际生成；新评测CPU检查通过，60clean等待真正5000完成

有效none/current/future当前完整日志更新为3927/2251/2116，三组均实际覆盖全部308训练episodes；都已通过自己的16更新参数/AdamW/RNG前缀，future换allocation后的旧218更新标量也逐项精确重现。主训练仍RUNNING，不算完成模型，0新增rollout。原218中断开销另列，未将其累计成未来模型步数。

CPU7169259已COMPLETED0:0，真实原始点/固定同20窗口与完整142范围分别导出PNG/PDF/CSV，图已AI查看。验证辅助KL缓慢下降但远弱于重复当前参照，未证明平台/未来控制收益；目标不同不直接横排自己的loss。全部反弹和缺测保留。[真实学习进展与曲线](alignment/v99_native_relation_main/learning_progress.md)。

新v100 CPU7169094已COMPLETED0:0，通过真实140-case/canonical、counter/cache/RNG、预算失败保留、旧结果拒绝冒充新结果、未完成训练拒绝部署测试。容量CPU7169111、60clean数组7169112、汇总CPU7169113均等待真实5000训练CPU7168948等依赖。新OOD未提交，要先审阅clean；旧正式3278结果不改写。[评测真实入口](alignment/v100_native_relation_evaluation/README.md)。

独立CPU7169203完成40clean窗口预处理去重：像素/shape/dtype/stride逐项相同，但只省约1.32秒/40窗（局部1.77倍），不称整个训练加速，未改正在运行的训练/教师/模型。Shared400GB和原全模型/录像预留保持；整体OOD接近clean目标仍未达成。

## 2026-11-19T08:30:24.566455+00:00 主训练实际推进；仅未来组因时限不足保留记录后改为8小时同5000重放

原三组主训练最初16均精确复现本轮资格，全142窗初始actionFM同为0.0043389237997。实测未来3.00074秒/更新，5000更新本身超过原4h，Slurm拒绝普通用户延长运行中作业。原future7168743_2已明确取消并确认CANCELLED，保留218次未完成更新和全部资产；未将其算作完成模型或策略失败。原none/current继续运行，未来新数组7168947任务2按同C0/数据/目标/5000从头重放，只将资源上限改8h；独立CPU为7168948，旧未运行7168744取消留存。

有效模型当前完整日志更新数none/current/新future为1091/624/0（非最终完成步数），新future资格前缀须再次实际通过。所有方法最终预算仍各5000，额外218执行开销单列，不据结果重跑；0新rollout。旧正式文件/checkpoint不改写，Shared400GB与原模型/录像保守预留维持。整体OOD目标未达成。[实际资源修复与回执](alignment/v99_native_relation_main/resource_time/findings.md) · [实际训练观测](alignment/v99_native_relation_main/live_progress.json)。

## 2026-11-19T08:03:36.635065+00:00 三组原生关系5000主训练已提交；旧基线不满足精确复用，独立重训匹配对照

CPU7168690已COMPLETED0:0，v98三臂真实资格/clean数据/源码与容量准入通过。旧none16的参数、AdamW、部分标量不精确，按预锁全相等规则拒绝复用，不据差异调容差；初始hash/RNG/数据均一致，具体原因尚未隔离，旧结果保留。

GPU数组7168743（none/current/future，各新C0固定5000，最多3H100）和独立CPU7168744已提交，当前启动/排队，不能算训练完成。主训练前16须精确复现本轮资格；目标数据覆盖308episodes/4877窗口仍为计划，0新增rollout。保留原生784、原动作头/LoRA/归一化/时间与动作视频目标，只改关系教师目标，无Plus/增强/W；旧失败32不续步，未自动增加5000以后的更新。

最新Shared394,334,531,072B，加全部模型/分析点/未来录像和日志3,094,496,509B预留=397,429,027,581B<400GB。全部旧文件保留，原正式结果不改。当前大目标尚未达到。[实际准入/复用检查/执行范围](alignment/v99_native_relation_main/submission_findings.md)。

## 2026-11-19T07:58:31.905619+00:00 原生关系三组资格全部GPU/CPU完成；5000主实验准入检查正在运行

v98三臂共48保留更新/54实际step调用，全部原生H17动作梯度、current/future真实videoLoRA监督梯度、FP32AdamW/RNG/下一更新精确恢复、去教师动作一致与共同C0通过。真实GPU7168632/7168633/7168606及独立CPU7168607均COMPLETED0:0，合计1447分配GPU秒。资格不等于训练充分或控制收益，0新rollout。

新v99完整5000匹配实现已完成，主训练尚未提交。CPU7168690正在核查旧native none5000能否精确复用及3模型/录像的全盘容量；通过后再提交。current/future独立重建C0并复现自己16资格；保留原生784、原head/LoRA/视频及动作目标，只改关系目标，无Plus/增强/W。旧32不续步，目标仍未达成。[资格真实结果](alignment/v98_native_relation_qualification/findings.md)。

## 2026-11-19T07:42:09.255251+00:00 v97真实可行性通过后，仅提交三组原生关系loss的16更新资格

新增v98三组独立C0：无对齐、教师当前关系、教师未来关系；原生784/动作DiT/原八多层残差与LoRA范围不变。统一LR1e-5，视觉lambda由v97的20clean训练窗特征梯度诊断固定为0.0076144，无Plus/增强/W。当前关系对照用于区分空间复制与未来目标作用，非额外动作架构变化。

CPU7168605实际运行全盘900MB预留和源核查；GPU数组7168606、独立CPU7168607等待依赖。每组只16保留更新及2次第17步精确恢复探针；尚无完成更新/新闭环，不算训练完成，不自动提交主训练。旧失败32不续步，整体OOD目标仍未达成。[明确范围与实际作业](alignment/v98_native_relation_qualification/README.md) · [前置完整实测](alignment/v97_temporal_correspondence/findings.md)。

## 2026-11-19T07:37:19.942184+00:00 v97原生跨时间关系目标：真实GPU与独立CPU可行性已完成

CPU7168441/GPU7168445/CPU7168446均COMPLETED0:0。20train/20episodes+20validation/10独立episodes；20/20训练窗的实际H17当前/未来槽梯度为正，两个固定窗videoLoRA梯度为正、目标计算前后固定seed动作逐字节一致。所有可训练权重未变，40组关系矩阵CPU重算最大差4.768e-7。0新训练更新、checkpoint或rollout，尚无新控制收益。

验证external/wrist跨时间KL为3.5749/2.8789，教师重复当前参照0.5154/1.2972；学生复制当前仅0.7636/1.6231，提示loss下降可先来自空间复制，不能直接称未来学会。后续必须同原生784结构对比无对齐/当前关系/未来关系，而非只和旧32比较。保留原生动作接口、不加attention bias/增强/Plus训练/W。Shared准入394.055GB+0.3GB预留通过；本诊断456分配GPU秒。整体OOD目标未达成，旧失败32不续步。[真实结果与边界](alignment/v97_temporal_correspondence/findings.md)。

## 2026-11-19T07:22:09.885478+00:00 下一候选已实现：原生H17跨时间对应目标，仅做零更新可行性

原420开发测量和接口诊断已完成，目标仍未达成。为避免重复v33当前关系蒸馏，新增v97直接监督动作实际读取的H17 current/future空间对应：冻结现有V-JEPA2、同真实因果clip与train-only统计、逐相机双向KL。保留原生784、动作头/位置/归一化与视频LoRA，不新增32替换或action-attention bias，不使用Plus训练输入、扰动增强或W。已明确教师crop292→256与native14×14的名义中心对应，并采用确定性双线性矩阵以保留backward协议。

CPU7168441正在执行坐标/停止教师梯度/valid mask fixture及300MB实际容量检查；GPU7168445依赖CPU，独立CPU7168446依赖GPU。锁定每任务两窗口，共20train+20validation，再测真实native/videoLoRA梯度与sampler不变。尚未完成真实GPU、未准入训练，0新增更新/rollout；不能称训练或OOD改进。原失败32不续步。[方法和预先固定测量](alignment/v97_temporal_correspondence/README.md) · [真实作业](alignment/v97_temporal_correspondence/jobs.json)。

## 2026-11-19T07:12:51.193301+00:00 Clean接口排查与固定5000开发评测全部完成；保持训练暂停

最强定位证据：同一旧none20k权重只把learned32输入恢复为原生784，零更新clean由5/20到20/20（15胜0负）。旧32分支实际只训练475,136个动作Q/V LoRA参数，未从头训练完整动作头；完全替换预训练输入后的适配未得到证明。限定范围的训练/推理、恢复、归一化、位置与RNG检查未发现主要协议不一致。完整头512步诊断不足证明收敛，不能据此盲目加步数。

后续保留原生784+独立32读取支路的三个固定5000模型：clean为none19/20、current19/20、future20/20；OOD为63/120、62/120、66/120。未来相对无对齐仅+2.50pp（7胜4负，任务bootstrap描述区间[-2.50,+7.50]pp）。单seed、已暴露LIBERO10/Long开发子集，非完整Plus或未见final；接口恢复不能归因于alignment。背景仍27.5%/27.5%/32.5%，OOD远低于clean，目标尚未达成。

最后恢复数组7167920三项及独立CPU7167921均COMPLETED0:0；全部420唯一有效结果、实际动作/起点/来源/RNG通过，0待补案例。原0动作RGB错误及partial扫描失败全部保留，未放宽guard或重跑有效失败。原失败GPU未被后续probe覆盖，RGB根因仍未知。当前没有本项目运行/排队作业；本次0新训练、0续步、0重复评测。

Shared CPU7168191已完成字节不变去重：恢复两对旧checkpoint原本的hardlink关系，四个原路径和完整SHA不变，无不同模型删除，实际释放4.138GB。最新实测394.055GB/400GB。完整评测分配含失败恢复7.3492 H100小时，renderer和固定窗分支诊断另列，不冒称纯推理费用。

[本次完整诊断结论](alignment/clean_interface_diagnosis_20261118/completed_review_20261119.md) · [420例结果](alignment/v94_parallel_predictive_evaluation/full_results/findings.md) · [逐案例CSV](alignment/v94_parallel_predictive_evaluation/full_results/rollouts.csv)。保持训练暂停，下一步不自动延长失败32或另起大规模训练；旧报告/结果和当前更新前文档均保留。

## 2026-11-19T06:29:51.361726+00:00 OOD已CPU核验300/360；只恢复最后3个零动作缺失分片

CPU7167923已COMPLETED0:0，核验360真实记录=60clean+300OOD。原主数组及前轮恢复全部terminal；另3个原启动错误同为node012-8 GPU4、0策略动作，原汇总CPU7166858真实FAILED13秒并拒绝缺60例，不是已完成结果。未取消已结束CPU，所有原错误保留。

同节点两GPU诊断7167865实际分到GPU2/3，16次无策略重置及静态重渲染均稳定、数值数组一致；GPU4未覆盖，根因仍未知。未改renderer/guard/模型。新数组7167920仅原定60例，3H100已RUNNING且均通过原四重置及5000真实部署检查；最终CPU7167921等待恢复终止再执行原420审计。没有重复有效失败或新增训练。[真实恢复报告](alignment/v94_parallel_predictive_evaluation/rgb_array_recovery_2/findings.md)。本轮为已暴露Long/LIBERO10开发子集，目标仍未达到。

## 2026-11-19T05:39:05.272201+00:00 OOD完整分片已CPU核验180/360；释放一个恢复名额，实际主3+恢复1并行

CPU7167386 COMPLETED0:0/7秒，逐条核验240有效rollout=60clean+180OOD。新完成none/shard4、future/shard3及current/shard1恢复（GPU7167067 COMPLETED0:0/13:18）。旧0动作RGB失败仍保留，不混入策略失败；未按结局重跑任何有效案例。剩余矩阵未齐，不报总体OOD成功率。

Slurm只支持父数组修改ArrayTaskThrottle：原两个调度helper各1秒失败、旧pending helper7167351未运行取消，均不是模型/策略失败。独立v2 CPU7167368已实际把主数组7166616的上限2→3，并重读生效；恢复剩余1，仍最多4项。7167369在最后恢复终止后自动按sacct+live队列释放到最多4，缺失状态保守不改；不修改案例/权重/科学代码或重启模型。[真实调度回执](alignment/v94_parallel_predictive_evaluation/resource_coordinator_v2/README.md)。

当前4个H100评测作业真实运行，最新原始进度current/shard2为5/20、current/shard4为6/20、future/shard4为10/20，none/shard5正在启动/输入资格流程；这些partial不计入上述180条CPU完整分片。未增加训练步数，整体OOD接近clean目标仍未达到。

## 2026-11-19T05:24:27.215967+00:00 已有验证读出比较完成；固定OOD已CPU核验120/360

CPU7167247 COMPLETED0:0，仅读取三臂0/1000/5000的9份完整验证记录（各142窗口/71独立clean episodes）。5000时未来监督头的未来MSE较当前监督头好2.82%–3.59%，cosine仅多0.00020–0.00682；四项delta MSE仍未胜零变化。重复真实当前教师有额外历史/编码器输入，非同成本控制；far/wrist未来绝对MSE优于它，不能称所有未来目标都较差。相同样本九份记录教师参照最大差0，全部原始点与任务拆分保留。没有新GPU前向或训练，不据此宣布收敛或控制收益。[实际比较](alignment/v96_existing_future_readouts/findings.md)。

CPU7167264已实际核验180完整rollout=60clean+120OOD；部分矩阵不发布整体成功率。原数组7166616与恢复数组7166799仍最多2+2 GPU执行；两恢复分片在实际node010-15/node012-8均通过四次canonical输入重置和真实5000部署检查，开始有效rollout，旧0动作错误不计策略失败。未追加训练，整体OOD接近clean目标仍未达到。

## 2026-11-19T05:15:32.990172+00:00 已训练32分支实际使用检查完成；未追加训练

真实GPU7167003（509秒）及独立CPU7167053（3秒）均COMPLETED0:0。三臂×20固定clean验证窗/各10episodes：置零32state或关闭整个额外响应均改变20/20预测动作；60组native重放逐字节相同。未来组额外响应/原action attention平均RMS约0.723%，BF16加法后77.638%元素可表示地改变；不是未接入或被完全吞掉。此处为post-attention RMS，不能与旧pre-KV memory RMS横比；动作变化不等于控制收益。没有改精度、放大残差、新训练或新rollout。[实际结果](alignment/v95_parallel_reader_use/findings.md)。

原OOD矩阵仍未齐；CPU已核验60clean+80完整OOD。两恢复分片已在新allocation真实RUNNING，仍四重置+逐trial strict输入检查；待启动允许其他同规格H100，排除两个出现过RGB不一致的节点，原/恢复各2最多4，不依据成功率挑节点。CPU7167152新容量扫描通过：Shared397,482,091,008B，保留全部剩余评测/日志1,735,064,960B后399,217,155,968B<400GB；未删除旧资产。整体OOD接近clean目标仍未达到。

## 2026-11-19T05:05:39.476688+00:00 固定5000开发评测继续：CPU核验140例；已训练32分支只读诊断正在执行

CPU7167073 COMPLETED0:0，已核验60clean+80完整OOD（none/future各两个完整OOD分片）；未齐矩阵不报整体成功率。原数组7166616与仅0动作恢复数组7166799仍执行/排队；两者并发上限各2，总4。node012-18已8GPU满分配，资源请求扩到同样通过四重置检查的node011-18，原模型/案例/RNG/guard不改。实际glass blur耗时解释了慢case；已有历史timing推算最慢分片保守84.2min，仍在90min限额内，不更换案例、不删真实失败。

新增v95只读固定5000检查，不训练、不新增rollout：三臂×原定20clean验证窗口，native/置零全部32state/关闭整个额外响应/native重放，保留784路径与原精度。CPU7167002已通过已知BF16舍入/RNG/hook清理fixture；GPU7167003在H100 node012-8真实运行，已开始窗口前向；独立CPU7167053等待。尚无完成的动作影响或RMS结论，不能称未来分支已有控制收益。[诊断入口](alignment/v95_parallel_reader_use/README.md)。旧32不加步数，目标仍未达到。

## 2026-11-19T04:47:05.155705+00:00 RGB零动作错误已CPU核查；原定OOD严格恢复，未追加训练

两项current在加载模型前RGB不一致、物理state/proprio逐值相同，0策略动作，不能计为策略失败。错误关联node011-28 GPU0尚不证明根因；未放宽guard。CPU保留数组对比/来源检查通过，恢复数组7166799仅这两项；原数组6–17已请求node012-18并release，每次仍四重置和逐trial严格检查。原/恢复各最多2，总4，不改模型/案例/采样/预算。

CPU7166857已实际核验100条：60clean+40完整OOD，部分矩阵不发布整体成功率。完整CPU7166858等待两数组终止，只有420条唯一实际结果全部通过才出全表。旧失败32不续步，无新训练。当前目标仍未达到。[实际诊断与恢复](alignment/v94_parallel_predictive_evaluation/rgb_input_recovery/findings.md)。

## 2026-11-19T04:37:21.751748+00:00 Clean接口排查复核：停止加步数，待启动OOD分片暂缓

同一旧none20k权重只将learned32切回原生784：5/20→20/20，零更新；旧32动作头实际仅475,136 Q/V LoRA可训，未完整从头训练。最强证据指向输入接口/表示适配；限定范围推理检查未发现主要协议错误。后续保留原生路径的新三组5000模型clean已CPU核验为19/20、19/20、20/20，不能把接口恢复当alignment收益。

本次未提交训练。OOD数组7166616中current/shard1与shard2在0动作前RGB一致性检查失败，根因尚未确定，均不计策略失败；待启动6–17项已hold，保留正在执行试次、所有错误和严格guard。下一步先排查输入复现性，不加训练步数。[本次完整复核](/path/to/Conv_AI/alignment/clean_interface_diagnosis_20261118/review_20261119T043721Z.md)。

## v94固定5000：clean完成，OOD开发测量进行中

matched none/current/future分别19/20、19/20、20/20；future仅一个案例败转胜，不能说alignment有普遍收益，也不能把旧learned32→native兼容性恢复算作alignment效果。原4条future结果通过恢复保留，基础设施扫描修复只处理.partial文件rename，不改policy。三臂相同C0、原native784+额外32读取结构/预算/数据/动作DiT及LoRA范围；不是完整随机action head或原ARPS强制bottleneck复现。

接下来固定每模型120个已暴露Long视觉OOD开发案例，分片不按结果选取，模型仍预锁5000，无训练续步。所有实际分配继续严格初始输入/物理状态/RNG检查，新增适配只读容量扫描，教师仍loss-only。新OOD成绩未产生时保持为空；不能把60clean或loss图当OOD证据。

## v94 clean基础设施修复，不是方法改动

future第4条结果写出后发生并发.partial文件rename扫描错误；none/current各20例已完整结束。恢复仅在独立进程重试完整只读目录扫描，保留原2.1GB资产预算，所有科学源码/模型/5000 checkpoint/案例/初始化/RNG/动作协议不变。CPU真实复现和4条旧结果核验通过，恢复GPU7166395只补16例；计分须复用旧4例、保留真实失败。新汇总CPU7166400等待，不能把基础设施修复当alignment收益。

## v93/v94：三臂训练完成，闭环尚待实际计分

独立C0的none/current/future均固定5000，308训练episodes/4877窗口，共同额外模块初始化相同；native784、原8层reader、原actorLoRA和新增32状态读取结构均匹配，只有教师目标不同。不称完整随机action head训练或原ARPS全部视觉输入bottleneck复现。各最终完整optimizer/RNG读回通过，独立CPU已核验；5000推理cold-load/IPC/renderer资格正在启动流程中，不能把16步资格或验证loss等同于新clean成功率。

共同完整validation FM几乎不变；aux目标不同不排名。未来绝对MSE相对zero-state有进展、delta MSE未胜零变化；方向cos未单独保存，整个state的信息和控制效用仍不能据此断言。实际曲线和原始来源见v94/learning_all5000。OOD未运行，v3正式结果不改。

## v93 future5000：训练loss与读出诊断需区分

当前固定future目标为两future组、两相机、每端点四帧因果V-JEPA2 clip，组内四端点field取均值；教师train-only标准化。实际aux是绝对与delta各自SmoothL1(beta1)+1−cos之和，训练lambda0.1；common validation的absolute/delta MSE是额外诊断。5000绝对MSE相对zero-state好4.5%–7.3%，delta MSE未胜零变化，方向cos未单独存储；不能从MSE说无动态或从零state消融说已证明跨样本信息。none/future各5000已GPU完成，current仍在训练，尚无新控制收益。

## v93首个固定5000端点：无对齐控制已实际完成

新none控制：保留native784与原action DiT/LoRA、独立32状态读取结构相同，但没有视觉教师训练loss；5000真实更新，308episodes/4877windows，完整FP32 optimizer/RNG保存和GPU读回通过。验证动作FM0.004338924→0.004306004，仅离线拟合，没有新clean/OOD成功率。validation-only V-JEPA2运行用于共同读出检查，不进入模型或训练loss；实际编码7884 clips/82.60秒记录为验证成本，不能称none训练使用教师。current/future仍在训练，统一独立CPU尚等待，不能提前称匹配三臂全部完成。

## v94部署契约与1000步学习证据

v93三臂仍保留原native784+原8残差层，独立32预测状态读取支路不替换native memory；原action主体冻结、Q/V LoRA可训，不是scratch/fullhead。教师仅loss、推理移除教师和state_heads，保留预测器/独立reader。固定5000→先clean20×3，真实GPU部署/renderer/IPC尚not run；CPU契约通过不能替代。future两个时段是near[2,4,6,8]及far[10,12,14,16]，不是T0/future。

实际1000步future辅助loss下降23.5%，但绝对未来特征相对零state readout只改善约0.6%，delta仍未胜零变化；不能据aux下降宣称预测/控制收益。主训练不加步数，OOD未提交，先检查clean。详见alignment/v94_parallel_predictive_evaluation/README.md。

## 2026-11-19T00:34:47.113162+00:00 新方法三臂资格完成；全部clean数据5000单seed实验已启动

v91真实三臂16更新与独立CPU完成：共同初始化、54次step调用/48保留更新、全参数非零AdamW/RNG重放、去教师动作与reset均通过。原未来GPU忙碌0更新错误536秒保留，仅恢复该项。无新闭环收益声明。[实际资格结果](/path/to/Conv_AI/alignment/v91_parallel_predictive_qualification/findings.md)。

v93 CPU7163930完成数据与400GB容量准入；新none/current/future GPU7164001/7164002/7164003已RUNNING并通过分配H100算术。分别从C0固定5000、预测覆盖308episodes/4877windows（尚未训练完成），前16必须独立精确重现资格并实际冷加载；CPU7164004 afterok。1000为无optimizer分析点，5000为完整恢复点，均新文件无损gzip。旧失败32/旧native不续步。[配置、预算与真实状态](/path/to/Conv_AI/alignment/v93_parallel_predictive_main/README.md)。

Shared实测395.574GB，训练+未来评测+日志保守预留3.95GB后399.524GB<400；不删除旧资产/不改精度/不冻结额外主干。新OOD清单在成绩前锁定5000、旧140开发案例，不称完整/未见Plus。新成功率仍空。本goal turn为progress，整个OOD接近clean目标仍未达到。

## 2026-11-18T23:27:41.914380+00:00 完整策略封装CPU完成；新C0三臂16更新恢复资格已提交

v90 CPU7163309已COMPLETED0:0/29秒，wrapper的真实PredictiveState/显式小native fixture通过，不能当作完整C0Runtime证明。此前v89真实C0模块/GPU+CPU已完成。

基于已完成接口排查和真实梯度证据，仅准入全新C0的none/current/future各16保留更新（另2次第17更新重放），验证完整封装、非零AdamW/RNG恢复及去教师部署。GPU7163410/7163411/7163412及afterok CPU7163413已提交，未算完成。旧32/旧native模型不续步，不自动扩512/5000，不运行新OOD。匹配三臂保留原784路径/动作headLoRA/原video与actionFM，只改视觉loss目标；固定lambda0.1非梯度校准值，全部clean训练，Shared所有资格及atomic峰值合计预留1.95GB。[实际协议与作业](/path/to/Conv_AI/alignment/v91_parallel_predictive_qualification/README.md)。

## 2026-11-18T23:16:34.565602+00:00 新预测读取通道：完整C0零更新核验已完成

修复GPU7163163/CPU7163164均COMPLETED0:0。四个clean窗的四步normalized动作、RNG、action位置逐字节不变，原784memory和9query顺序保留；真实V-JEPA2监督能到预测器/videoLoRA，合成非零残差fixture中action能到预测器。0更新/0rollout/0新增成功率。原新增诊断长度断言错误315GPU秒保留，总本项565GPU秒。[真实结果与限制](/path/to/Conv_AI/alignment/v89_parallel_predictive_reader/findings.md)。

v90完整策略Runtime接入已实现，CPU7163309正在检查wrapper；非零optimizer恢复/部署/训练尚未运行，旧模型不续步，未自动准入大训练。[接入状态](/path/to/Conv_AI/alignment/v90_parallel_predictive_policy/README.md)。本goal turn为progress，整体OOD接近clean目标仍未达到。

## 2026-11-18T23:08:09.779407+00:00 新读取通道C0核验：诊断断言已修正，独立零更新测试在途

原GPU7163066因新增probe写死query长度10而失败（315GPU秒，0更新/rollout）；原native实际为1proprio+8action=9，该行前首窗口采样/RNG/动作位置已精确匹配。原日志/源码/失败保留，未修改策略、reader.py、归一化或位置协议。

新CPU7163137已COMPLETED0:0/17秒，长度9的真实vendor fixture通过；GPU7163163与afterok CPU7163164已提交，将保存未修改native的query长度作为逐层/逐步参考。尚无完整通过或新成功率，训练hold保留。[最小错误范围与真实恢复](/path/to/Conv_AI/alignment/v89_parallel_predictive_reader/execution_native_prefix_v2/README.md)。上一goal turn为progress，本轮修复新增测试并执行独立核验，不把基础设施/诊断失败当策略失败。

## 2026-11-18T22:59:11.059024+00:00 原生接口学习记录补查完成；新读取原型仅做零更新测试

CPU7162941完成：三臂39份旧验证记录/71独立episodes，近未来臂10000的四类教师读出MSE仅改善0.06%–0.20%；C0四clean窗初始噪声方差仅占近未来读出MSE0.28%–0.81%，不支持优先增加噪声采样。没有新训练或rollout，也不把离线10000混入7500控制结果。[真实曲线与证据](/path/to/Conv_AI/alignment/v88_native_alignment_learning/findings.md)。

保留784原路径的独立预测状态action-attention残差原型已CPU7163025通过；完整C0零更新GPU7163066运行、CPU7163069 afterok等待，尚无新训练/控制收益。旧32不续步，训练hold保留；先证明新通道不破坏原采样且有真实教师/动作梯度。[接口与真实状态](/path/to/Conv_AI/alignment/v89_parallel_predictive_reader/README.md)。

## 2026-11-18T22:40:39.242308+00:00 新32-token接口clean排查已完成汇总

完整头512模型的20条clean开发检查已GPU执行/独立CPU核验：**0/20**，全部真实520步超时；20起点输入精确、1300动作chunk finite、counter/RNG正确。原两个0动作guard错误保留并另计，不混入策略失败。无新OOD或续步训练。

同一旧none20k权重32→原生784、零更新clean **5/20→20/20**，仍是定位接口/表示适配的最强证据。旧32只训动作LoRA，不是完整head；新完整头确能下降FM，但512诊断尚未恢复控制，不能据此继续堆步数。保留native784可靠参照，旧失败32不续训，不自动启动新大训练。[完整结论](alignment/v87_input_recovery/clean_diagnosis_conclusion.md) · [20例CSV](/path/to/shared/assets/cosmos_visual_alignment/v87_clean_control/summary_attempt0/rollouts.csv)。

# 当前机制与历史方法入口

当前主比较为原生接口V-JEPA2对齐：none/current/future三个同结构分支独立C0，原定20k/组。保留H17全部784个当前+future-noise视觉位置，并从8个深度经零初始化残差供原动作DiT读取。原动作主体冻结，仅action/video LoRA和bridge更新；不是完整或从头重训action head。

冻结V-JEPA2和共同固定语义readout仅入loss、推理删除。current对两latent槽均监督当前目标，future对T1监督近未来目标。共同readout的预拟合使用过clean当前与未来标签，current不称完全future-free先验。所有8个实际action memory被对齐；保留动作与视频FM。C0见过libero_all，后训练308clean episodes，71验证episodes独立。

[当前完整映射](alignment/v72_native_anchor/METHOD_MAPPING.md) · [5000步实际报告](alignment/v72_native_anchor/round_5000_review.md)。

独立训练能力诊断仅改变新bridge LR1e-5/1e-3，不改教师、层、动作头、LoRA LR、lambda、原生接口、精度或gain；两个条件各自重置C0，不自动进入大训练。[协议](alignment/v76_bridge_fit_h200/README.md)。H200迁移只改资源；旧L40S作业零执行取消，不能声称已验证L40S完整backward。

失败32接口完全替换了原生memory、动作主体仍仅LoRA；同一权重恢复784输入clean5/20→20/20，0更新。那是接口诊断，不是对齐/OOD收益。[证据](alignment/v69_native_regression/findings.md)。

历史S-VAM、Robust-WAM、AGRA、Theia等实现与结论保留在各自版本报告。当前三组不冒称这些原论文的完整复现，也不把系统/接口变化归因于单一alignment loss。

旧根完整映射逐字保留：[历史METHOD_MAPPING](alignment/documentation_history/root_before5000_20261118T132128Z/METHOD_MAPPING.md)。

已完成的读取模块LR诊断只支持“这两个设置在4训练窗口上的辅助拟合仍很弱”，不支持扩大1e-3路线，也不证明所有视觉对齐无效。[实际结果](alignment/v76_bridge_fit_h200/decision.md)。

本次低clean排查和训练暂停执行记录见[汇总](alignment/v68_interface_audit/clean_failure_diagnosis_summary.md)。同权重接口回归不归因于alignment；当前不重训新head或增加失败32分支步数。

截至2026-11-18，本轮三组原先10000更新均已GPU/CPU核验后停止，无12500+续训。独立v80评测固定的是7500端点，不混称为10000控制结果。评测执行资源6→16仅为Slurm并行度覆盖，原科学配置与结果绑定保留；见[执行覆盖](alignment/v80_eval_resources_v2/execution_override.json)和[10000保存恢复](alignment/v72_native_anchor/round_10000_hold_review.md)。

完整固定7500 clean阶段现已GPU/CPU独立核验：none/current/future各20/20；仅在这个开发子集恢复正常控制，不说明OOD增益。控制模型覆盖308clean episodes/7206windows；不要与10000离线端点9452windows混称。后续固定OOD仍在执行，详见[完整clean阶段](alignment/v80_native7500_evaluation/clean_completed_findings.md)。

本次完整clean接口诊断及训练范围纠正已集中于[报告](alignment/clean_interface_diagnosis_20261118/README.md)：32-token全替换+动作LoRA不是从头训练完整head。训练维持暂停，不由clean恢复推断alignment/OOD收益。

v81为独立的零更新完整video train/eval诊断，固定旧C0/none20k和原4验证窗；不改变任何方法或checkpoint。修正了新诊断自己的返回值处理错误，原失败及成本保留，正在重新执行；尚无数值结论。[入口](alignment/v81_video_mode_audit/README.md)。

UTC 2026-11-18T18:41:30.768603+00:00：v81完整视频动作条件前向模式补测已GPU/CPU核验，固定旧C0/none20k与4验证窗的flow/H8/H17/H27/两条动作读取输出全部数值与字节一致。0更新/0新rollout。范围和失败成本见[实际入口](alignment/v81_video_mode_audit/README.md)，不将小范围一致性扩大为全数据无错误。

UTC 2026-11-18T19:09:07.751792+00:00：v80完整420条开发评测已完成，固定7500三个同结构分支。OODnone64/120、current66/120、future68/120，clean各20/20；future相对两个对照的描述区间均跨0，不能称可信的普遍收益或接近clean。完整配对/成本/报告已保存，旧v3/v4不改。本轮仍无完整或从头动作head训练；源码中的参数dtype与memory/noise dtype联动约束已记录，不能直接float()后把变化归因于训练范围。

## 2026-11-18T19:43:33.948590+00:00 动作头实现与检查

新接口已实现参考+LoRA、参考+完整微调、随机+完整训练的明确区分。CPU7161197全部通过；完整头实际可训练163,548,680参数，保留原计算dtype/采样协议。GPU7161290零更新检查运行、CPU7161291等待；尚无新策略训练或新OOD结果。[实现与状态](alignment/v82_action_head_contract/README.md)。

## 2026-11-18T20:04:56.389164+00:00 动作头零更新检查最终完成

GPU7161422/CPU7161423均COMPLETED0:0。真实C0/none20k的16组采样动作字节一致；完整163,548,680参数可训练，主体梯度、原精度、8路4步路由与零更新actor恢复通过；随机完整原架构finite前向通过。旧诊断形状断言失败7161290完整归档，不是模型失败。总808GPU秒含失败。0优化器更新、0新rollout；尚未验证完整策略优化器恢复、拟合或收益。训练继续暂停。[实际实现与证据](alignment/v82_action_head_contract/README.md)。

## 2026-11-18T20:12:58.977729+00:00 完整动作头策略接入检查

新增v83接入两种真实策略，明确完整/随机头范围与严格checkpoint合同。CPU7161549运行中，GPU未提交；0更新、0新rollout。本轮不启动训练。[代码与状态](alignment/v83_policy_head_integration/README.md)。

## 2026-11-18T20:35:29.888689+00:00 完整动作头接入检查已完成

两种真实策略接口×参考/随机完整头4条件已GPU7161728/CPU7161729核验：163,548,680头参数可训练，8次参考策略动作输出精确不变，action对full头/reader/videoLoRA梯度非零且finite，原video loss梯度通过；4次whole-policy step0空优化器恢复通过。共同videoLoRA初始化哈希完全一致。原新probe的未配对初始化尝试与失败复验保留，修正全局种子后通过，不改旧实验。

**0训练更新、0新rollout；非零优化器恢复/拟合尚未运行。** 总829GPU秒含原取消/失败尝试。旧32分支不继续加步数；现有native开发OOD仍53.3%/55.0%/56.7%，尚无可信普遍提升或接近clean证据。[实际实现与证据](alignment/v83_policy_head_integration/README.md)。

v83是训练范围/初始化的实现检查，不是新alignment方法。BF16采样计算保持；参考完整微调与随机从头训练严格区分，尚无新训练性能。空状态优化器工厂LR与正式单因素配方的差别单独记录，后续不得默默改变非action模块LR。

## 2026-11-18T20:49:20.040185+00:00 非零优化器恢复与训练能力检查已提交

v84固定clean20训练窗口/20episodes、20验证窗口/10独立episodes。原接口/采样不改，保留对应非action学习率。CPU7161924→GPU7161932→独立CPU7161933按afterok；先16次更新加2次恢复重放，要求重新构建Runtime后参数/optimizer/RNG/下一步损失精确一致。512×6拟合尚planned/notrun，未自动提交。旧模型不续训，大规模对齐训练继续停止。尚无新闭环或OOD结果。[范围、状态和证据](alignment/v84_head_fit/README.md)。

该诊断不包含新视觉对齐。reference_lora、reference_full、random_full分别标记；learned32状态模块1e-4和原native bridge1e-5保留，防止改head范围时默改其他LR。

## 2026-11-18T21:07:29.851091+00:00 真实更新恢复已通过，拟合改善尚未证明

v84 GPU7161932/CPU7161933完成：16保留更新+2次恢复重放；完全重建Runtime后全部参数/非零AdamW/RNG/下一步损失精确一致，Shared保存2.209GB checkpoint。固定独立验证FM0.582542→0.779579（6改善/14变差），已训练16窗口也整体变差。16次不足判断最终学习能力，但不支持直接扩6×512，因此这些仍notrun。

下一项为v85 GPU7162129/CPU7162139固定零更新模块拆分，需重现原0/16端点后分析。0新rollout，无新clean/OOD成功率；旧模型不续步，大训练未启动。[实际报告](alignment/v84_head_fit/qualification_review/findings.md) · [当前执行](alignment/v85_component_drift/README.md)。

v84不是新alignment方法，正确恢复不等于目标能拟合。v85模块换入改变分布，其离线诊断不能直接归因到闭环鲁棒性。

## 2026-11-18T21:25:05.000463+00:00 模块拆分完成，三组固定输入拟合已启动

v85 GPU7162129/CPU7162139均完成；原0/16端点80项精确重现。固定验证FM：初始化0.582542、头16/其余0为0.625257、头0/其余16为0.768548、全部16为0.779579。非动作组变化更大，仍不能单独归因视频encoder；无新增控制收益证据。

据此v86固定三个条件：joint_reference、fixed_nonhead_reference、fixed_nonhead_random，独立C0、相同clean20训练窗口/20episodes与20验证窗口/10episodes、LR/架构/采样不改；每组预定512更新，完整保留检查点。CPU7162209已通过，GPU7162248/7162249/7162250已RUNNING，CPU7162251 afterok等待。正在运行不计完成，旧模型不续步，大规模对齐训练未启动。[已完成拆分](alignment/v85_component_drift/findings.md) · [正在执行](alignment/v86_stable_input_fit/README.md)。

v86不是AGRA/S-VAM或VJEPA2辅助对齐结果；冻结组用于稳定输入的actor学习诊断。以后对齐方法须使实际actor所用表示保持可更新并有梯度证据。

## 2026-11-18T22:06:20.845067+00:00 三组512步训练已完成，开始真实clean控制检查

v86三项GPU和CPU7162251均完成，报告CPU7162330完成，1536保留更新/3个完整optimizer checkpoint。验证FM512：joint0.255088、固定输入参考头0.251150、固定输入随机头0.363137；随机头仍在下降，不能称训练失败；联合已追上固定输入，早期退化不能当持续故障。训练池20episodes，未冒称全部308覆盖。

曲线已生成并实际查看。按独立clean验证选择固定输入参考头后，锁定原20个clean开发案例和原协议，GPU7162520/7162521正在执行，CPU7162522 afterok等待；暂无新成功率，无新增OOD或训练续步。[曲线与决定](alignment/v86_stable_input_fit/decision_after512.md) · [真实闭环状态](alignment/v87_clean_control/README.md)。

三组是head学习能力与冻结范围的系统对照，没有alignment loss；不能当视觉encoder对齐方法的控制收益。全参数随机初始化actor已真实训练512步，不是LoRA。

## 2026-11-18T22:27:35.135675+00:00 clean启动输入不匹配：0动作infra错误已诊断并严格恢复

原7162520/7162521在0策略动作前被canonical guard拦截，0有效rollout；不是0/20策略成功。模型部署/IPC通过，原物理初值及postwarmstate精确。零动作probe复现node010-25的RGB漂移，proprio/指令/状态仍一致；node011-28四次全精确，尚未解释其原完整进程失败。

不放宽guard、不改模型/案例/噪声；GPU7162755/7162756已在通过资格的node011-28重做4次精确输入probe后继续恢复，CPU7162757 afterok等待。原失败证据留原处，新observer在原断言前保存实际字段，先作物理动作passthrough验证。尚无新成功率/OOD/训练扩展。[诊断与真实恢复](alignment/v87_input_recovery/README.md)。

该恢复是评测基础设施诊断，不是算法收益；同一checkpoint/物理case/动作协议保持，0策略动作infra失败不混为模型失败。
## 2026-11-20 UTC — v111独立多层fresh-head基线（GPU运行中，效果未测）

新head读取H8/H17/H27各784native tokens，保留当前/future-noise位置、双相机与14×14网格，经共享2048→160投影和显式layer/time/view/row/column位置构成2352memory tokens。16blocks/8readers，全部6,538,088随机新参数训练；沿用原FM目标、4步采样、8动作与原物理转换。C0视频显式冻结，旧action head不用；本项不是AGRA，不以冻结视频冒充对齐可更新表示。S-VAM只确认同形输入schema，真实decoupler/reference/fusion/闭环尚未集成。CPU7180375/7180928通过，实际C0 GPU7181030运行中；CPU不能替代GPU和控制验证。[完整映射](alignment/v111_scratch_multilayer_head/METHOD_MAPPING.md)。

旧32只训475136动作LoRA、未完整重训head的差距继续保留。新compacthead并非原163M复现；与v107的架构、冻结、batch、曝光和LR不同。v107固定三组不变，匹配5k完整验证两对齐尚未优于baseline，未有新控制收益证据。

## 2026-11-20 UTC — v112 fresh-head评测：CPU已完成，实际GPU/控制未运行

v112读取v111固定final20k的全部FP32新head参数，推理时不重建训练特征缓存，只恢复已验证cache身份元数据。实际GPU将检查8reader×4step、2352×160memory、9queries/原0–7动作位置、freeze前后物理动作一致；目前只完成CPU8项契约，不能称部署成功。沿用原严格RGB/物理状态、归一化、采样/重规划、counter/cache/RNG及逐chunk审计。20clean+120视觉Plus对应LIBERO10/Long已暴露开发子集，不是完整Plus或未见final。独立新head基线与v107系统不同，不能解释成单一alignmentloss效果；真实AGRA/S-VAM集成仍未运行。

## 2026-11-20 UTC — v111实际GPU读层/梯度/恢复资格已通过

新head的实际完整C0 GPU证明已具备：8cross-attention读取层收到三层共2352tokens，9queries中原action位置0–7保持，全部新head FP32可训练参数范围6538088，16更新后真实AdamW/RNG/17th重放精确，冻结视频encoder无梯度。5000训练窗口/308episodes和142验证窗口/71episodes分离，三层native当前/future-noise位置BF16缓存仅RAM48.17GB。主训练已实际开始，不再仅有CPU或同形schema证明；但控制效果和真实AGRA/S-VAM集成仍未证明。视频冻结明确只定义此读出baseline，不能称AGRA对齐。

## 2026-11-20 UTC — v112资源执行补充，方法与动作协议不变

独立哈希补充a96c8dce...与CPU7182584四项契约只改变clean容量/lease/调度依赖，并记录执行来源。旧60clean最大单案例3,353,088B，单trial预留16MB、一次1条，本项85–90MB+5MB安全；完整保留原v107/v110剩余预留后才可启动。训练、teacher、head、固定final20k、20案例、18/20OODguard及所有物理/图像/动作/RNG协议不变；不把提前调度称为新方法或控制收益。新clean容量7182645/GPU7182646/汇总7181588仍未运行；原科学计划及8项CPU证明不覆盖新GPU控制。

## 2026-11-20 UTC — fresh-head基线训练完成，控制尚未测得

v111完整20k与独立CPU已实际通过：全部6.538M新head参数范围、FP32AdamW/RNG恢复和物理动作精确，2352token三层输入、冻结C0视频的读出baseline。它仍不是原163Mhead复现，也不是AGRA/S-VAM完整集成。20k验证0.070303865高于10k0.065345683，目标拟合与控制转化继续分开；不得把训练完成或loss下降当OOD提升。clean7182646只是0动作CUDAinit基础设施失败，recovery7183061同模型/案例/协议，仅排除已观察错误节点；无policy失败被重跑。原科学/teacher/动作接口不变。

## 2026-11-20 UTC — 10k目标拟合与控制区分，硬件预检查不计策略结果

v107同full142step10000 current/future动作FM均高于匹配none，虽然各自auxKL下降9.322%/6.837%；不按不同目标的原始KL排名，也不据此直接判定OOD变好/变坏。方法与固定20k比较不变。v112H2007183061只做CUDA/C0stage及0策略动作reset，fullsimstatehash有1.919e-14差异、观测完全一致，未成为任何有效rollout。保持原exactguard，归档后恢复原H100平台7183545；它不是新方法、修复收益或policy失败重跑。

2026-11-20: 新独立完整多层动作头(v111/v112)已实际20k训练/恢复/20cleanCPU核验，clean18/20；输入3×784tokens、冻结C0、654万全训练head，是无视觉alignment读出baseline。原生784三组是另一架构/训练范围；不可作单loss因果比较。原锁定OOD120已排队，实际AGRA/SVAM接入及OOD改进仍未验证。[当前结果](alignment/v112_fresh_head_evaluation/clean_findings.md)。


## 2026-11-23 联合键值当前空间监督的诊断状态

候选从动作实际读取的后四层 K/V 建立同视角当前 patch 关系，并对齐冻结 V-JEPA2 的原始 clean 当前与过去片段。原生 784 memory、动作专家和当前／未来位置不替换。真实训练图已有视频 LoRA／bridge 梯度和无未来泄漏证据，尚无此候选的优化或闭环结果。背景迁移显示相对漂移较小、变化方向保持较弱，故暂不加动态项。该项是 Cosmos 本地候选，不能称原论文完整复现。[完整证据](alignment/v511_joint_target_background_transfer/findings.md)。


## 2026-11-23 原生当前键值对齐进入已授权实际执行

后四个动作读取层的实际to_k/to_v输出组成当前空间关系，对齐冻结V-JEPA2原始clean因果四帧特征。保留784输入和原专家、bridge、action/video loss，仅增加0.001辅助项。视频LoRA/bridge存在实际梯度证据，value LoRA也可能接受辅助梯度，不能归因纯encoder单一路径。共同v18410k及AdamW独立加载，无辅助臂须真实复现原生17步轨迹后才条件复用旧15k对照；候选新增总5000含资格16。不与失败32、原生接口恢复或其他教师改动混算。本轮已获直接人类授权并有真实CPU准入，GPU资格执行中，新闭环收益尚未运行。[具体实现、原始证据和状态](alignment/native_kv_alignment_followup/README.md)。

## 2026-11-23T23:02:29.846139+00:00 原生KV分段执行补充

仅将同一5000更新的资源执行拆成两次90分钟，不改方法。候选原生784token、原动作DiT/QVLoRA、视频LoRA和8bridge不变；当前V-JEPA2仅监督后4实际reader的K/V关系。新p2d793465继承原84bec科学字段及41源文件，新增真实跨分配冷恢复下一步的全参数/AdamW/RNG SHA验收。CPU9=4+5通过不替代实际GPU边界验收。16GPU资格通过，5k新主训练与新140开发分数尚未完成；无对齐使用已核验等价的旧匹配15k，不伪称新seed。详见alignment/native_kv_alignment_followup/segmentation/README.md。

## 2026-11-23T23:34:29.161999+00:00 当前KV读出指标与旧零权重诊断区分

V-JEPA当前KV目标仅指v506 paired_loss的64patch关系KL，实际作用于v508的后4reader K/V；现补测旧native15k20窗为2.392483949661255。v216原baseline日志1250个非空auxiliary是contact窗口的旧接触诊断，weight0且no-grad，不是这个KL，也不能当成有对齐训练。记录其额外只读forward成本，不伪称两者GPU时间相同。初版学习曲线误标签已在同输入CPU7263097修正并保留所有原文件；仅分析改变，不改训练。新辅助KL按20窗/10验证episodes报告，actionFM/MAE按142窗/71episodes报告。

## 2026-11-24T00:20:43.055394+00:00 真实12.5k checkpoint证据

新当前KV候选已完成2500/5000保留更新并保存全state，CPU7264346核验336个FP32tensor/8160256训练参数、全部AdamW计数12500、RNG与指纹及全样本顺序。仍是视频LoRA+8bridge+原动作QVLoRA，未实现完整scratch head；跨分配12501实际GPU验收尚待第二次分配。监督与actor future tokens接口不变；20窗教师KL微降0.1023%不等价OOD收益。既有模型/数据/源哈希未改。

## 2026-11-24T01:07:03.667559+00:00 跨分配验收及教师时间范围

不同H100节点和新教师下，真实12501的loss、所有可训练参数/AdamW/RNG SHA完全复现，后半段已继续；全部52源SHA不变。当前教师是四张过去/当前RGB的两组tubelet平均，空间网格无历史重投影；当前监督T0不表示actor缺future tokens。这一时间聚合是既有定义，可能的空间限制未实测，不当作代码bug或控制失败原因。队列桥接仅改本实验待运行作业的合规分区/请求时长，不改评测或方法。详见alignment/native_kv_alignment_followup/method_fidelity.md。

### 2026-11-24T01:38:17.161600+00:00 独立多层scratch head状态入口纠正

已有v111/v112全头20k及140开发实际上完成：clean18/20、OOD20/120（当时native20/20、65/120）。不是本轮新结果，协议与当前native/KV分开；保留旧结果，不补跑。完整原151.9M随机初始化头和真实AGRA/S-VAM闭环集成仍没有完成证据。[原始CSV/SHA/Slurm已核对](alignment/native_kv_alignment_followup/head_history_readback/findings.md)。

## 2026-11-24T02:07:38.158096+00:00 KV模型训练/恢复审核已完成，最终曲线已产出，140开发进入排队

主GPU及独立CPU全部成功；相对匹配对照，离线动作FM基本持平、辅助KL仅低0.093%，不能据此宣称OOD收益。首片7266991仍PENDING，尚无新成功率。[真实完整学习曲线](alignment/native_kv_alignment_followup/learning_progress.md) · [当前执行](alignment/native_kv_alignment_followup/execution_progress.md)。

最终序列化参数/AdamW/RNG一致性由CPU7266973实测；GPU与CPU测试覆盖分别记录，不以标签代替实际检查。当前native784/QVLoRA仍非完整原生动作头从零训练。

### 2026-11-24T02:22:21.194664+00:00 只读梯度诊断，不是新方法训练

CPU7267260完成，GPU7267423等待；同30cleantrain窗读C0/原matched15k/当前KV15k。新增policyupdates=0，Plusrollouts=0。二阶矩对角度量不等于完整AdamW执行更新；仅为可能后续单因素实验提供依据，不据此改当前策略。[完整契约](alignment/native_kv_alignment_followup/gradient_diagnosis/README.md)。

### 2026-11-24T02:38:04.769759+00:00 当前KV的clean控制证据

新clean20实际完成/独立审核20/20，与matched15k和common10k均持平；0配对净变，不能当作OOD收益。新OOD120未完成、diagnostic90未运行，无进一步训练/结构修改。[真实clean证据](alignment/native_kv_alignment_followup/development/clean_findings.md)。

### 2026-11-24T03:52:23.150377+00:00 实测弱辅助梯度，尚不支持强冲突因果

90只读测量与CPU审核全部完成；全参数加权梯度比中位约0.5%，cosine近正交；不能等同实际AdamW更新强度或query崩溃。新OOD仅首20例17/20，同预算17/20、起点18/20，不代表全120。唯一条件后续为固定lambda0.01，未训练、其他因素固定。[实际证据与限制](alignment/native_kv_alignment_followup/gradient_diagnosis/interpretation.md)。

## 合爪包的本体位置补偿

沿用当前图像几何控制的匹配示范和原生动作 DiT。触发阈值仅由原始 clean 示范校准。位置补偿和静止等待都在首次合爪前插入八个开爪命令，之后恢复原示范时序，控制中不使用真实物体位姿或接触。真值只用于复现后的结果解释。本次没有调整视觉表示、动作头或策略权重。70 clean 开局中位置补偿净增两条，未通过新增 Plus 完整闭环的固定条件。[固定协议](/path/to/reports/cosmos_close_clock_dec07/protocol.md) · [结果](/path/to/reports/cosmos_close_clock_dec07/findings.md)

## 目标局部视觉与示范选择

用每个任务的 clean 抓取角色，将查询端 DINOv2 预测的当前物体位置投影到两相机。以投影附近的中心化 patch 描述符比对已知的 clean donor。使用同一组旧的 clean 迁移成败标签，比较原几何排序、整图距离和错配局部距离。没有改变控制器或动作模型，查询端不读取真实物体位置或未来帧。在固定的独立 clean 验证分割上未通过 Plus 准入。 [协议](/path/to/reports/cosmos_visual_donor_metric_dec07/protocol.md) · [真实结果](/path/to/reports/cosmos_visual_donor_metric_dec07/findings.md)

## 自然同目标的双相机特征对齐

利用原始 clean 示范的已知物体位置，仅在训练时把同一世界点投影到外部和腕部 DINOv2 特征网格。用正则化典型相关学习两路低维映射，并在相同空间读出中比较独立 PCA 和同任务、同角色、同阶段的错配对应。训练无增广或 Plus 输入。原图和外部遮掉的固定验证只测定位。正确配对未达到定位准入，未改变历史动作或正式评测。 [协议和结果](/path/to/reports/cosmos_paired_view_alignment_dec07/findings.md)

## 阶段监督的原 clean 候选排序

按原始 clean 回放读取终态目标和抓持期间的物体位移，只增加同组失败候选之间的排序偏好。候选、几何、动作和二元监督的匹配对照不变。真实进度组 58/70，未超过 60/70 的错配进度组。[固定实验](/path/to/reports/cosmos_phase_donor_dec07/findings.md)

## 运输中拆分位姿增量的物理诊断

按旧动作和已记录的物理失稳事件作时间对照，在短窗内把位姿增量拆为两步，比较不变动作及相同新增步数的静止等待。干预时刻不具备线上因果可用性。结果仅用于区分抓持和放置阶段。[诊断结果](/path/to/reports/cosmos_carry_pacing_dec07/findings.md)

## 杯盘相对位置的 clean 视觉监督

从原始 clean 示范的自然接近阶段保留提前 16、8 和 0 指令的双相机状态。用排除本示范的盘位估计与腕姿先验组成同结构读出，比较损失中固定加权靠近容差边界的样本及错配控制。实际估计时不访问模拟器真值。加权仅微幅改善，同步保留物理真值可行性对照和因果读出筛查的不同证据边界。 [监督与核验](/path/to/reports/cosmos_plate_margin_dec07/findings.md)

## 2026-12-07 clean 杯盘动作干预

视觉读出使用锁定的起点 DINOv2 接收面估计，以及开夹前八步当前双相机和手部状态。等权 ridge 只用原始 clean 拟合。开夹时按当前手部平移更新估计，三干预组共享开度及估计偏差门槛，统一额外 12 步。原始回放、等时等待、几何与视觉整任务成功 4／5／3／4，八个起点配对。真值仅用于评估。未达到推进条件，新增 Plus 策略成绩为零。[协议与结果](/path/to/reports/cosmos_observed_placement_dec07/findings.md)

## 2026-12-07 原始 clean 接触读出

将冻结 DINOv2 表征在观测的末端位姿处做双相机投影和局部池化，与同等维数全图特征、同任务跨示范错配和纯本体历史比较。监督来自原始 clean 动作回放的双指接触。局部特征 AUC 比本体高 0.0064，未通过固定门槛。时长重加权原始 clean 数据减少真实开夹前缀误报，同时漏掉九个此前识别的真实抓稳。接触读出未接入策略。[实验和机制边界](/path/to/reports/cosmos_visual_grasp_guard_dec07/findings.md)

## 2026-12-07 运输减速的两个可执行触发器

第一个以 308 条原始 clean 示范、按示范加权的连续闭合水平位移第 95 百分位作为阈值。第二个从 clean donor 动作序列读取计划开夹时间，提前 12 个源动作触发最多 8 个双半步。两方案使用等时零运动等待对照。官方任务编号通过名义任务指令映射到原始训练顺序。均完成固定动作带对照，两个方法均未达到任务成功推进规则。 [配对结果与物理限制](/path/to/reports/cosmos_release_clock_pace_dec07/findings.md)

## 2026-12-07 按原始示范开夹计划的实时闭环验证

从 308 条原始 clean 示范生成开夹时刻表。源动作每八步重新读取实际 RGB 和本体并产生新动作包，控制器加入减速或等待时另一物理时钟计入 520 上限。七个病例验证原策略的整条动作及两种干预前前缀。被旧动作带判定转败的四个 clean 在实时重规划三臂均成功，三个旧 OOD 转胜只有一个在拆分臂复现、两个在等待臂成功。结果选择按旧成败，不能估计平均效果。 [实时机制验证](/path/to/reports/cosmos_live_release_pace_dec07/findings.md)

## 2026-12-07 等时等待策略的完整实时对照

原始 clean 示范提供开夹时间表。实时闭环仅在触发时插入八步等时等待，每八条源指令重新观察，原策略和等待版各自独立完成受限物理闭环。已暴露 280 案的 306 条新闭环与精确复用的对照通过动作审计。Clean 38/40、OOD 188/240 均无变化，等待未达到净增八案的推进门槛。未用 Plus 训练或开启保留测试。[完整结果与范围](/path/to/reports/cosmos_live_wait_panel_dec07/findings.md)

## 2026-12-07 腕部坐标视觉一致性

冻结 DINOv2，将 clean 连续帧的视觉位置残差转换为腕部坐标中的同一个抓持偏移。在训练中对完整腕部局部位置施加一致性，侧重短时间刚性约束。推理读出可在同坐标合并观测再用当前腕姿变回世界坐标。匹配对照有同结构无一致性、单帧及错配历史。验证未通过部署准入；当前结果限于稳定抓持的离线原始示范。[具体协议](/path/to/reports/cosmos_wrist_frame_alignment_dec07/protocol.md)

## 2026-12-07 抓取前分视角融合

首帧预测作为锚，同一冻结 DINOv2 的当前联合、外部和腕部预测构造相对差值。只用原始 clean 拟合，基础单视角训练预测按示范分组折外计算，融合报警阈值按任务折外校准。旧动作专家保持冻结。clean 误差过门槛，实际回退覆盖单独验证。旧目标位移与旧视觉触发的关系为配对物理诊断，不用于新拟合。[完整协议和当前证据](/path/to/reports/cosmos_preclosure_view_fusion_dec07/findings.md)

## 2026-12-07 放置状态的时序配对与同开局校准

保留冻结 DINOv2 和当前本体观测。先在固定网格和接收区对齐表示各比较逐帧监督与 Clean 同示范的放置前后排序监督。然后冻结固定网格读出，用五折示范级折外分数训练三个校准器。对照分别读取当前分数、当前和同任务错配首帧分数，候选读取当前和同一轨迹首帧分数。模型不读取当前时间索引、未来帧或真实状态标签。两项实验均未过预定 clean 门槛。现有动作策略维持已验收版本。[时序配对](/path/to/reports/cosmos_placement_transition_dec07/protocol.md) · [首帧校准](/path/to/reports/cosmos_placement_reference_dec07/protocol.md)

## 2026-12-07 双指垫接触和背景失败阶段

在已暴露的原动作物理重放中，分别用 MuJoCo 指垫与目标碰撞几何记录左／右接触和法向力。连续三次闭夹样本定义持续双指，单侧三连仅在第一次双指前统计。相同原始物理开局独立检查干净与背景两臂，按首选控制器分层。物理信号仅用于诊断，没有给策略开放该输入或拟合开发数据。报告同时保留同一 checkpoint 的旧原生与守卫整条动作上界。[协议](/path/to/reports/cosmos_pad_contact_dec07/protocol.md) · [复核结果](/path/to/reports/cosmos_pad_contact_dec07/findings.md)

## 2026-12-07 基于同世界坐标的双视角交互与真实位移校准

同坐标交互在已验证双相机 DINOv2 投影的加和定位头后加入归一化特征逐通道乘积，并与同维数的同帧四格错位控制比较。位移校准使用原始 clean 示范的首／晚观测，训练有界系数以平衡两时点；固定权重和仅幅度条件给出匹配控制。真实目标位移仅用于训练加权和验证分层，未输入推理估计。其独立物理对照将已暴露同开局的 clean 成功姿态作为诊断参考，纠偏前精确复现轨迹。此真值路径与两项可部署表示实验分开，不当作策略结果。[双视角协议](/path/to/reports/cosmos_dual_view_contact_match_dec07/protocol.md) · [真实位移协议](/path/to/reports/cosmos_clean_motion_trust_dec07/protocol.md) · [物理协议](/path/to/reports/cosmos_close_pose_oracle_dec07/protocol.md)

## 2026-12-08 原始 clean 真实位移的三维重定位

按任务用原始 clean 训练示范固定三维候选范围和旧网格对照，同一冻结 DINOv2 提取两视角候选点特征。对照包括宽范围下的旧视觉权重、同目标监督的窄／宽重训以及固定或自适应保留首帧。自适应权重由训练折外读出拟合。三个负采样种子均通过 clean 门槛，后两种未改变主模型选择。后续读回复用旧动作前缀并独立验证相机与物理初态；真值仅用于测量误差。条件性的局部纠偏保留原动作 DiT、合爪时钟及回退，仅更改参考轨迹的 XY 部分。[本轮方法](/path/to/Conv_AI/alignment/research_week_20261204/wide_clean_relocalization_20261207/protocol.md) · [前缀验证](/path/to/Conv_AI/alignment/research_week_20261204/wide_clean_relocalization_20261207/prefix_protocol.md) · [条件闭环协议](/path/to/Conv_AI/alignment/research_week_20261204/wide_clean_relocalization_20261207/live_protocol.md)

## 2026-12-08 后续抓取前的目标范围诊断

由已执行的夹爪指令与原始 clean 示范库匹配。只有仍匹配的示范一致指向同一个后续物体和同一个检查点，才在计划合爪之前读取固定的双相机 DINOv2。比较首帧沿用、当前窄头与在原始 clean 训练的当前宽头。模拟器位置只用于评分，既有动作逐值复放。24 个背景开局无真实位移达到 1 cm，宽头在 6 个背景和 3 个 clean 开局给出的至少 2 cm 位置更新均使定位变差。按冻结规则未进入闭环。[入选规则与源码](/path/to/Conv_AI/alignment/research_week_20261204/late_target_readback_20261208/replay.py) · [逐例验证](/path/to/Conv_AI/alignment/research_week_20261204/late_target_readback_20261208/verified.json)

## 2026-12-08 首目标物理阶段与高度负对照

单目标场景沿用唯一可移动谓词，多目标场景只在截至当时的原动作夹爪前缀与原始 clean 示范计划一致时确定首目标。指垫和目标谓词来自之前验收的同原始物理起点回放。量化不稳定抓持、移动后未放置、放置后掉落和完成首目标四种阶段。高度对照只改此前 XY 插入的 Z 轴命令，保留同一平移 XY、旋转、夹爪和尾段，维持 520 步总预算。干预所读的匹配 clean 未来接触位置与 Plus 真实几何仅供物理检验。XY 校正有一条完整物理成功，追加高度后终局零成功。[个人源码](/path/to/Conv_AI/alignment/research_week_20261204/first_stage_dec08_source.tar.xz) · [逐例物理归档](/path/to/shared/assets/cosmos_visual_alignment/wide_relocalization_dec07/first_stage_dec08_results.tar.xz)

等时等待核对保留八条开爪等待、完全相同的原动作尾段和总步数。四个证据充分的旧案例中，水平校正、等时等待和水平加高度分别完成 1/4、0/4 和 0/4。摩卡壶只在水平条件完成。物理结果支持这一案例有位置修正机会，策略读取需要另行构造 clean-only 参照。

## 2026-12-08 冻结首帧视觉与 clean 接触模板

用 clean 原示范的目标中心到首次接触手位置的平均偏移，配合冻结的首帧双相机 DINOv2 位置。同模板比较任务均值和乱配图像，并在独立 clean 观察中与本体参照比较。当前首抓样本每个任务只有一个角色，任务与角色偏移相同。只在首目标角色有至少五条训练标签的三个已曝光开局转移，单个不支持角色明示排除。在相同的测试动作前缀、八步插入和原动作尾段里，视觉和均值条件各完成同一首目标，整任务均 0/3。[冻结源码](/path/to/Conv_AI/alignment/research_week_20261204/clean_contact_transfer_source.tar.xz) · [逐例数字归档](/path/to/shared/assets/cosmos_visual_alignment/wide_relocalization_dec07/clean_contact_transfer_dec08_results.tar.xz)

已对摩卡壶个案的四条现有动作完整复放，同时打分两只壶的位置和炉具谓词。原动作只完成第二壶，特权 XY 完成两壶，另外两种 clean 参照都只完成第一壶。保留接管和原动作尾段的配对，结果仅定位到更换第一阶段动作后第二阶段失效，具体驱动因素仍待隔离。[完整谓词证据](/path/to/shared/assets/cosmos_visual_alignment/wide_relocalization_dec07/moka_terminal_readback_dec08.tar.xz)

## 2026-12-08 首次放置触发原生动作规划

使用同一个 clean 接触模板，把冻结首帧 DINOv2 的目标定位转换成一次有上限的八步开爪 XY 校正。两个对照共用首抓控制、动作块频率与 RNG。放爪后用原始 clean 训练过的双相机读出判断首目标，仅实验组在连续两次达到预定阈值时，由检索切换至原生动作 DiT，输入为当前观测和完整原指令。八开局十六条轨迹正式验收为开发结果。物理复放用于区分误触发和触发后的续控失败，真值不进入策略。[源码](/path/to/Conv_AI/alignment/research_week_20261204/moka_visual_replan_dec08_source.tar.xz) · [闭环配对](/path/to/Conv_AI/alignment/research_week_20261204/moka_replan_verified.json) · [物理核验](/path/to/Conv_AI/alignment/research_week_20261204/moka_replan_physics_verified.json)

## 2026-12-08 第二次抓取的腕部与图像位置更新

沿用第一次抓取校正和相同检索示范，从该示范的首次计划开爪算起，等待至少 16 步，再取第二段开爪期间的固定动作块边界。两组以当时本体位置校正参考轨迹的水平分量，实验组另加从双相机原始 clean 训练 DINOv2 读出得到的第二目标首帧至当前位移。腕部残差与下一次闭爪前平滑归零，图像校正平滑进入抓取段并在第二次放爪前归零。使用不变的夹爪顺序与已验收的状态及 RNG 规则。模拟器谓词和双指接触只用于重放分析。单任务旧开发配对没有达到超越原参考执行的标准。[源代码与冻结清单](/path/to/Conv_AI/alignment/research_week_20261204/wide_clean_relocalization_20261207/findings.md) · [私有逐例动作与物理回执](/path/to/shared/assets/cosmos_visual_alignment/wide_relocalization_dec07/moka_second_reanchor_dec08_evidence.tar.xz)

## 2026-12-08 接收区对齐及首帧差分的子目标读出

用原始 clean 示范比较当前帧与本案例首帧差分。接收区在首帧由已训练的场景几何确定，在实时图像用相机标定投影冻结 DINOv2 patch，首帧特征与当前帧来自同一案例和同一世界空间采样网格。模型只读当前本体和图像特征，模拟器谓词只用作 clean 监督及诊断标签。外部单视角差分为预定主要候选，双相机差分在 clean 读出后作为次要探索，用逐值复现旧动作的方式比较。运行时不采样动作。[权重、逐帧读数和作业日志](/path/to/shared/assets/cosmos_visual_alignment/wide_relocalization_dec07/goal_delta_readout_dec08.tar.xz) · [个人源码](/path/to/Conv_AI/alignment/research_week_20261204/residual_goal_readout/findings.md)

## 2026-12-08 在原定开爪时修正物体与接收区的水平位置

对原始闭合命令中双指持续接触且物体移动的留档失败，锚定该次原开爪，插入 12 条等时闭夹命令。机制实验组以模拟器给出的移动物体及目标接收区中心差修正 XY，连续两次无双指接触后停止继续横移。后续原动作保序，总预算 520 步。另直接从两个任务的原始 clean 状态记录读取终点成功关联的目标区进入状态，配对原始 RGB 索引与 HDF5 下一状态并记录开爪与可见尾段。未来读出必须使用观察，不继承本次物理真值。[逐案物理回放和原始 clean 标签](/path/to/shared/assets/cosmos_visual_alignment/wide_relocalization_dec07/retained_opening_geometry_dec08.tar.xz) · [个人源码](/path/to/Conv_AI/alignment/research_week_20261204/pre_release_geometry/findings.md)

## 2026-12-08 放置位置的双相机对齐读出

训练目标为当前物体中心相对接收区的 XY。首帧视觉估计接收区，当前本体给腕部锚点。对齐组按两个锚点周围的相同世界位置从双相机取冻结 DINOv2 特征，固定网格对照与其同维。三个读出共享本体条件、原始 clean 帧、分割与 episode 权重。当前真值物体位置仅用于标签及观察诊断。七条旧 Plus 只复放其记录的动作，不进入训练或调参。本轮没有改变原控制器的接口和正式分数。[已验收的权重及逐帧回执](/path/to/shared/assets/cosmos_visual_alignment/wide_relocalization_dec07/aligned_placement_readout_dec08.tar.xz) · [个人源码](/path/to/Conv_AI/alignment/research_week_20261204/pre_release_geometry/findings.md)

## 2026-12-08 放置目标区的最短位移与限时修正

把放置修正从点目标改为 5 mm 内缩目标区的最近点。槽位的 In 谓词采用原实现的世界轴对齐范围，台面 On 采用固定 Z 的 XY 可行多边形，杯碟用原 3 cm 半径去掉内缩量。输出仅修正水平，不把水平入区当作完整任务条件。真值实验在原开爪处插入 12 个闭夹命令。限时变体把当前剩余横向位移除以旧 clean 估计的每个指令响应量和剩余步数，保持相同 .4 指令范数上限。所有真值输入只用于物理诊断。新读出使用当前 RGB、本体及原初视觉接收区，直接回归区域最小位移，与同条件的先估 XY 再投影对照比较。[逐例动作、统计和权重](/path/to/shared/assets/cosmos_visual_alignment/wide_relocalization_dec07/minimum_region_correction_dec08.tar.xz) · [个人源码](/path/to/Conv_AI/alignment/research_week_20261204/pre_release_geometry/findings.md)


## 2026-12-08 · 双相机对齐放置的直接增量对照

复用已冻结的原始 clean 布丁读出，并从实际检索示范的合格开爪时钟触发。原执行不插入动作，等时等待闭爪静止 12 步。两种位置修正的时间、水平增益和位移上限相同，一种用本体和初始图像确定的接收区，另一种还用两个相机的当前 DINOv2 世界位置对齐特征。两臂额外推理不推进策略的采样索引。七个旧开发案例逐案成败相同。真实闭环证据支持该水平移动在一例有用，本次没有观察到新增视觉特征带来的成功。一个 clean 开局未触发，无法推断触发时的 clean 成功率。


## 2026-12-08 · 区分夹持中的成功判定与释放后的放置

保持真实提前成功的所有命令，按原插入预算静止补足剩余闭爪步数，随后对照接原开爪后段、定腕开爪与定腕继续闭爪。固定的最后八步联合检查任务谓词和指尖接触。等时等待不能在同一早期窗口复制布丁位置修正；两个修正都稳定完成布丁局部目标，但没有新增视觉整任务收益。未完成的四例对应此前从未成立的杯子目标。此处分析来自冻结动作与物理状态，未增加可部署策略或评测分母。


## 2026-12-13 · Object location supervision 的匹配增量

在同一组冻结的双视角 DINOv2 网格和干净已注册观测上，对比空间似然、距离和视角匹配的背景负样本、同一未改动画面内的真实其他物体负样本。在独立验证中先检查两物体强制选择，再检查全图 XY 位置。另一组用同一射线上的 4 cm 与 1.5 cm 候选研究精细位置排序。最后一组逐任务留出，比较仅来源任务先验、腕部本体信息、世界坐标视觉残差与腕部坐标视觉残差。每个留出任务从读出头训练及先验估计中排除。三组保留匹配对照并完成独立复核。发布基础权重见过 libero_all，所有这些头的训练源限原始 clean LIBERO-10。Cosmos 784-token 和原动作专家均冻结。[实验与结果](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/decision.md) · [接收物相对监督及等时物理对照](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/release_protocol.md)

物理先验单独检验开爪前的下移余量。五个旧案例的四组控制都重放相同的位置、命令与抓持前缀。下移使用水平动作控制预算的剩余额度，目标是盘体原点上方 1 cm 的杯体原点。逐案整任务和脱手后 17–24 步稳定放置结果与纯水平修正一致。提前固定 16 步会漏掉残余水平误差最大的两例。下一设计须以实际抓持是否建立和原动作截止时间共同决定是否具备修正窗口。[物理重放](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/xyz_oracle/findings.md) · [接触时钟](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/xyz_oracle/timing_eligibility.json)


## 2026-12-13 · 稳定抓持触发，原开爪时刻不变

固定已经公开的 64 个动作回放。比较原动作、只用原始 clean 示范估计的盘子先验、物理模拟器的当前盘子位置。两种有修正的条件都用相同的真值杯体位置、原动作和水平残差律。有连续三步合格双指接触，且距原计划开爪不超过 12 个命令，才允许改水平分量。保留原 Z、姿态、夹爪值和动作总预算，没有可用抓持窗口照旧计入。clean 监督的可用性审计把示范的常见平面误差范围与任务正式成功判定分别处理。当前实验是定时物理诊断，后续视觉版仍只从原始 clean LIBERO-10 学习。[冻结物理方案](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/contact_deadline/protocol.md) · [训练资料覆盖](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/contact_deadline/clean_support.md)

完成后真实盘子位置在匹配位置先验下新增 8 个杯子终点成功且 0 损失。原动作、先验位置、真实位置的主要 OOD 整任务为 16/48、12/48、17/48。满预算的 clean 可达标签在开爪前 87/87 个窗口饱和。预算允许量必须参与分类阈值，因为将同一个预算从真值和预测中直接相减会退化为普通距离误差。用更短的命令额度重算同一原始帧，46 个训练示范中有 25 个至少包含一次标签翻转。该做法增加动作时间的监督信息，未增加新图像、环境或示范。本轮未训练视觉头。 [完整重放](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/contact_deadline/findings.md) · [短预算监督覆盖](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/contact_deadline/short_budget_support.json)


## 2026-12-14 · 位置监督如何进入释放阶段

原位置头只对原始 clean 示范拟合几何。新标签把当前放置谓词、夹指接触和脱手后的持续观察拆开。训练真值来自逐帧核验的模拟器状态，现有策略推理仍只观察两路 RGB、当前本体和指令。未观察尾段的持续性标签留空。单独的 CPU 探针只用当前本体、任务、角色和时间，不代表视觉模型或闭环策略表现。[相位标签和取舍](alignment/research_week_20261204/object_binding_20261213/contact_deadline/clean_censoring_findings.md)

新的视觉实验固定 DINOv2、相同轻量头和 episode 级样本权重。两个位置监督对照只改变坐标表示，分别为物体和接收物的世界位置，以及物体相对接收物的位置加接收物世界位置。两组都监督当前达成与脱手，使用相同视觉输入、几何维数、训练长度、超参数及评测集。额外比较无几何损失的同结构视觉头和姿态先验。运行前的绝对／相对位置标签不作为测试时输入。[视觉协议](alignment/research_week_20261204/object_binding_20261213/contact_deadline/phase_visual.md) · [原 RGB 入口](alignment/research_week_20261204/object_binding_20261213/contact_deadline/phase_visual_raw.md)

冻结动作专家续接实验沿用原生 784 token、原动作头与训练检查点，控制释放前轨迹并比较立即重规划、复用后缀和不同位置前缀。它的真实盘子坐标来自模拟器，属于机制实验。余目标试验只改指令且仍按原两个谓词评分。两组实验均未训练原策略。[完整开发对照](alignment/research_week_20261204/object_binding_20261213/contact_deadline/replanning_protocol.md) · [指令配对 readback](alignment/research_week_20261204/object_binding_20261213/contact_deadline/remaining_goal_verified.json)


## 2026-12-14 · 同姿态的自然脱手对照

从原始 clean 示范中选取脱手和仍接触的含角色帧。对同任务、同目标的异 episode 样本，匹配源帧时间、双指开度与腕部 SE(3) 距离。在接收物相对位置与阶段目标上增加固定 0.25 权重的成对判别损失。随机负例对照复用相同的正样本、损失、训练更新和三种初始化，只改变负例匹配方式。图像保持原样。固定视觉编码器与动作专家不更新，当前试验测量已有观测的阶段读出与目标位置。已锁定的控制实验仍只对比原有的视觉和姿态门控，不使用这个新配对头。[配对协议](alignment/research_week_20261204/object_binding_20261213/pose_matched/protocol.md) · [同前缀控制协议](alignment/research_week_20261204/object_binding_20261213/learned_handoff/continuation_protocol.md)

## 2026-12-14 · 开爪前接收区判别监督

从原始 clean 成功示范的持续离手终点构建同任务和角色的平面参考区。在接触核验的开爪前窗口，对同一个相对坐标输出使用接收区距离与半径的有符号差来监督在区内外的概率。匹配控制在完全相同的窗口额外拟合原有坐标，两个条件的冻结 DINOv2、基线相位目标、坐标目标、动作专家及 seed 均相同。两个条件已有实际拟合与独立复算。只改初始梯度比例的对照按训练批次固定权重。参考区是示范分布的几何代理。 [数据定义](alignment/research_week_20261204/object_binding_20261213/pose_matched/placement_support_protocol.md) · [匹配实验](alignment/research_week_20261204/object_binding_20261213/pose_matched/placement_fit_protocol.md)

## 2026-12-14 · 开爪前坐标修正、时间与动作选择

同一 v184 10k 策略每次给出八步计划。触发条件是连续至少八条闭合指令后的首次张开。坐标和区域判断使用各自冻结的三种子读出，0.5 为阈值。两者共享相同的坐标修正提案，按原计划位移预测落点并投影到 clean 放置参考圆盘，平均分配到开爪前的闭合步骤，每步水平变化范数上限 0.4。只在计划真正改变时从相同起点重跑。之后依照新的观察重规划，不把不同轨迹看成始终同状态。固定提案的事后上限是每一例两个实测二元结果取较大者再求和。它对改变候选向量或决策时间的策略不构成上界。

位置预测使用当前两视角和手臂状态。运动模型以原始 clean 相对位移作标签，使用七条历史指令和当前已有计划。对照为单一增益与保留总量的逆序拟合。原生预测和动作改变后的位移效应分开评价。对称脉冲、真实位置与提前八步重放均为 CPU 模拟器诊断，绝不输入策略。固定后续动作的稳定定义与原闭环相同。提前预警只看当前提出的动作包和过去的命令。视觉时间诊断仅加入一个当前水平有符号距离，以及同结构的当前真实距离参照。当前真实位置只在诊断使用。协议、表格和适用范围见[研究目录](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/README.md)。

### 原修正动作提前一包的物理检查

把已执行的 h 个水平动作差整体提前八个时刻，逐项保持顺序、向量、每步幅度和总额度。原时段恢复原动作。其余动作、抓手、竖直方向、姿态以及开爪后 24 步均相同。仅保留原生前后两个决策点均双指夹持、前一包闭合且无需新增裁剪的全部样本。原生轨迹与此前物理证据逐项核验。提前执行使用事后信息，属于物理可行性诊断，不能计为可部署策略。

### 2026-12-14 · 开爪前位置监督和候选决策

当前相对 XY 由原始双视角 DINOv2、机械臂、多任务与阶段信息得到。运动模型从 clean 示范学一个当前闭爪命令和的系数，另加过去七条命令各自的系数。非负、两个方向共享，监督时点为开爪前或决策后 16 步。用参考圆盘外的正距离最小化选动作，平局优先改动最小。真实当前位置、原动作运动、额外位移的八种替换组合只做解释。固定后续动作的成败不等于在线任务。判定范围为开爪后第 17–24 步持续在盘上、无指尖接触。

新增非特权约束从原始训练示范估计夹爪局部偏移与盘子世界位置，将视觉位置投影到以推算位置为中心、留一示范误差 90% 分位数为半径的圆盘。另一个独立训练对照以五选项的圆盘外距离减原动作距离，回归四项相对代价。教师用训练中当前真实 XY 和同一冻结运动模型，物理回放结果不入训练。两个控制分别是额外坐标监督、相对代价改用坐标监督的数值系数。只在 clean 离线评分。见[方法、假设与证据](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/after_release/paper.md)和[复核说明](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/after_release/reproduction.md)。

## 2026-12-14 · 检查动作之间的代价差能否监督物体位置

冻结双视角 DINOv2、视频模型与动作策略，保留已有 96 隐层定位和阶段读出。原计划位移仍由过去 7 步与未来 h 步计划和共同预测。只对修正量把历史拟合的 0.660 mm/单位改为同一批 154 个 clean 窗口单系数拟合的 5.604 mm/单位。匹配版把预测和目标的代价差各乘 0.117779 再计算 MSE，未缩放版保留作对照。相同采样顺序、种子 7/11/17，各 700 步。额外监督只取 145 个训练窗口，不含模拟编辑结果和评测环境。

固定后续命令，持续放置要求开爪第 17–24 步每步都满足角色条件且无接触，t+16 单独记录。若所有候选落在示范盘内，四个相对代价均为零。定义 G 为实测最优放置分减去几何最低代价集合中最差的放置分。它是这组有限动作上以几何后悔值线性约束实际损失所需的最小非负截距，按窗口事后计算。原监督的 G 在 2/21 clean 验证窗口及旧扰动 10/27 窗口为 1。它不等于控制器实际错误率。合并三种子的新头未超过原示范，不能据此宣称 OOD 改善。

[中文报告](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/clean_physics/README.md) · [12 页英文研究稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/clean_physics/paper.pdf) · [逐例最优动作](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/clean_physics/guarantee.csv) · [旧扰动复核](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/clean_physics/old_panel.csv) · [独立解压复算通过的证据包](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/clean_physics/clean_physics_evidence.zip)

## 2026-12-14 · 相同修正提前八步的配对检验

保持 v184 视频与动作权重固定，按角色对齐物体减接收目标 XY。令 n 是开爪所在包开头，h 为包内开爪前的命令数。n−8 或 n 起连续改 h 条水平命令，两个时点使用相同逐步限幅，其他命令及后续 24 步不变。第 17–24 步逐步满足角色谓词且无手指接触才计入持续放稳。这是已知开爪时间的动作回放。

308 个 clean 示范内 33,537 个闭爪时刻拟合非负八阶手腕响应。用 131 条示范的 154 个窗口估计相对物体传递系数 1.147。原生 n+16 相对静态估计的误差差值 −1.10 mm [−4.04, 1.97]。修正时机可改变物体位移，无法据此推断闭环收益。对最近目标中心的规则，分别计算共同定位误差和各动作独立误差的精确容忍距离。1767 分别为 16.35 和 2.04 mm。

开爪预警使用 2,601 个可标注原始窗口。另用 5,479 个时刻学习目标抓取是否发生过，输入只看当前以前的动作和开局估计。与时间及连续闭爪控制相比，DINOv2 在两个时点和两个 clean 策略中没有改变任何二元判断。末包检索 15 个没有双指接触的窗口误放行 11 个。历史事件与当前接触需要分开监督。所有新拟合只用 clean LIBERO-10 原始示范，未用干预结果拟合。

[中文结果](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/earlier_packet/README.md) · [11 页英文研究稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/earlier_packet/paper.pdf) · [逐窗口结果](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/earlier_packet/cases.csv) · [视觉修正](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/earlier_packet/substitution.csv) · [接触检查](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/earlier_packet/carry.csv) · [独立复算记录](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/earlier_packet/reproduction.md) · [证据包](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/earlier_packet/timing_evidence.zip)

## 2026-12-14 · 接触条件下的物体坐标监督

冻结双相机 DINOv2 读出与原动作策略。分别预测场景相对向量 f、接收目标位置 r 和当前双指接触概率 p。仅用干净训练示范中真实双指接触帧拟合物体位置 o，匹配比较绝对世界坐标、相对手腕平移和相对手腕刚体坐标，最终读出 (1−p)f + p(o−r)。目标记忆只平均接触分支的当前及上次接收目标预测。图像消融仅限物体分支，概率和场景分支原样保留。真实坐标、真实修改效果和错帧交换只作独立事后诊断。物理评分使用开爪后第 17 到 24 步持续脱手并满足目标条件。按 10,000 次示范配对重采样报告不确定性。定位收益没有转化为稳定的额外放置收益。

[固定比较](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/current_contact/anchor_plan.md) · [单步历史](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/current_contact/history_plan.md) · [反事实对照](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/current_contact/action_audit.md) · [复核入口](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/current_contact/REPRODUCE.md)

## 2026-12-14 · 预测原动作位移和修改带来的额外位移

保持原检索、场景估计、当前双视角特征及接触概率。用旧手腕响应模型作先验，以配对干净训练状态在第 16 步的物体相对接收目标 XY 为标签。回归原动作位移及四个有符号修改相对原动作的额外位移。分开学习的误差为原动作平方误差与四个响应平方误差均值之和。联合学习将该项与修改后端点平方误差均值各赋一半权重。两者正则系数均为 10，按示范等权。修改量为零时预测响应严格为零。只看前七步和当前动作块开爪前的命令，接触概率低于 0.5 保持原动作，后续每八步按手腕反馈修正。训练标签使用固定后续序列，开发记录保留在线反馈。选择时不读真实物体坐标或未来。事后已知真实端点、最佳结果和随机方向均只做诊断。

[目标与对照](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/predict_release/loss.md) · [动作与监督实现](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/predict_release/forecast.py) · [闭环执行](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/predict_release/play.py) · [证据复算范围](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/predict_release/REPRODUCE.md)

## 2026-12-14 · 定位修正如何通过手腕反馈传到物体

保持视觉接收目标、接触概率和检索示范不变，接触预测低于 0.5 时保留原动作。按计划开爪时刻匹配两个动作块的修改方向、幅度和持续步数，提前 8 步或临近开爪执行。参考位置实验只在下一次重规划时加入预测的手腕平面位移，随后恢复。该改动在本控制器上数值近似直接平移下一整块 8 条命令，同时影响闭爪和开爪段。事后按首条开爪命令拆开，不能将其解释为精确物理脱手时刻。固定运动预测及接触门控，把估计位置连续移向真实坐标仅用于诊断。在 230 个允许操作的开局，真实坐标替换使 70 个选择改变，整项成功从 174 到 172。没有把模拟器真值加入策略输入。

[主方案](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/shift_feedback/protocol.md) · [动作选择](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/shift_feedback/rule.md) · [分段验证](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/shift_feedback/split.md) · [离线核对范围](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/shift_feedback/evidence.md)

## 2026-12-14 · 独立检验与位置误差范围

保持同一视觉接收目标、接触判断、示范检索与运动预测。用训练示范的任务中位数抓取偏移，固定提前修正方向。只改变下一次重规划的手腕参考。腕部视觉定位专家作为次要比较，每个起点共享相同分支的物理结果。预定检验没支持净成功提升。

冻结动作集合、接触判断与运动预测后，每个方向按到负预测位移的距离划分最终相对位置的 Voronoi 区域。以真实相对位置为圆心、单例原误差乘给定比例为半径，求每个圆能选中的动作及其整项任务成功上下界。闭门时仅保留原动作。新开局最先未覆盖的方向保留未知标记，主结果封存后另补齐全部方向并验证每一个原界限。均值误差不具有逐点上界的含义。真值仅用于事后查表。

[主方案](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/confirm_feedback/protocol.md) · [推导](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/confirm_feedback/geometry.md) · [事后补充方案](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/confirm_feedback/followup.md) · [物理对照](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/confirm_feedback/full_actions.csv) · [完整范围](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/confirm_feedback/full_bounds.csv)

## 2026-12-14 · 接收位置估计与动作选择

每个任务用训练示范首帧的目标 XYZ 均值和固定相机标定选取 48 × 48 区域。对齐同任务内图像特征差分与接收目标 XY 位移，解析解等价于中心化岭回归。比较固定均值、原实时视觉、开局检测器、整图 DINOv2、局部 DINOv2、局部 RGB、任务内循环错配标签与原动作。只替换显式接收位置，原检索、手腕跟踪、接触分数、典型抓取偏移和相对位置回退保持不变。控制器不读物体真值或未来。

在五个候选间，位置修正对任意一对动作的平方代价差有线性影响。计算到最近决策边界的距离并复核全部动作。按原协议只执行不同选择。事后把真实接收位置代入固定打分，未测九项给出区间，整项成功 1,576 至 1,585。此界仅适用于相同打分及动作集合。

[研究方案](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/receiver_alignment/protocol.md) · [位置实现](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/receiver_alignment/receiver.py) · [选择规则](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/receiver_alignment/decisions.py) · [逐例边界](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/receiver_alignment/boundaries.csv) · [证据范围](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/receiver_alignment/research_limits.md)

## 2026-12-14 · 从接收目标位置偏移到任务成败边界

冻结示范检索控制器、接触概率、抓取偏移与备选动作。局部 DINOv2、RGB、逐通道像素秩、去除六个外观方向和逐通道标准化共享裁剪、训练标签与岭回归强度。训练只用干净示范。隔离地改变接收目标视图，原始相机数据只用于配对参照、控制器其他路径和审计。先封存选择，再关联每个动作记录的任务条件。

把五个动作在位置空间写成最近点选择。计算到其他动作区域和相反任务结果区域的最短距离，后者需要事后真实模拟结果，不能作为部署输入。全部成功和全部失败的动作集合单独报告。该界限只描述固定控制器、有限动作和已测初态。

[协议](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/receiver_transfer/protocol.md) · [读出](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/receiver_transfer/location.py) · [动作与结果半径](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/receiver_transfer/geometry.py) · [诊断](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/receiver_transfer/diagnostics.md) · [核验](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/receiver_transfer/REPLAY.md)

## 2026-12-14 · 固定首次放置，在下一次抓取附近更新水平反馈

读出器使用训练示范初始外部相机的 48 × 48 固定裁剪，监督另一个物体的 XY。原场景读出与局部读出分别配原空间权重、抓取时钟权重。另测均值和错位标签。抓取时钟来自选中训练示范的夹爪转换。每 8 步在指定时间窗修改水平反馈目标，限幅 20 mm。完成条件保留所有谓词。第一动作、开局与可编辑前缀逐条核对。

最靠近抓取的 1,536 个反馈时刻，原空间权重均值 0.9579，Local 与 Rewarp 平均相差 0.713 mm。时间窗两侧平均差 3.794 mm。该界属于参考位置，不能约束闭环结果。

[模型](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/second_grasp/target.py) · [执行记录](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/second_grasp/paired.csv) · [权重分解](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/second_grasp/contrast_weights.py) · [效应](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/second_grasp/effects.csv) · [重放说明](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/second_grasp/REPLAY.md)

**搬运诊断补查。** 186 条干净训练示范中只有 1 条在记录终点未满足第二件的放置条件，42 条验证全满足。原控制器的 208 次第二件未放好里有 116 次达到至少四步双指接触。现有接触标记不能识别全部失败。验证示范缺少反例，未训练新判别器，未将评测失败用于训练。[证据与限制](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/grasp_feasibility/README.md)

## 2026-12-14 · 在静止位置和随手腕移动的参考点之间预测物体位置

训练监督取实测物体向两点线段投影后的截断系数。对照预测双指同时接触，其余输入、重建和加权岭回归相同。使用当前外部与腕部冻结 DINOv2 特征、手腕姿态、指间位置和开局定位。固定时间 H 是计划闭合动作开始后实际执行 24 条指令的状态。真实物体位置和接触只作原始训练监督及事后诊断。保留直接坐标、静止、随手腕移动、仅机器人状态、视觉错配等对照。投影下限与训练标签分组贡献独立核验。方法只作估计，未用于闭环动作。补充曾经接触的训练目标，以及用双指接触训练帧直接学习物体相对手腕的三维偏移，均为事后分析。后者只在 H 用两路图像，8 步后以实测手腕姿态更新位置，真值抬升仅作分组。[诊断方案](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/carry_state/relative_plan.md) · [完整估计](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/carry_state/relative_cases.csv)
[协议](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/carry_state/protocol.md) · [公式和拟合](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/carry_state/anchors.py) · [逐例分解](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/carry_state/contribution_cases.csv) · [相机修复](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/carry_state/camera_repair.md) · [结果和局限](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/carry_state/README.md)

## 2026-12-14 · 直接读出手腕相对物体偏移的独立复验

采集前固定 186 条原始 clean 训练示范中 640 个双指接触帧拟合的读出参数摘要，严格保持原动作控制。主比较是 H + 8 时只看机器人与加入 H 时外部和腕部图像的水平误差，两者使用同时更新的手腕位姿。无未来图像、测量标签、Plus 或轨迹反馈参与拟合。全体可用起点是主样本，抬稳只作事后拆分。见[预定方案](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/relative_validation/protocol.md)、[相机标定](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/relative_validation/calibration.md)、[复算](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/relative_validation/REPLAY.md)。

## 2026-12-14 · 握持后物体位置监督的动作检验

复用原训练示范的 640 个双指接触观察和固定读出。第二件物体计划闭合后执行 24 步，在腕部坐标系估计物体中心。用检索示范握持偏移减去当前估计，旋转到世界坐标，限幅 20 mm，每八步只调整原参考水平分量。时钟、前缀、上游视觉和动作反馈规则固定。比较无修正、状态、视觉和错配。禁止用测量标签决定介入。四臂新开局 3,072 条逻辑结果，3,045 条不同计划重放。另有旧开发组 6,081 条不同计划重放，不合并样本。见[协议](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/wrist_control/protocol.md)、[方法和结果](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/wrist_control/wrist_placement.md)与[匹配检查](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/wrist_control/REPLAY.md)。

## 2026-12-14 · 同一策略在不同放置容差下的检验

固定上轮腕部相对偏移预测与动作，保留原任务成功门槛，在首次完整成功时将第二个物体目标的水平范围从一半到原宽度积分。盘子按 30 mm 半径，站点 On 与 In 按运行时尺寸与矩阵分别计算。原任务失败为零分，所有阈值共享同一开局。另在原终止后追加 16 次零位移开爪指令，后 8 步须持续满足全部目标且第二物体不再接触手指。后者是自定义诊断，不改变原始成功记录。共 3,072 个逻辑结果与 3036 条不同计划的物理执行。见[事前方案](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/placement_tolerance/protocol.md)、[公式与结果](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/placement_tolerance/placement.md)和[复算说明](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/placement_tolerance/REPLAY.md)。

## 2026-12-14 · 物体跟随监督与移除夹爪接触

对每条 clean 示范以 8 步腕部刚性运动预测第二物体位移，将真实位移投影到静止与刚性运动之间，以预期运动平方在示范内加权。比较同权重与等权的双指接触监督、状态读出及同任务图像错配。仅当前双视角与机器人状态进入视觉预测。移除指定接触所得的实际高度差只用于评分。共 1,878 对窗口，固定状态和高层指令，动作反馈可以分歧。松爪后另做探索性手指与夹爪主体分别移除，检验原任务连续目标，不以接触消失奖励干预。见[主协议](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/physical_support/protocol.md)和[探索性补充](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/physical_support/factorial.md)。

## 2026-12-14 · 物体位置监督与第二次松爪时机

保留共同的初始场景检索和每 8 条命令的手腕反馈。在计划第二次合爪后执行 24 条指令时，读出物体在手腕坐标系中的三维位置。把示范名义放置目标分别变换到正常、提前 4 条指令的手腕坐标系中。只有垂直两点等距平面的分量影响选择。冻结相同特征时，直接用这个分量做岭回归，687 个提案全部与三维读出后投影相同。比较原计划、能提前就提前、双视角、机器人状态、任务中位数和同任务错配图像。真实偏移与事后上限只用于诊断。手指脱离、连续保持目标独立判分。见[预设协议](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/release_timing/protocol.md)、[几何推导](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/release_timing/boundary.md)、[直接标量监督](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/release_timing/reduction.md)、[事后检查](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/release_timing/exploration.md)。

## 2026-12-14 · 从物体位置到松爪造成的位移差

按示范时钟从共同物理状态出发，只把第二个物体的松爪提前 4 条指令。16 步后在各分支测量物体相对接收目标的水平坐标，两者之差提供动作效果监督。每条训练示范用排除自身的冻结双视角 DINOv2 读出握持偏移。当前手腕、过去 8 条命令和示范中已知的 4 条名义动作形成 3 组平移与转动力臂。6 组向量共用 12 个岭回归系数。推理按两候选到目标中心的距离选择。未来真值替换只在事后使用。线性、相同输入与惩罚下，分别回归两分支再相减和直接回归差值数值等价。实验使用检索与手腕反馈控制器。
[协议](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/outcome_dynamics/protocol.md) · [事先固定的对照](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/outcome_dynamics/estimator.md) · [受测案例曝光说明](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/outcome_dynamics/addendum.md) · [离线诊断](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/outcome_dynamics/interpretation.md) · [复算](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/outcome_dynamics/REPLAY.md)

## 2026-12-14 · 根据手腕附近的物体位置选择是否修改轨迹

使用固定的 6 个 clean 任务，排除查询示范，用初始布局选 6 条不同动作。第二次计划闭合后 24 个指令处的 DINOv2 双相机表示加机器人状态读出手腕坐标系物体偏移。相对参考握持偏差旋转至世界坐标，改水平反馈目标，上限 20 mm。整项任务成败差提供带符号的效用标签。冻结验证选择后计算验证分数。将 6 条示范按场景打包，在任务内重采样。真实物体位置代入仅作事后刚性握持诊断。无新 Plus 评测、无 Cosmos 更新。
[固定协议](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/wrist_selection/protocol.md) · [模型与门槛](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/wrist_selection/decision.md) · [物理诊断](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/wrist_selection/diagnostic.md) · [上限](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/wrist_selection/opportunity.md) · [复算](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/wrist_selection/REPLAY.md)

## 2026-12-14 · 手腕修正对物体水平余量和任务完成的配对影响

保留按真实初始布局配准的示范检索控制器和两路 DINOv2 视觉位置读出。每个新开局取同任务最近的训练示范，第二次闭爪指令后 24 步看一次图像。只修正水平手腕目标，保持开爪计划。相同起点记录原动作与修正动作，按各自首次成功停止计分。另取开爪前和之后 16 步的物体原点到水平边界的有符号余量。以修正相对原轨迹的差作为连续监督。训练集 182 个有合格参考的开局、970 对，全任务拟合四参数 Huber 回归，验证及新评测不参与训练。该模型只用于预测。所有干预成败均按原始环境条件。真实初始布局限制了结论范围。
[新开局协议](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/placement_margin/prospective.md) · [学习标签](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/placement_margin/continuous.md) · [单比例对照](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/placement_margin/shrinkage.md) · [几何约束](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/placement_margin/limits.md) · [复算](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/placement_margin/REPLAY.md)

## 2026-12-14 · 按物体位置检索整条示范，检验历史成功率和分目标监督

使用冻结 DINOv2 双视角位置估计与初始本体状态，先按手腕相对布局和旋转取同任务 6 个候选。用 186 个 clean 训练开局的 1,116 条其他示范转移结果拟合。历史标签源自真实初始位置配准。用加一平滑的训练成功率做朴素对照。整任务模型以 31 维几何量和任务、示范编号预测整体成功。分目标模型以同样输入预测第二放置和其余条件，按概率乘积排序。各自只执行所选参考轨迹，每 8 步根据手腕状态作反馈。旧开发集只读取封存的起始相机图像，按原始物理状态执行所有候选，不接 v184。两张表均为开发研究。
[训练定义](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/goal_selection/method.md) · [外部子集](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/goal_selection/exposure.md) · [逐起点结果](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/goal_selection/stats/by_start.csv) · [同示范分析](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/goal_selection/stats/same_motion_counts.csv) · [下一项计划](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/goal_selection/next.md)

## 2026-12-14 · 图像定位误差、示范配准与重复输入核验

使用原始双相机 DINOv2 位置分布的 XY 方差和。用四折训练误差拟合非负截距和斜率，验证按任务内完整开局配对重采样。门槛失败后只进行存档诊断。按训练示范中两个已知物体接触时刻各取本动作块和前一块，分解参考路径平移与真实物体初始位移之间的差。固定图像比较不同示范，固定示范比较不同外观，两者分别计分。模拟器初始位置只在分析时使用。核对全部已计划扰动并另报原始图像和模型输入两级去重。绝对位置与相对位置联合监督仍是后续假设。
[校准协议](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/registration_uncertainty/protocol.md) · [几何诊断](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/registration_uncertainty/measurement.md) · [物体对应](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/registration_uncertainty/specificity.md) · [重复输入](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/registration_uncertainty/distinct_inputs.csv) · [复算流程](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/registration_uncertainty/REPLAY.md)

## 2026-12-14 · 位置与位移联合监督及绝对坐标的配对控制检验

以原 DINOv2 双视角首帧位置分布为起点，保留 81 点网格、先验、交叉熵和 L2。对每个放置关系，令 u、v 为物体与目的地的水平误差。绝对位置附加项为 (‖u‖²+‖v‖²)/2，联合项只多出 −u·v/2，坐标空间的对角曲率相同。固定模型后独立复核所有位置与梯度。闭环后续对照仅为原模型和绝对位置，按检索与位移修正交叉，其他输入与八步反馈一致。新开局已用于定位诊断，任务成功率限于探索性的 clean 结果。原 v3、旧 Plus 开发和保留清单均不变。

[训练与定位](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/joint_location/protocol.md) · [后续闭环协议](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/joint_location/closedloop.md) · [归档复现](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/joint_location/REPLAY.md)

## 2026-12-14 · 分离示范库后的物体位置监督与外观检验

固定双相机 DINOv2 与历史选取规则。仅用 clean 训练。以同一示范为参照，比较原始位置分布与附加绝对 XY 损失对手腕目标的影响。两组均从各自定位子集重估网格、尺度、先验和分类器。按运动子集内其他六条示范重建 1,116 对历史。执行中只读首帧、任务和手腕反馈。每个物理开局保留两折与所有外观，按开局成组重采样。使用已见模板的自定义开发检验，不计入 LIBERO-Plus 正式成绩。独立复核和首次失败均有记录。

事后提出将多个位置对共享图像特征的导数先按轨迹权重相加，再计算平方范数。24 个导数检查通过，组内相关均值 0.109，简单方差参照 0.189。未做新训练，没有该损失的闭环成绩。

[训练协议](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/independent_field/protocol.md) · [轨迹映射](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/independent_field/geometry.md) · [敏感性实现](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/independent_field/field_sensitivity.py) · [复核路径](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/independent_field/REPLAY.md)

## 2026-12-14 · 物体位置监督与手腕目标稳定性

在 Absolute 上按 4 × 10⁻⁶ 加入手腕名义 XY 位移对双相机特征的导数平方范数。每条定位训练示范只使用自己的路径，先对位置导数做轨迹权重求和再取平方。额外 Ridge 在冻结 Absolute 处匹配新增损失值。保持原检索、主干、手腕反馈和测试起点。独立重建 9,216 组有限变化。线性近似没有充分覆盖背景变化。测试边界和结果见本轮记录。

[协议](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/stable_location/protocol.md) · [训练代码](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/stable_location/train_stable.py) · [有限变化](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/stable_location/finite.md) · [证据复算](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/stable_location/REPLAY.md)

## 2026-12-14 · 均匀位置监督与轨迹加权的配对检验

保持 Absolute 坐标目标。Stable 用每条 clean 示范的 WᵀW/K 作为位置导数的权重，Equal 由同一训练集上冻结 Absolute 的值确定统一权重 cI。比较共享的 12 套分组，不筛选开局。候选采样格子完全分离时交叉项和梯度均为零。以两种位置分布的混合协方差和概率差给出名义指令上界，仅对相同观察和反馈状态成立。另用旧开发集离线尝试通道共享变化，误差增大，未投入闭环。

[固定方案](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/weight_test/protocol.md) · [训练实现](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/weight_test/fit.py) · [有限变化](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/weight_test/finite_plan.md) · [复算](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/weight_test/REPLAY.md)

## 2026-12-14 · 物体位置偏差的代价与闭环对照

在真值布局上单独给一个位置施加正负 10 mm X 或 Y 偏移，保持场景和示范不变。原本成功的执行上，按任务、分组、位置和轴计算平滑失败率。仅用定位训练半组估计成本，验证时换用另一半动作库。以风险加权预测位置对冻结 DINOv2 网格的导数平方，训练时在 Absolute 参考解处匹配 Equal 的附加惩罚。只将预先指定的 Axis 投入开发闭环，Site 留作离线对照。主检验固定示范选择与反馈。成本预测与控制收益分别检验，四面板历史策略结果另列。

[方案](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/role_cost/protocol.md) · [训练](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/role_cost/train_cost.py) · [风险分解](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/role_cost/decomposition.md) · [重算](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/role_cost/REPLAY.md)

## 2026-12-14 · 多物体位置误差与任务成功

固定物理状态和动作参考，穷举三或四个物体位置的 8 或 16 个组合。用演示中实际观察到的误差、其他训练场景的误差和两种冻结定位模型的预测构成三类测试。用完整的训练结果表分别估计单物体和两物体的正交效应。Main 和 Pair 共享所有单物体系数。Pair 额外读取两处估计的相对几何与对手腕轨迹的共同影响。真值坐标、替代执行的成功标签和未来观测不能进入选择器。仅受控诊断用真值选动作参考，开发评测使用已有视觉检索。用整数证书判断线性与二次阈值表达能力，用不相交反例与可达标记验证单调性错误下限。

[协议](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/combined_errors/protocol.md) · [训练](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/combined_errors/policy.md) · [代码](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/combined_errors/decide.py) · [核验](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/combined_errors/REPLAY.md)

## 2026-12-14 · 连续物体位置与离散动作选择

冻结两套图像定位器，在每个定位子集另拟合直接回归。利用双视角位置分布、回归值和先验预测连续坐标相对中点的残差。将残差与逐个切换位置对示范手腕轨迹的影响作内积，以训练任务留一方式校准为成败变化的一半。按验证示范和物理开局配对。真实布局仅用于受控参考动作选择、训练标签与事后诊断。对整组切换、其他开局决定和连续坐标的对照只作探索。未改变原 Cosmos 动作头协议。

[协议](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/site_value_20261214/protocol.md) · [代码](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/site_value_20261214/value.py) · [误差基线](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/site_value_20261214/sanity.py) · [复核](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/site_value_20261214/REPLAY.md)

## 2026-12-15 · 连续平面坐标修正与示范迁移的闭环对照

冻结 DINOv2 双相机特征和既有定位读出，沿用 186 条干净训练示范。在原始头与 Equal 的平面位置中点上预测连续残差，直接改变已选示范的腕部目标。每八个命令根据实测腕部姿态纠偏。同一输入保持动作库检索结果、高度、夹爪、终止规则和初始状态一致。强基线用局部描述符直接回归坐标。探索对照分别排除本任务对共享七系数校准器的标签贡献，或在预测路径上约束每处为三个头的凸组合。真实坐标只用于历史训练和事后诊断。几何下界不能约束成功率。独立于 Cosmos 动作头和正式评测。

[主协议](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/protocol.md) · [校准对照](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/transfer/plan.md) · [几何分析](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/assay.py) · [投影执行](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/projection/plan.md) · [重算](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/REPLAY.md)

## 2026-12-15 · 新外观下的位置修正与场景交换

每组包括两盏灯的参数、周期桌面材质及外部相机噪声模型。固定 Continuous 和 Kernel、186 条干净示范与两套互补划分。相同起点采用共同的示范、控制器和夹爪时序，整组重采样。补充干预在同组、任务、扰动和划分的两个起点之间交换整个平面修正量 C − K，验证修正量分布不变而归属改变后的控制效果。交换对照依赖第二个场景，只用于诊断。分别核验位置误差的配对内积和腕部目标误差的共享项与变动项。自建测试与既往 LIBERO-Plus 子集分开汇报。

[预定主检验](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/protocol.md) · [交换干预](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/swap/plan.md) · [计算](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/metric.py) · [复核](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/REPLAY.md)

## 2026-12-15 · 手腕示范以外的物体位置监督

从每条干净示范中选水平移动最大的两段夹紧动作，用开合时刻的腕部 XY 作为基线标签。两类位置监督分别把对应的中心化训练标签替换为物体与接收区域的初始 XY。图像特征、手腕读出的共同检索、原动作、时序和反馈保持一致。执行时预测查询与所选参考图的位置差。额外离线诊断计算允许每次位移单独使用真值选择最优缩放的几何误差下界，没有运行该假想策略。该实验不更新 Cosmos。

[协议](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/protocol.md) · [读出](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/fit.py) · [控制](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/simulate.py) · [分析](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/analyze.py) · [复现](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/replay.py)

## 2026-12-15 · 位置监督的方向修正与抓取验证

在同一初始图像和同一示范上，按四个开合事件分解二维位移。A 来自手腕读出，B 来自位置读出。L 把 B 投到 A 所在直线，T 使用 A 加 B − L。主比较 B − L。另以 N 表示与 B 等长且在该直线上最接近 B 的位移，M 为 B 关于该直线的镜像。N、M 为看过主结果后增加的对照。等长只约束事件位移。手腕跟踪、插值及物体移动可继续改变闭合时误差。各组仅根据初始图像与本体感知控制，物体真值只进入离线诊断。单一冻结拟合、自建扰动及固定任务的限制适用。

[实验与代码](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/transport_stages_20261215/transport.zip) 内查看 GUIDE.md、vector_protocol.md、first_pick_protocol.md、norm_protocol.md 和 verified/paper.pdf。

## 2026-12-15 · 物体位置监督下的首次抓取与放置

同一特征、正则及样本上的线性平滑算子分别拟合物体坐标和手腕相对坐标，相加会还原手腕预测。使用 3,300 份输入复核中心化关系。独立方法以示范动作的 22 维局部特征预测首次抓取偏移，按任务和位置排除被选中的示范，参考平移上限 15 毫米。补充实验按示范旋转把该平移带到首次放置，核对同向和反向干预前逐步对齐。代码中放置反向用 M，论文用 F 以区别前轮镜像。无在线物体真值。

[抓取协议](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/grasp_targets_20261215/protocol.md) · [估计](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/grasp_targets_20261215/estimate.py) · [干净验证](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/grasp_targets_20261215/validation_protocol.md) · [放置补充](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/grasp_targets_20261215/release_protocol.md) · [逐例抓取](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/grasp_targets_20261215/paired.csv) · [逐例放置](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/grasp_targets_20261215/release_paired.csv)

## 2026-12-15 · 物体位置监督跨控制器验证

固定 DINOv2 读出与干净示范训练。按场景全名映射训练与 Plus 序号。A 学手腕，B 学物体加均值偏移。原生 v184 10k 只在第一次夹爪闭合时加一段 XY 修正，原动作头与后续重规划不变。示范控制使用同一条干净参考轨迹和四个事件位置。两组控制方式间还存在控制时长、反馈和终止差异。另用 186 条干净示范拟合八个运动响应系数，只在独立局部实验中调整方向。不能从局部距离推出任务成功。

[完整名称](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/mapping.csv) · [冻结规则](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/rule.md) · [部署对照](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/paired_transfer.md) · [运动诊断](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/lag.md) · [方向干预](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/local_direction.md)

## 2026-12-15 · 物体位置监督与闭合前的运动响应

在同一 v184 原生 784-token 接口上，将腕部 A、物体 B 分别配对到 CA、CB。修正只在首次提议闭合的 8 个动作改变 XY 方向。保留每个分支的目标、幅度、时机和后续重规划。沿用 186 个干净训练示范拟合的 8 个响应系数。45 个触发的扰动场景中，CB 相对原生的闭合前平均位移 1.48 毫米，向参考点靠近 1.14 毫米。几何界只描述这次测得的位移，没有推导控制性能上界。参考点及仿真接触记录只在评分时可用。

[预案](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/response_20261215/protocol.md) · [几何](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/response_20261215/leverage.md) · [逐例](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/response_20261215/cases.csv) · [物理变化](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/response_20261215/response.csv)

## 2026-12-15 · 提前一组动作与物体位置预警

原生 v184 使用原动作头。报警只使用已执行动作和当前提议的八个全开动作。命中要求首次闭合在下一组。报警后由同一个腕部预测选择抓取槽。A 和 B 分别向腕部目标、物体加平均抓取偏移目标提出等长修正，配对现在与晚八步。保持后续原生命令，测量闭合前的 XY 变化。真实位置只参与评分。独立的轨迹报警器比较只配准起点、平均终点、腕部、物体和镜像预测，训练内部交叉拟合阈值。交叉替换利用同起点两种外观的已存路径和首帧估计，属于事后诊断。报警与任务成功分别统计。

[时间规则](/path/to/Conv_AI/alignment/research_week_20261204/reach_timing_20261215/protocol.md) · [物理对照](/path/to/Conv_AI/alignment/research_week_20261204/reach_timing_20261215/local_protocol.md) · [路径规则](/path/to/Conv_AI/alignment/research_week_20261204/reach_timing_20261215/route_protocol.md) · [异起点复查](/path/to/Conv_AI/alignment/research_week_20261204/reach_timing_20261215/archive_protocol.md) · [交叉替换](/path/to/Conv_AI/alignment/research_week_20261204/reach_timing_20261215/exchange_protocol.md)

## 2026-12-15　物体位置监督与手腕预测的方向差异，分阶段动作控制器

保留双相机首帧 DINOv2 读出、任务编号和每步手腕反馈。对 clean 示范中两个主要搬运阶段做时间配准，每个任务拟合一个运动。执行时不检索示范。A 从手腕标签预测相对平均位置的位移。B 使用物体与目的地坐标以及训练平均偏移。L 把 B 投影到 A 所在直线。C 取同一直线上离 B 更近的等长向量。L 和 C 也使用 B 的信息。主要方向比较为 B 减 L。部署方案的整体标签比较为 B 减 A。所有组共用同一拟合下的运动模型。新起点以 64 个外观组配对，保持两份训练、全部六任务和 clean 同组。扣除 clean 后的额外收益对任务构成敏感。此方法与原 Cosmos 视频策略的单次修正分别报告。

[首阶段](/path/to/Conv_AI/alignment/research_week_20261204/phase_policy_20261215/protocol.md) · [新起点](/path/to/Conv_AI/alignment/research_week_20261204/phase_policy_20261215/combo_protocol.md) · [控制器](/path/to/Conv_AI/alignment/research_week_20261204/phase_policy_20261215/primitive.py) · [复算说明](/path/to/Conv_AI/alignment/research_week_20261204/phase_policy_20261215/GUIDE.md)

## 物体位置监督在原生动作流中的传递与闭环核验（2026-12-15）

双视角初始图像的 DINOv2 特征与同一线性读出，标签为手腕或物体加训练平均偏移。两种方向对照共享预测。原动作头读取八路 784 个 token 的视频表示。在第三次速度评估，用八步末端响应求最小范数平面命令修正，第四次评估仍由原策略执行。保留原噪声种子与夹爪机制。对同状态、同视觉条件进行四个方向的固定幅度测试，并核对原命令、真实引导、直接相加和仅保留平面变化的八步物理分支。局部对照不计为完整成功率。实际任务只引导抓取，与覆盖放置的阶段控制器有系统差别。原生视频与动作权重均冻结。

[方案](/path/to/Conv_AI/alignment/research_week_20261204/contact_flow_20261215/protocol.md) · [引导](/path/to/Conv_AI/alignment/research_week_20261204/contact_flow_20261215/grasp_field.py) · [采样](/path/to/Conv_AI/alignment/research_week_20261204/contact_flow_20261215/guide_sampler.py) · [机理边界](/path/to/Conv_AI/alignment/research_week_20261204/contact_flow_20261215/mechanism.md) · [配对量](/path/to/Conv_AI/alignment/research_week_20261204/contact_flow_20261215/effects.csv)

## 同一物体位置修正移到最后一次速度更新（2026-12-15）

沿用原动作专家与八路 784-token 视觉输入，第三次速度更新时计算八步 XY 修正，不改变第三次输出，在第四次速度更新时施加。比较手腕 A、物体 B、投影 L、等长 C、原策略 N。两次实验首个共同激活块逐项核对。后续状态允许分歧。真实物体初始 XY 加训练集平均偏移用作事后位置参照。目标与手腕误差、末端移动方向及成功率分开统计，按物理起点在任务内配对重采样。

[协议](/path/to/Conv_AI/alignment/research_week_20261204/terminal_guidance_20261215/protocol.md) · [采样器](/path/to/Conv_AI/alignment/research_week_20261204/terminal_guidance_20261215/guide_sampler.py) · [时间交互](/path/to/Conv_AI/alignment/research_week_20261204/terminal_guidance_20261215/timing.csv) · [物体映射](/path/to/Conv_AI/alignment/research_week_20261204/terminal_guidance_20261215/roles.json) · [几何分析](/path/to/Conv_AI/alignment/research_week_20261204/terminal_guidance_20261215/distances.csv)

## 同一组物体位置预测在抓取和放置中的作用（2026-12-15）

冻结 v184 10k，在第四次速度更新施加原 XY 修正。对照上一次命令打开且接近平均抓取点时介入，或再要求未改的八步动作中出现闭合。每种时机比较物体位置预测 B 和投影 L。用共同历史逐条预测首次实际命令分歧，768 个比较均与实测一致。附加阶段控制器实验共享相同起点与视觉预测，分别切换抓取和放置两个角色的横向分量。两个系统分别统计。同一任务内重采样物理起点，另做纹理配对敏感性检查。

[协议](/path/to/Conv_AI/alignment/research_week_20261204/contact_window_20261215/protocol.md) · [源码及分项方案](/path/to/Conv_AI/alignment/research_week_20261204/contact_window_20261215/sources.zip) · [原始记录和离线核验](/path/to/Conv_AI/alignment/research_week_20261204/contact_window_20261215/evidence.zip)

## 四个动作事件的物体监督分解与两点选择（2026-12-15）

[独立归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip)。A 表示预测示范手腕，B 表示预测物体或目的地再加训练平均偏移，L 取 B 在手腕方向的投影。两字母代码按抓取和放置分组。四字母代码依次为抓一、放一、抓二、放二。四事件 Shapley 值精确平均 24 种加入次序。按 64 个外观块保留全部任务和视角重采样。训练集内留一误差与回归权重能量决定两点选择，拟合时仅选定事件需要物体坐标。第二放置点固定均值属于查看原先事件结果后的诊断。原始计划、后续问题、执行日志和验证程序分别留档。结论限制在固定阶段控制器。本轮没有调整 Cosmos、训练教师或正式评测集。

## 放置点预测与场景配对的前瞻实验（2026-12-15）

[归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip) 的 trust/ 内按 design.md、method.md 与 swap.md 固定设计。三点目的地与物体读出共用。A 为最后手腕读出，M 为训练均值，B 为最后目的地读出加平均偏移，S 乘逐任务留一系数，T 再乘图像特征的重建可靠度，G 对 B 做对应缩放，P 用前三点推断最后手腕。训练不含评测扰动。T 和 P 未读取最后物体坐标，仍使用前三点物体监督。四任务前后接收位置相同。交换采用相邻布局与各自两种外观参数的完全交叉，保持接收布局的前三点，最后一点使用另一布局同外观预测。主表重采样 128 个外观块，互换表重采样 64 对，均为 20000 次。事后核对命令与共同执行窗口内的手腕运动。未重新训练视频模型。下一项研究问题是容错范围是否能解释差异，本实验没有改变该范围。

## 位置监督、容差与实际控制收益（2026-12-15）

[私有归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip) 的 margin/ 内以 design.md、method.md、release.md、cosmos.md 和 components.md 锁定规则。DINOv2 固定。前三个事件始终读取物体位置，第四事件 B 读取目的地，Y 交换同任务和同外观另一布局的 B，M 取零位移，J 从取放两区域直接预测，R 从两区域预测相对位移后加局部抓取估计。岭回归下 R 与 J 之差精确等于局部和联合抓取估计之差。逐步保留垂直、接触和其他目标，合格帧的最小水平相对距离为 m。原规则为 m 小于 1，严格容差平均分为 max(0,1−m)。无合格帧记零。按 64 个完整外观块配对重采样 20,000 次，四项共同控制。事后补充连续保持、停止和几何权重敏感性。历史视频策略另用记录命令回放，移除两处水平条件会令 24 条篮子任务第一步就达标，不能据此解释失败成因。

## 放置后重新抓取的物体位置监督实验（2026-12-15）

[私有归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip)下的 handoff/protocol.md 固定回抓实验。主表固定前三个物体监督事件，最后放置的水平目标 B 用自身预测、Y 用同一外观另一布局、M 用训练平均。返回用 B、Y、M 或 W（第四事件实测腕部 XY）。继承完整动作时钟、20 步松爪，追加 92 步退出、移动、接近、闭合、抬起、保持。要求原生成功、松手最后十步仍成功、退出后三步分离，最终连续五步双指垫夹指定物体、高度比松手末高至少 50 毫米并维持其余目标。比较 BB−YY、BB−MM、(BB+YY−BY−YB)/2 和 BW−BB。64 块配对重采样两万次，优先看五任务排除双杯。开发子集的 A、L、B 影响全部四个事件。事后八组合的三个字母分别指定前三个事件、最后放置、回来抓取所用的手腕 A 或物体 B 目标。沿六种切换顺序平均分配贡献。篮筐接触和升高额外回放只作诊断。

## 放手后再观察与旧抓取点监督（2026-12-15）

[私有证据](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip)中的 refresh/protocol.md 定义对照。先保留原有六任务、物体监督 B 的完整前段，然后松爪 20 步并撤手 16 步，读取腕部单帧。以搬运中首次连续五步双指接触时的指垫中点，在物体局部坐标系取逐维中位数，变换到撤手时的世界系作为抓取点监督。C 预测物体原点加训练集固定偏移。P 根据本体状态回归 XY，V 在 P 上以多尺度腕部图像特征补预测残差，Y 成对交换视觉项。校正净长度上限 40 毫米，转角、高度和动作时钟不变。双重验证单独拟合的腕部线性实现和轨迹控制。早晚视觉条件交叉实验属事后诊断，另见 refresh/factorial.md。自定义延续任务不计为官方 LIBERO-Plus 分数。

## 抓取修正幅度与成败监督（2026-12-15）

[项目归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip)内 choice/protocol.md 保存锁定协议。延续 refresh 的旧抓取点预测，撤手 16 步时只选一次横向目标，W 保持当前位置，H 走一半，V 用完整预测。固定前段和运动时钟。按任务拟合 18 维输入的核岭回归，A 用真实成败增量作监督，E 用与旧抓取点的平方距离改善作监督，L 匹配标签覆盖。新增 960 个干净模拟训练起点和 192 个独立验证起点。先锁定选择再计分。六个主比较按 64 个完整块重采样 50,000 次，用 Bonferroni 调整区间。按任务固定 T、配对互换比例 Y 和三种固定选择均是控制组。事后距离排序诊断单列在第 6.3 节。评测为自定义再次抓取，不能与原始任务或标准 LIBERO-Plus 分数混用。

## 抓取区域监督与物体坐标配准（2026-12-15）

[证据归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip)中的 region/design.md、protocol.md、secondary.md 和 stability.md 固定数据、方法、统计与补充检查。复用 choice/ 的 960 个干净校准起点和 192 个独立验证起点，撤手第 16 步后，13 个固定水平偏移、视觉估计半程和全程共 15 个动作独立模拟。只用 13 个固定探测动作的成败标签，以 876 个有效物体位置训练。R 用物体携带的旧抓取点对齐，B 按估计位置对齐，D 按手腕对齐。按候选相对位置先在各训练开局内部高斯插值，再按可观察状态的相似度平均。执行不读物体真值与未来。用全部新开局、96 组外观、八个预设主对照检验。附选择稳定性界与有真实参考点的诊断。每条轨迹都要求原任务成功、保持、分离和持续双指举升，分数不能代替标准 LIBERO-Plus。

## 回抓定位校准与可恢复范围（2026-12-15）

原冻结区域图保留旧匹配权重。只在查询原点采用 P + α(V−P)。α 由同任务干净校准数据的局部加权最小二乘确定。C 与旧回退 R 比较，用始终视觉 V、统一权重与逐任务权重、位置互换、固定动作和手腕图等检查。K 使用相同 α 与预测原点训练图，检验新增位置真值用于配准的贡献。对每个起点的十五条真实模拟分支，按 softmax 分数差的二阶导上界排除整个区间，给出任意标量权重可恢复数量的下界和上界。只计自定义任务。协议、推导和复核在 source_gate/ 下。

## 物体位置监督与篮筐接触限制（2026-12-15）

撤手后原抓取点的世界坐标高度来自最早连续五步双指接触的物体局部中位点。用干净开发模拟有效样本估计每任务中位高度，再减去指垫相对腕部偏移 3.33 mm。CH 与 CP 比较对应任务高度与三个任务中位数的中位数，C 的水平定位保持冻结，合指和提升时刻相同。W0 留在腕部原位，WX 诊断仅取消手掌与篮筐四侧壁的接触权限，不能列为正式策略。WS 逐项复现 W0。按预定的 64 组外观配对重采样。额外拆分下降时机和高度的对照仅回看干净开发样本。详见 access/protocol.md、access/followup.md 和 access/paper.pdf。

## 放置方向与物体上部位置监督（2026-12-15）

在干净模拟的 96 个开局上收集原位和横移 ±42 mm 两种方向。比较相同岭回归预测物体中心或距物体顶部 8 mm 处水平截面的 XY 中点。任务查表只对黄油启用侧放。主评测每个开局比较原位与一个预先指定的侧向，另在独立黄油复验内比较同一开局的两个方向。执行时只用初始画面、单张撤手时的腕部图、机器人状态和预测的位置。保持原物理接触。主表必须使用 place/corrected/，排除示范结束后才首次入筐的分支，保留早先口径供复核。详见 place/protocol.md、place/supplement.md、place/deadline.md、place/confirm.md。

## 留出物体的回抓决策与位置监督（2026-12-15）

上游已知任务的 DINOv2 控制器与动作模板保持不变。回抓目标的跨物体模型把当前目标物体从拟合中剔除。B 复用指令，H 学上部，M 学中心，P 去掉撤手图像项。G 用同状态成功差决定是否使用 H。C 同结构，学习哪个点更接近上部。N 只看状态选择 B/H，Q 只看状态选择 B/P。D 是已用目标标定的参照，E 在 B/D 之间选择。所有目标在撤手时决定，先生成选择记录再运行物理分支。只用干净源物体标签训练，D 和 E 明示例外。自建回抓任务要求在原示范时限内放好、完全撤开并持续抬高。详见 route/protocol.md、route/corrections.md、route/secondary.md 与 route/transfer_check.md。

## 按真实成败校准回抓位置（2026-12-15）

原标定版上部位置 D 与放置指令 B 在三个已知任务各三种放置方向上用 8 个干净开局比较。成败净增才替换指令。K 选择 B 或 D，J 按几何投票，R 使用无图像修正，A 用平均偏移，T 用中心，W 固定 K 的选择去掉图像项。K 的三个番茄酱配置使用 D，其余全部保留 B。选择规则没有在线视觉判别。R 与 W、J 与 D 分别相同，不算独立证据。按原示范时限判定放置，定制回抓另需持续抬高。见 calibration/design.md、secondary.md、sensitivity.md。

## 位置监督与跨物体回抓选择（2026-12-15）

在两种首件物品下交叉五种目标与三种放置位置。原有第一段运动配合已知槽位和三档包装高度，第二段用固定路径。撤手后仅改变 XY，实际执行九个位置。以每个候选相对返回指令的成败差为监督，先从位姿拟合 P，再用同任务、同目标、同指令内去均值的腕部特征和残差拟合 V。四折各排除一类目标监督，两种纸盒一起留出。S 只替换图像，G 将标签换成相对上部点距离，A 只看组均值，U 保留组间图像差异。真实几何只用于训练或事后诊断。初始方向干预与撤手后回抓评测分别报告。见 cross/design.md 和 cross/geometry_protocol.md。

## 位置监督与带方向的连续接触修正（2026-12-15）

用训练状态的九次网格动作，在真实物体中心周围以 20 mm 高斯加权。成功动作均值减全体动作均值给出有符号的偏移监督，每轴限 10 mm。仅有成功动作的 203 个训练起点能提供这项监督。各折排除对应物体家族的监督。预测中心与偏移分别由位姿和腕图残差拟合。推理不读取真实物体位置或动作结果。每个起点实际执行九种网格动作和十种连续坐标。预先指定改变外观后，以中心加修正对比中心、反方向、只按位姿修正、纯位姿。数学下界仅涉及高斯加权网格采样。证据见 offset/design.md、offset/supplement.md。

## 按物体家族核验腕图位置修正（2026-12-15）

使用之前固定的位姿中心。去掉接触偏移。按四组物体家族拆分训练，测试家族不给监督。其他三个家族分别用腕部局部特征拟合位置残差，取三条建议构成的凸包中最接近零的一点。另有平均、交叉验证缩放、与该点等长的平均方向、反方向及原位姿和原全图控制。六项预设比较按完整外观组配对。改进最坏预测误差不保证真实定位或控制收益。见 anchor/design.md 和 anchor/interpretation.md。

## 纸盒碰撞形状事后核对（2026-12-15）

两类纸盒在训练中联合留出。核验它们的四个碰撞盒，按每个形状家族四分之一权重重新计算扰动下的位姿对照收益。仅作事后敏感性分析，未更改主实验或形状外推结论。

## 对六种新物体检验冻结的腕图位置修正（2026-12-15）

单一固定权重，三组视觉残差取平均。对照包括原位姿和相同长度反方向。新物体几何只用于布置及首抓，回抓统一为 510 mm 高。实际位置只用于评分和独立探针。汇总单位为 48 组布局与外观条件。额外的符号分解在主试验运行期间写入，不属于主比较。见 xfer/design.md 和 xfer/secondary.md。

## 目标移动时抓取点能否跟随，成对位置监督能否改善回抓（2026-12-15）

固定原策略 P 和 E，新增 C 只拟合中心，U 用两个端点的位置，D 在相同端点和标签上只加入半差约束。控制只读单张腕图和原位姿信息。成对位移、跟随量、角色差和实际回抓独立评估。三份残差各自限幅 20 mm。最初共同限幅影响 30 个起点的 114 个命令，全部按更正记录重测。只用 pulse/reader.zip 与 pulse/sensitivity.zip 的校正表。额外真实位置只作特权诊断，保持相同的 510 毫米命令高度，见 pulse/label/plan.md。主试验见 pulse/design.md、pulse/experiment.md 与 pulse/correction.md。

## 实测抓取区域监督，按高度和水平偏移分开验证（2026-12-15）

用原 345 个干净仿真起点的物体坐标作参照，测量 9 个位置 × 3 个高度的回抓成败。固定 U 水平预测。第一组 C 按中心点成败，R 按九点平均选高度，保留三个固定高度。第二组 K 在 510 毫米学九个偏移的成败，真实位置对照只平移同一个偏移的参照点。两组都有仅按状态决策与交换图像对照。未改变 Cosmos 或原评测。见 basin/design.md、comparison.md、accounting.md、horizontal.md。

## 抓取物体时，监督篮筐位置能否帮助避开筐沿（2026-12-15）

固定原有 U 的物体坐标估计。用来源数据原有 345 个干净腕部画面，监督撤手后篮筐原点的世界 Y 坐标。将抓点 Y 限制为预测筐位加 10 毫米以内。平均筐位、反向预测、固定减 18 毫米、直接用筐位设定 Y、仅用自身状态预测 X 和真实位置分别作为对照。按 16 个完整分组重采样，比较 1,728 起点。另用 72 个已暴露起点单独检查手指与筐沿的碰撞，模拟物理变更不进入模型成绩。见 bias/protocol.md 与 bias/secondary.md。

## 监督篮筐位置和方向后，如何选择抓点（2026-12-15）

沿用物体位置估计 U。按原有 345 个来源起点和三个初始角度重演放置，使用撤手后的腕部图像同时拟合篮筐中心和向外的单位向量。在同一张图上比较只使用篮筐中心 Y 的 B、保留 X 的交点 I、反转方向 R、最短投影 N、用姿态估 X 的 S，另做真值诊断。六个沿用的目标物，16 个配对分组，2,304 个物理起点，每个起点 21 条分支。属于自定义仿真。见 rim/protocol.md 和 rim/secondary.md。

## 位置预测与当前场景的对应关系值多少（2026-12-15）

在同一次模拟重置上沿 Y 移动篮筐 ±10 毫米。控制一对抓点数值不变，交叉分配两条位置预测，另执行中点和训练均值。比较原有位置读出、绝对监督和同组去均值监督。第二项实验在 6 个完整搬运任务中交换全部四个二维目标，保留各自起始状态及反馈控制。拆分场景配对、执行两端与执行中点的差、以及中点相对训练均值的差。两项实验分开计算。新资料见 bind/protocol.md 和 bind/full/plan.md。

## 按物体和篮筐相对位置选择抓点（2026-12-15）

固定原有手腕图像、机器人状态读出和回抓轨迹，只替换抓取 Y。训练数据来自三种训练物体的干净模拟。对每个起点实测 15 个抓点，按照物体与篮筐的估计间距学习单调偏移表。对照有固定偏移、只用篮筐选择偏移、交换两次投放所选偏移及交换预测物体 Y。独立改变篮筐初始位置和物体投放指令，统计连续五帧夹稳抬高 50 毫米。上限只针对这一组动作。详见 gap/protocol.md、gap/fit_protocol.md、gap/findings.md。

## 物体抓取位置监督与高度选择的独立验证（2026-12-15）

保留当前手腕图像、机器人状态、冻结的 X 和篮筐纵向读出。每次撤手实测 15 个水平偏移 × 两个抓取高度。S 用成功位置的完整标签拟合各动作相对 510 毫米、偏移 +10 毫米的分数。P 保留每个高度的成功数量和位置均值，压缩成相邻一至两个位置。L 固定 S 的水平位置，只改回 510 毫米。训练只用干净观察，验证使用不同随机种子。额外两组只变末端高度的控制实验不参与拟合。详见 arch_height/validation.md 和 arch_height/findings.md。

## 物体位置监督能否改善搬运和放置（2026-12-15）

同一手腕图像、机器人状态、线性回归器和 15 个低位抓点，单独以高度保持 H、双指接触 B、完成分离搬运和放置 T 为监督。R 和 M 以 ¼、½、¼ 权重合并相邻三个 T 和 B 的打分。干净源训练和独立同物体新布局验证，额外光照和桌面变化只用于验证。旧训练集各分支需通过保持抬升才继续，后续反馈仅使用机器人位姿和指定位置。提前开爪仅用于源侧诊断。二次检查去掉途中限制与篮筐间距，不改主判据。详见 carry/design.md、next_panel.md、secondary.md 与 findings.md。

## 物体位置监督中的稳定送达与到达时间（2026-12-15 启动）

每个候选抓点分别估计稳定送达分数和送达条件下的到达时间分布。固定 15 个相对位置、夹爪高度与运动控制。F 按 0.5 加 0.5 乘平均累计到达概率重排送达分数。S 为只学稳定送达，T 为严格到达，D 为直接预测效用，N 仅用位置预测时间。所有训练使用旧干净源数据。12 个新配对种子块覆盖两种外观。额外检查固定打分下可选的抓点集合，并做 512 次同起点、同成功标签数的随机抽取。详见 clock_split/design.md、bounds.md、mass_control.md 及 findings.md。

## 物体位置监督与二维抓点的覆盖率（2026-12-16）

同一撤手起点比较两套各 15 个位置的候选。L 保持预测 X，D 与 M 按左右各偏 39 毫米和中央三列、每列五个 Y 位置。L 与 D 直接监督逐位置稳定送达，M 由真实物体横向位置监督最近列，推理时按预测概率加权训练集估计的各列送达率。控制器、先前放置和成败判据不变。分开统计可行性上限、选择后送达、相对偏移和位置原点的贡献。详见 plane/design.md、learner.md、mechanism.md 和 findings.md。

## 最近列辅助监督的干净训练集分折筛查（2026-12-16）

每折保留 15 个动作的直接岭回归分数，与秩三联合预测等权平均。U 的辅助目标为零，A 使用真实最近列，R 在训练组内重排最近列。仅使用 864 条干净训练撤手记录，训练集分 12 组，判据未通过。作业 7784717 最后一条通用满秩提示有误，第 10 号折 U 和 A 的动作矩阵秩是 14。其余折为 15。归档 plane_aux/design.md、plane_aux/verify.py 和 plane_aux/findings.md。

## 物体位置监督与稀疏抓取结果（2026-12-16）

干净训练数据每个起点原有 15 个动作，按起点独立均匀无放回显示 1、3 或 5 个结果，重复 48 次。用训练时真值物体 XY 与抓点的相对位置预测送达。预估器仅从相反半组的已显示结果拟合。G 为预估加逆采样概率加权的观测残差，R 组内重排位置，O 各动作单独用已观测场景拟合。Q 只蒸馏位置预估。部署统一读取手腕图像、姿态和任务信息。24 个新种子组共 1,728 个撤手起点，分别在两种外观下固定 15 个抓点。单位按起点计，结论限于定制模拟。见 sparse_xy/design.md、learner.md 及 diagnostics.md。

## 物体位置监督的独立布局验证（2026-12-16）

锁定前一轮的 Q。训练时用实际物体位置预测抓点能否送达，动作打分器仅蒸馏预测的 15 维软目标。QR 同条件重排 XY 相对位置，QV 使用已有视觉估计，O 从已记录点直接拟合。每个训练起点仅显示一次尝试，48 套重新抽样。新测试起点与旧样本独立，篮筐和落点扰动由 ±6 毫米增至 ±10 毫米，三类对照分别比较标准及编辑外观。干预仅交换手腕描述符，保留视觉定位原点。主检验依据 confirm_xy/design.md 与 diagnostics.md，保留旧 learner.md 中的次要对照称呼并注明冲突。

## 每个训练起点只采一个抓点的跨物体实验（2026-12-16）

训练每个起点先均匀选一个抓点，仅执行该点。完整位置教师 Q，位置对应打乱 QR，视觉估计 QV，直接用已试抓点 O，保留 Q 的组均值 C，身份平均 U 和 UR，先预测坐标再代入 P。训练阶段教师只看对侧分组的成功标签，部署时用腕部图、位姿、任务与指令。比较 8 组互不重叠的训练数据与 24 个程序生成物体，配对重采样两维。自定义稳定送达任务，保留准备失败。主检验合并两种外观，六项实用比较另作校正。利用线性闭式解拆分图像与上下文输入，独立重放正反案例。详见 one_grasp/design.md 和 mechanism.md。

## 位置监督同组对照与独立复验（2026-12-16）

每个训练起点仅执行一个均匀随机点。Q 拟合逐场景教师，C 只保留同一教师在六个匹配训练起点上的均值。W 固定 C，对组内去均值的特征与目标做残差回归，推理只需全局训练均值。Z、WZ 在每组内重排完整目标 128 次。另设 QR 重排位置并重训教师、QV 替换为视觉估计、O 只用观察到的结果。16 份独立训练日志与 24 个新物体两维重采样。主比较 Q 减 C。训练均为标准外观，测试保留所有起点，两种外观等权。图像项循环交换和排序诊断仅作描述。方案见 xy_rep/design.md、matched.md 和 variation.md。

## 教师拟合与监督目标中的位置配对（2026-12-16）

TT、TS、ST、SS 分别控制拟合教师和分配目标两个阶段是否保留坐标与原训练场景的对应。三种训练身份等权平均。每个起点均匀随机试一次，按奇偶块对侧拟合。24 个独立训练日志，24 个新物体，32 组排列在执行选择后取成败均值。按日志和物体配对重采样一百万次。VV 使用既有视觉估计，O 只用已观察成败。附加评分恒等式和跨拟合重复性复核不参与主判定。详见 id_xy/design.md、mean_identity.md 和 recurrence.md。

## 视觉监督、动作频率与逐场景选择（2026-12-16）

V 将视觉估计得到的物体与篮筐纵向距离用于教师，再蒸馏到学生。O 单独拟合试过每个点的场景。Z、A、M 分别消除相对位移、径向项和匹配组内目标差。D 直接执行视觉教师，P 只用任务指令均值，K 固定选训练记录中每次尝试成功率最高的抓点。所有方法使用共用的视觉网格。单独检查相同选择频率下的场景贡献和一次采样同时估计八种对比的条件方差。完整定义在 vis_xy/design.md、analysis.md、sparse.md。

## 固定机器人历史后的物体平移与抓点响应（2026-12-16）

保持撤手前历史完全一致，分别摆放目标在篮筐中心横向 ±19.5 mm。每个世界执行两幅图分别生成的 15 个抓点，交叉替换网格和编号，依据留存轨迹重算稳定交付。跨形状的最近质心读出只用于检查腕部表示，所有策略和网格估计器冻结。方法及边界详见 unpair/design.md、repair.md、secondary.md 和 probe.md。

## 成对位置监督、候选覆盖率与抓点偏移（2026-12-16）

从同一历史的物体平移构造差分监督，三组共享位置标签、特征和正则化搜索范围。四套网格逐一执行，24 份既有 V 选择器不变。打乱配对时坐标始终跟随原图。居中对照只保留纵向编号。另取 48 个新形状复核正常投放，增加姿态及固定坐标对照。报告受控平移和普通投放，不属于完整 LIBERO 或 Plus 基准。详情见 pairfit/design.md、compatibility.md、sensitivity.md。

## 物体位置监督和动作修正的跨任务验证（2026-12-16）

使用原来六个任务的 186 条 clean 示范拟合四个事件的轨迹与视觉读出。逐任务留一估计手腕和物体预测误差，对比旧修正、重新拟合、几何扣除和直接物体监督。只在任务开始读双相机图像，随后以实测手腕状态反馈控制。96 组新样本、七种策略、原图及自建光照桌面噪声组合编辑。已保留失败记录、原始动作、复算表和完整协议，未修改 Cosmos 策略或正式评测。

## destination_exchange_20261216

六项已知任务，固定原 phase_policy_20261215 的事件位置、相机和 186 条干净训练示范，保留 42 条验证示范。两次抓取均由物体位置回归器产生。V 预测本场景接收区域位移，M 返回训练手腕均值，X 在同一任务与渲染组内交换两个起点的整组放置预测，W 回归手腕位置。T 仅对四项共享接收区域任务平均同一目标的两次预测位移，保留各次手腕参考点。补充诊断在 V 第一次放置上沿固定轴加减 15 毫米。执行使用两幅初始图像和逐步姿态反馈。仿真真值只用于原训练监督及命令封存后的测量。与 Cosmos 动作头、V-JEPA2 配对和完整 LIBERO-Plus 基准分开。详见[协议](/path/to/reports/role_split_20261216/next/protocol.md)、[附加诊断](/path/to/reports/role_split_20261216/next/extra/protocol.md)和[核验入口](/path/to/reports/role_split_20261216/README.md)。

## 放置位置的受限监督 · destination_label_budget_20261216

冻结 DINOv2 和抓取预测，按任务在完整手腕回归上叠加由有限示范学习的目的地与手腕坐标差的岭回归。完整标签端与直接预测的权重误差低于 7e−18。每任务 16 个干净起点，各跑原手腕策略及两次放置的正负 15 mm 干预。用整任务成败变化次数加一作为权重，已有 n 组时优先级为权重除以 (n+1)(n+2)。每组四个有放置标签的训练示范。评测起点与校准分开，各预算用相同示范排序。分配策略没有可靠优势。[实验协议](/path/to/reports/sensitivity_20261216/next/protocol.md) · [独立复算](/path/to/reports/sensitivity_20261216/next/independent_fit.json)
