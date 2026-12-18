# 12 月 6 日 · 多点相机配准

用原始 clean LIBERO-10 的 DINOv2 图像参照做多点配准。同一 20 个 clean 开局上固定检索、场景配准、场景配准加法兰均为 19/20。40 个已暴露的 Long 视角开局中，三组分别为 26/40、30/40、29/40。场景配准的相对提升为 10.0 个百分点，任务配对描述区间 −2.5 至 +22.5 个百分点。实际视角物体投影误差中位数由 17.86 降到 4.25 px。

场景配准接入原外观路由后，140 条同开局轨迹全部核验通过。六类 Long 开发子集上，clean 同为 18/20，OOD 从 95/120 提到 97/120，clean–OOD 差距为 9.2 个百分点。配准净增两例，配对区间跨零。[结果与执行证据](alignment/research_week_20261204/spatial_camera_registration/findings.md)

# 12 月 6 日 · 放置反馈与等时等待对照

独立 clean 验证上，从 262 扩到 397 个原始示范姿态后，姿态反馈从 56/70 变为 58/70，等时等待从 52/70 变为 54/70。每个库中，切换到检索姿态都没有改变任何开局成败。使用早期库在已暴露视角面板完成 120 条新闭环轨迹，等时等待与当前示范姿态反馈均为 clean 19/20、Plus 视角 23/40，固定检索为 19/20、26/40。原始训练示范只来自 clean LIBERO-10。[本轮协议与结果](alignment/research_week_20261204/placement_pose_retrieval/findings.md) · [原始逐开局证据](alignment/research_week_20261204/placement_pose_retrieval/direct_development.json)

# 12 月 6 日 · 独立 LIBERO-Plus 视角闭环

180 条新轨迹已核对。原生 v184、固定 DINOv2 检索、校正检索的 clean 都是 19/20，视角扰动分别为 22/40、26/40、27/40。校正相对同结构对照的净增为 2.5 个百分点，任务配对描述区间 −5.0 至 +10.0 个百分点。原生和固定检索共同失败的八次中，校正也都失败。[本轮报告](alignment/research_week_20261204/camera_geometry_gate/canonical_view/findings.md) · [成功率图](alignment/research_week_20261204/camera_geometry_gate/canonical_view/independent_viewpoint_success.pdf)

# 12 月 5 日 · 视觉策略的搬运、放置与关门诊断

同一批已暴露的开发开局中，场景检索为 clean 8/10、OOD 23/30，原生 v184 为 clean 10/10、OOD 18/30。之后的原八步放置对照没有通过独立 clean 筛查。微波炉的一个重复 clean 失败可由匹配门角度救回。使用真值门开度切换原始示范片段后，机器人实际在第 273 步完成任务。六个独立 clean 开局上三种切换设置都为 3/6。双摩卡壶的分阶段对齐在五个独立 clean 开局从 3/5 提到 5/5，在四个固定开发开局没有改变成败。三条实际开发轨迹与一条例行复用可逐例核查。

[本轮入口](alignment/research_week_20261204/README.md) · [放置核验](alignment/research_week_20261204/placement_settle/findings.md) · [关门诊断和原始结果](alignment/research_week_20261204/fixture_retarget/findings.md) · [已有策略覆盖上限](alignment/research_week_20261204/fixture_retarget/portfolio_bound.md)

70 个独立 clean 开局的首抓位置对照中，原策略完成 53 个，视觉位置修正完成 52 个，真值位置修正完成 56 个。另选四个已暴露的重复瓷杯失败开局验证松爪前修正，原动作与等时对照均为 0/4，使用真值位置修正达到 4/4。新晚段 DINOv2 读出在十个独立 clean 持物事件中误差为 1.909 cm，未超过原示范固定偏移的 1.538 cm，未进入新 Plus 闭环。以上真值组均作物理诊断。[首抓对照](alignment/research_week_20261204/pregrasp_alignment/findings.md) · [瓷杯与晚段读出](alignment/research_week_20261204/release_orientation/findings.md)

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

开发调度7287410/7287411运行，首片clean20 GPU7291500/7291543已提交，当前尚无新增有效rollout或成功率。每组仍固定20 clean+120已暴露LIBERO10/Long Plus视觉开发案例，主报告7287569及共同起点上下文7290312原依赖保持。未运行结果保持unavailable，不混入v3正式表格，不重跑旧真实失败。两组共同从已有clean腕部定位监督的v18410k开始，不叫原始发布C0或新action head从头训练。

[完整学习/成本报告](alignment/policy_reference_alignment/training_report/CPU_7291472/findings.md) · [验证曲线](alignment/policy_reference_alignment/training_report/CPU_7291472/validation_losses.png) · [原始训练曲线](alignment/policy_reference_alignment/training_report/CPU_7291472/training_losses.png) · [损失范围CPU证明](alignment/policy_reference_alignment/loss_invariance/CPU_7291376/findings.md)。

## 2026-11-24T19:03:52.541687+00:00 实际释放1.0216GB、379原路径校验通过；两组5k继续运行

原GPU7287300/7287301均仍RUNNING，最新持久新更新3700/5000与3450/5000。两组冷恢复12501已通过；本轮新增有效rollout0，成功率unavailable。第二段更新中位1.432/1.396秒，已读取前缀所有loss/gradient norm有限；不是5000完成。固定主审计→各140开发案例→主报告的原依赖不变，未扩步或修改教师/头/损失。

[共同起点上下文](alignment/policy_reference_alignment/initialization_context/historical_CPU_7290311/findings.md) · [空间独立审核](alignment/policy_reference_alignment/asset_catalog/preservation_audit_CPU_7290528/summary.json) · [当前执行](alignment/policy_reference_alignment/current_result.md)。

## 2026-11-24T14:56:49.270988+00:00 固定5000更新与140条开发评测/报告全部完成，无OOD净收益

原最终GPU7285687实际COMPLETED0:0/1158秒，全部7分片140案例已审核；调度7284010、监督7284011和结果CPU7286116均COMPLETED0:0。高权重clean19/20、OOD65/120；0.001为20/20、65/120；匹配无新增KV20/20、66/120；共同10k20/20、72/120。高权重相对匹配6赢7输，相对低权重6赢6输；不追求正结果、不重新评测正式集或真实失败。

0.01相对0.001验证KL−1.502%、动作MAE+2.740%（58/71 episode变差），相关参数确已变化，但无控制净收益。所选高权重完整分配共4.79361GPU小时，含原失败/零策略诊断，不冒充全项目费用；旧控制复用，不计新seed。下一步为真实C0参考GPU验收，CPU小网络通过不是准入训练；新容量只读CPU7286215已提交，不删除旧资产或恢复历史hold。整体目标仍未达成。

[完整四组表、逐例/成本与下一决定](alignment/native_kv_weight_followup/current_result.md) · [英文图](alignment/native_kv_weight_followup/progress_readback/fixed_prefix_OOD120_20261124T144800Z/four_arm_success_rates.png)。

## 2026-11-24T14:30:08.871110+00:00 OOD前100已审核：高权重61/100、低权重62/100、匹配64/100

新增累计120/140条有效评测；高权重clean19/20，其余三组20/20。固定OOD前100/120，高权重61/100、低权重62/100、匹配无新增KV64/100、共同10k69/100。相对匹配3新增成功/6失去成功，相对低权重4/5；仍无净收益。高权重三类光照33/36、背景10/32、传感器18/32，前缀不等同完整Plus或新正式测试。

原GPU7285369实际COMPLETED0:0/815秒，20案例和原严格reset/IPC审核通过；最后原GPU7285687已实际RUNNING，调度7284010/监督7284011运行。剩余20个固定OOD，不重跑真实失败、不改权重/教师/头/LR或新增训练。

已完成前缀评测7210GPU秒（含失败842秒与诊断449秒），训练8889秒，所选已完成分配合计4.47194GPU小时，不计未完成分配、复用控制或旧研究。[全部逐案例/来源和费用](alignment/native_kv_weight_followup/progress_readback/fixed_prefix_OOD100_20261124T142906Z/findings.md) · [旧机制与实际状态核对](alignment/native_kv_weight_followup/prior_method_review/findings.md)。

## 2026-11-24T14:15:17.537395+00:00 OOD前80已审核：高低权重46/80，匹配对照48/80

新增累计100/140条有效评测，clean19/20（其余三组20/20）；固定OOD前80/120，0.01与0.001均46/80（57.5%），匹配无新增KV48/80（60%），共同10k53/80（66.25%）。相对匹配3新增成功/5失去成功，相对0.001为4/4；相同总分不代表逐案例结果相同，仍无可信净收益。高权重光照25/28、背景8/28、传感器13/24，是前缀而非全120或完整Plus。

原GPU7284625实际COMPLETED0:0/1115秒，原reset/IPC与20案例审核通过；较慢启动未改worker或重启，一次只读CPU观察未得到进程映射，不作为原因解释。下一原流水线GPU7285369已实际RUNNING，调度7284010/监督7284011运行；剩余40个固定OOD继续，不改因素、不新增训练或重跑真实失败。

本前缀评测含失败842秒/零策略诊断449秒共6395GPU秒，训练8889秒，所选已完成分配合计4.24556GPU小时；尚未完成分配、复用控制和其他研究排除。[全部逐案例配对及真实费用](alignment/native_kv_weight_followup/progress_readback/fixed_prefix_OOD080_20261124T141416Z/findings.md)。

## 2026-11-24T13:46:28.026191+00:00 OOD前60已审核：高低权重35/60，匹配对照36/60

新增累计80/140条有效评测，clean19/20（其余三组20/20）；固定OOD前60/120，0.01与0.001均35/60，匹配无新增KV36/60，共同10k41/60。三类各20个案例：高权重光照18/20、背景7/20、传感器10/20。相对匹配1新增成功/2失去成功，相对0.001为1/1，未证明OOD净收益；仍是单seed已暴露开发子集。

原GPU7284009实际COMPLETED0:0/983秒，严格reset/IPC和逐案例审核通过；下一原流水线GPU7284625实际PENDING，调度7284010/监督7284011运行。剩余60个固定OOD，不重复真实失败、不改模型因素/终点或案例。前缀评测含失败842秒及诊断449秒共5280GPU秒，训练8889秒，所选已完成分配合计3.93583GPU小时；不包含未完成分配、复用控制或旧研究。

[真实逐案例配对与成本](alignment/native_kv_weight_followup/progress_readback/fixed_prefix_OOD060_20261124T134504Z/findings.md) · [既有clean验证逐episode分析](alignment/native_kv_weight_followup/validation_readback/CPU_20261124T134331Z/findings.md)。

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

## 2026-11-24T03:53:25.640954+00:00 实际完成：clean20/20、首20OOD17/20、90只读梯度审核；其余100OOD未完成

当前KV候选首20OOD为17/20，同预算对照17/20、共同起点18/20；这不是全120结果。90个clean只读梯度测量和独立450组审核均完成，参数/AdamW/恢复后的RNG不变。加权辅助梯度中位约主梯度0.5%，方向近正交，不能当作控制收益或强冲突因果。下一片7269410排队；唯一条件后续为固定权重0.01，尚未训练，先完成原全部评测与资格/容量检查。[实时执行](alignment/native_kv_alignment_followup/execution_progress.md) · [实测诊断](alignment/native_kv_alignment_followup/gradient_diagnosis/interpretation.md)。

## 2026-11-24T02:39:48.207168+00:00 当前进度：新KV模型clean20/20已完成，OOD仍在评测队列

固定15k模型完成5000新增更新及GPU/独立CPU恢复审核。新clean20条已逐案例审核，20/20；共同10k起点和匹配15k对照均20/20（旧有效结果复用），净差0。后续120个Plus开发案例尚未完成，首片GPU7267889排队；只读clean梯度GPU7267423也排队。没有新OOD成功率，不把离线KL下降当作鲁棒性收益。[实际clean证据](alignment/native_kv_alignment_followup/development/clean_findings.md) · [实时执行入口](alignment/native_kv_alignment_followup/execution_progress.md)。

## 2026-11-24T02:07:38.158096+00:00 KV模型训练/恢复审核已完成，最终曲线已产出，140开发进入排队

主GPU及独立CPU全部成功；相对匹配对照，离线动作FM基本持平、辅助KL仅低0.093%，不能据此宣称OOD收益。首片7266991仍PENDING，尚无新成功率。[真实完整学习曲线](alignment/native_kv_alignment_followup/learning_progress.md) · [当前执行](alignment/native_kv_alignment_followup/execution_progress.md)。

## 2026-11-24T01:52:11.836891+00:00 KV配对实验：5000次新增更新已执行，最终模型尚待验收

原始日志已记录完整5000步；主GPU仍RUNNING，终点验证/保存与后续独立审核尚未完成。新clean/OOD成功率为空。[实时证据与后续作业](alignment/native_kv_alignment_followup/execution_progress.md)。

## 2026-11-24T01:33:04.380134+00:00 原生KV配对实验仍在运行

新增4050/5000更新，跨节点下一步逐值恢复已通过。最终checkpoint审核和固定140开发评测尚未完成，新clean/OOD成功率为空；所有科学配置保持锁定。[当前入口](alignment/native_kv_alignment_followup/execution_progress.md)。

## 2026-11-24T00:20:43.055394+00:00 当前KV配对实验：2500恢复点已保存并CPU验证

候选仍按固定5000次更新执行。真实12.5k checkpoint已保存，完整FP32参数/AdamW/RNG和336个计数由独立CPU核验，第二段重新排队，跨分配下一步尚未验收。四个固定验证点的KL仅小降，动作指标略退；没有新闭环成功率。[当前执行](alignment/native_kv_alignment_followup/execution_progress.md) · [真实学习曲线](alignment/native_kv_alignment_followup/learning_review/CPU_7264347/learning_progress.md)。既有v3正式结果不重跑，训练仅clean LIBERO-10，Shared上限400GB保持。

## 2026-11-19T23:14:19.124866+00:00 首个完整共同2500点已完成：两对齐尚未优于基线

三组真实full142/71episodes step2500动作FM为none0.004309009/current0.004312509/future0.004319249，共同C0为0.004338924；各略降，但两种对齐尚未优于匹配基线。各自辅助目标下降2.185%/1.761%，不等于控制收益。相同预算20窗口均值较其C0回升，和完整均值方向不同，保留两套scope，不按小样本波动改方案。[动态验证表](alignment/v107_action_key_main/training_review/validation_latest.md)。

现有3GPU继续同20k预算，0新训练作业/0新rollout；三组评测依赖不变。已保留16个同20点、7个完整142点及全部reader/view；没有伪造插值或只留有利点。完整scratchhead任务仍开放，当前native/QVLoRA不能替代。目标尚未实现。

## 2026-11-19T23:09:56.623683+00:00 实际共同2k验证齐全：1k动作优势缩小，辅助拟合不能替代控制证据

三组真实同20窗/10episodes step2000动作FM：none0.001937445/current0.001939629/future0.001933345；共同C0为0.001894491。current/future辅助目标继续下降1.586%/1.307%，但动作loss较1k回升，未来目标的早期优势明显缩小。保留全部0/1k/2k及none单独完整点，不择有利点、不改配置。新只读汇总已实际执行，13个同20点、5个完整142点分别保存，含全部8reader×2视角和来源SHA。[动态实际验证入口](alignment/v107_action_key_main/training_review/validation_latest.md)。

GPU三组仍RUNNING，固定20k预算继续，新clean/OOD仍未运行。只读工具首次按文件调用出现relative-import错误，已记录并改模块入口成功；训练无影响。native784/QVLoRA本轮不是从头训练完整head，原新head充分训练/闭环任务明确保留，不因兼容性恢复就算完成。[未完成要求](alignment/v107_action_key_main/training_review/OPEN_REQUIREMENTS.md)。

## 2026-11-19T22:52:16.494643+00:00 无对齐5000完整checkpoint已GPU恢复且独立CPU验证，真实覆盖308/4877

首个5k模型已保存90,829,149B，GPU参数/optimizer/RNG/物理动作精确恢复后继续训练；CPU7179401 COMPLETED0:0/171秒检查压缩/解压SHA、336FP32训练tensor/AdamW moments、全部optimizer计数5000，保存coverage与实际日志+自身16prefix一致：308train episodes/4877不同窗口。完整142/71验证actionFM0.004297895801（C0为0.004338923800），不是新成功率。[真实文件与覆盖报告](alignment/v107_action_key_main/training_review/first5000_findings.md)。

只读比较旧v99none5000：训练参数、optimizer及142actionFM逐点精确相同，明确为确定性复现的baseline前缀，不是新方法/新seed。旧成绩不重标、不合并重复分母；当前继续匹配新方法的固定20k预算，四候选checkpoint尚未按full142clean选定。无新增GPU训练作业/rollout/方法修改，旧32不续训；当前三组主实验及后续clean/OOD尚未完成。Shared保存前实测396339766784B，含剩余预算399819835840B<400GB，原资产不删除。

## 2026-11-19T22:39:39.062373+00:00 三组首个同1000步验证已完成；保持固定训练与后续闭环

当前有效none/current/future均已真正产出1000步同20窗口/10episodes验证，动作FM分别0.001900945/0.001885541/0.001859761，共同C0为0.001894491。current/future自己的辅助KL下降0.611%/0.510%，目标不同不按原始KL排名。共同futureKL在两个相机上current略低于future，但future动作FM更低；不能转述成控制收益或收敛。保留全部8reader×2相机及episode配对，固定同预算比较不是选checkpoint依据。[最新学习报告](alignment/v107_action_key_main/learning_progress.md)。

三组GPU继续原20000预算，无新作业/配置变更；尚无本轮clean/OOD成绩。未来按full142clean动作FM选四个里程碑，再严格恢复/actual15000CPU审核→既有排队clean→AIreview→固定开发OOD。旧失败32不续训，旧正式3278和全部资产保留。较早CPU7178701图表仍标原采样时间，未伪造后来点。

## 2026-11-19T22:21:13.453411+00:00 三组当前GPU均通过真实C0/冷恢复；418步重放精确，CPU学习快照完成

none7177286/current7178525/future7178610均真实RUNNING；当前快照总step 3986/563/421（各包含自身16资格前缀），不是20k完成。当前三份C0完整142窗/71episodes actionFM同为0.004338923799698766，非零AdamW/RNG和下一更新两次精确恢复全部完成。[当前有效作业启动证明](alignment/v107_action_key_main/actual_valid_execution_startup.json)；旧actual_main_startup_all3为历史，不能替代当前证明。

CPU7178701 COMPLETED0:0/204秒：新current280步/future138步与停止前同序样本的action/aux/video loss、gradientnorm/diagnostics全部精确，0差异；仅标量/范数，非所有步骤参数逐元素证明。全部实际原始点/同20窗/完整142窗/8reader×2视角曲线已生成并由AI实际查看。none完整142在2500步0.004309008506，C0为0.004338923800；两个对齐组当前曲线只有C0点，未借用中断轨迹补点，不判断收敛/排名或控制收益。[实际学习报告及图表](alignment/v107_action_key_main/learning_progress.md)。

CPU7178819实际提交，等待三组完成CPU7176964，再查实际15000mask豁免和其他固定梯度点；该检查尚未运行。clean容量7178047已额外等待7178819，再原clean7178048→7178049；OOD尚未提交。CPU7177834已完成7契约，其livejobid过期导致依赖更新报错已记录；依据sacct与原证明成功更新为仍有效依赖，未重复作业。全部原151训练/188评测/9执行修正源码SHA复核不变。

Shared完整实测396335494144B，加剩余3484414912B主训练/评测预留后399819909056B<400GB；图表计原日志预留，旧唯一结果和权重保留。0新rollout/0新clean或OOD成绩，失败32不续训，整体OOD接近clean目标未完成。

## 2026-11-19T22:02:51.742588+00:00 低clean定位已合并；原生接口主实验仅修正无效目标诊断

同一旧none20k零更新从learned32切回native784：clean5/20→20/20，15胜0负；32完全替换memory却只更新475136动作QVLoRA，并非完整从头训练actionhead。限定恢复/40首段动作/归一化/采样/位置/重规划/RNG及完整视频train/eval核查未支持对应推理故障。保留native5000已完成420开发评测：clean20/20、19/20、20/20，OOD65/120、68/120、67/120，没有可信普遍OOD收益。旧失败32不加步数。[合并诊断](alignment/clean_interface_diagnosis_20261118/consolidated_findings_20261119.md)。

后来人类已明确恢复原生784独立key实验(不是失败32续训)，其固定20000预算不增加。新CPU7178352复现15000固定无效近未来目标错误要求非零梯度，4项真实updateCPU测试通过；7178524另3项执行契约通过。仅current/future原作业在首checkpoint前停止，4872条已记录废弃更新和8317GPU秒及所有原源码/日志原样保留；可能未落盘更新数unavailable。替代7178525/7178526重新走同C0/自身16prefix，仅独立哈希的诊断条件修正；none7177286未重启。原训练loss/mask/LR/优化器/数据/源码151项及20k预算不变。新完整GPU恢复/训练结果尚未完成。[断言复现与原作业处置](alignment/v107_action_key_main/runtime_recovery/masked_diagnostic_review/original_disposition.json) · [真实主进度](alignment/v107_action_key_main/STATUS.md)。

v110新选点评测CPU7177834已完成7项契约，容量7178047→clean数组7178048→CPU7178049实际提交，严格等待三份20k完成CPU7176964；OOD尚未提交。独立clean142动作FM选5k/10k/15k/20k，不按新clean/OOD成功率选点，旧420不复用。0新闭环/0新成功率。锁定原140暴露开发案例/模型，max2并发，1.8GB评测与日志预留；全部Shared仍按400GB硬上限准入。[评测入口](alignment/v110_key_selected_evaluation/README.md)。旧v3正式3278及所有旧权重/结果/协议/哈希不覆盖，整体目标未完成。

## 2026-11-19T21:06:24.329793+00:00 三组均已进入真实主训练，启动错误已独立恢复

none7177286、current7177160、future7176963全部Slurm RUNNING，并逐组通过真实C0完整142窗/71episodes验证、各自16checkpoint冷恢复/FP32 AdamW/RNG及下一步两次精确重放；三组C0 actionFM完全相同。最近快照总step分别72/703/104，包括各自原16prefix，不等于20k已完成。所有冻结策略源码SHA不变。

原none7177018 CUDA busy/unavailable失败0更新已保留并单列424GPU秒，替代作业先真实CUDA算术再原冻结主脚本。未改方法、动作头、教师、LR或预算，未动其他项目。独立CPU7176964等待全部分配及替代none完成，仍严格核验三份真实模型。0新闭环/0新成功率，下一步看固定验证节点与最终选点，然后clean资格及开发OOD；不能把启动/losspoints当控制收益。[真实三组启动证明](alignment/v107_action_key_main/actual_main_startup_all3.json) · [实时进度](alignment/v107_action_key_main/STATUS.md)。

## 2026-11-19T20:58:34.896660+00:00 当前对齐已有真实更新；基线0更新CUDA失败独立恢复，未来组已分配

原none7177018已FAILED1:0/424秒，在C0搬入GPU时busy/unavailable；0optimizer/0保留更新，原错误/源码/旧status已保留，不记策略失败。替代none7177286已提交：先分配GPU算术，再原冻结脚本/同C0/自身16prefix/总20k；仅调度排除原失败节点。future7176963_2已RUNNING准备C0，current7177160不重启。CPU7176964依赖已改原数组afterany+替代noneafterok，仍严格要求三模型真正完成。

当前组已实际通过C0完整142窗/71episodes验证(actionFM0.004338923800)、自身16冷恢复和第17步精确重放；最近快照新增315更新、总step331，实际299训练episodes/331不同窗口。仍在训练，无新clean/OOD成绩。当前同节点GPU2算术及训练正常，原失败GPUUUID未知，根因未定，不归因整机硬件。全部冻结策略源码SHA不变，不改方法/LR/权重，不碰其他项目。[真实进展](alignment/v107_action_key_main/live_progress.json) · [错误与恢复](alignment/v107_action_key_main/runtime_recovery/findings.md)。

## 2026-11-19T20:41:31.845977+00:00 无对齐主作业已分配H100；另外两组保持原队列

7176963_0/raw7177018已Slurm RUNNING，单H100/8CPU/96G/10h，在计算节点准备C0；current/future仍PENDING用户GPU运行分钟额度，独立CPU7176964等待。未记录新增主更新、未发布新成功率。目标已获人类明确恢复，不再等待解除暂停；现有实际作业持续执行，不重复提交。[当前执行](alignment/v107_action_key_main/live_progress.json)。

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

## 2026-11-19T04:29:40.506231+00:00 三臂clean完整60例已核验；固定360例OOD开发矩阵已启动

clean：none19/20、current19/20、future20/20。唯一配对差异为clean_t02_i08：future相对两对照1胜0负；单seed/20开发案例不能宣称普遍收益。CPU7166400完成60例实际动作数组、来源、起点、counter/RNG和结果核验。future恢复GPU7166395 COMPLETED0:0/533秒，原4条动作/视频/contract及结局保留；预算恰60唯一trial，无重跑。原816秒基础设施失败、76秒CPU复现及全部源文件均保留，不算策略失败或alignment贡献。

根据完整clean证据，Codex记录AI审阅准入（不是人类审阅）；模型均训练前固定5000，OOD案例也预先锁定。CPU7166615已COMPLETED0:0，通过18唯一分片/360唯一模型案例、canonical哈希和最新400GB容量检查。GPU数组7166616（0–17，最多4并发）首四项已RUNNING，其余等待array限制；OOD成绩尚空。只读目录扫描采用已验证原子替换重扫，原模型/动作协议/科学源码不改。[clean完整结果](/path/to/Conv_AI/alignment/v94_parallel_predictive_evaluation/clean_results/findings.md) · [OOD实际矩阵与进度](/path/to/Conv_AI/alignment/v94_parallel_predictive_evaluation/ood_execution/README.md)。

当前是已暴露Long/LIBERO10视觉开发子集（每模型lighting40/background40/sensor40），非完整Plus或未见final；v3正式结果保留且不补跑。Shared实测397,169,612,800B，加剩余评测/日志预留2,030,579,072B<400GB。没有增加训练步数或使用Plus训练图像/环境；整个OOD接近clean目标仍未达到。

## 2026-11-19T04:07:29.096520+00:00 clean两组完成；future目录计数竞态已复现修复，只恢复余下16例

none7164499/current7164500均COMPLETED0:0，20例完整结束。future7164501在第4个实际结果写出后，Budget扫描撞上current的policy_timing.json.partial原子替换，FileNotFoundError退出；不是策略失败或容量超限。原4条真实结果和所有失败证据保留。独立CPU7166332实际复现原错误、验证完整重扫不漏计、核验原4条来源/动作/初始状态通过。

独立适配器不改原评测源码/模型/checkpoint/案例/RNG，只替换只读目录扫描的原子替换重试；原预算上限保留。恢复GPU7166395已在原H100 node011-28启动，只跑16个尚未完成案例，原4条复用，另外两模型不重跑。新汇总CPU7166400等待恢复；旧不可满足依赖的CPU7164746未运行取消。没有重复提交GPU或新增训练，OOD仍未提交，完整三臂成功率待核验。一次新汇总旧依赖编号被Slurm拒绝也保留，未把提交当执行。[错误、最小复现和实际恢复](/path/to/Conv_AI/alignment/v94_parallel_predictive_evaluation/atomic_scan_recovery/README.md)。

## 2026-11-19T03:34:27.349425+00:00 三组固定5000训练及独立CPU核验完成；clean评测作业已启动

三组共15000保留更新，均308clean训练episodes/4877不同窗口，共同初始化一致，最终完整FP32 optimizer/RNG checkpoint及GPU读回通过。GPU7164001/7164002/7164003均COMPLETED0:0；独立CPU7164004完成六checkpoint压缩/解压SHA、来源与覆盖验证。完整142窗口/71独立验证episodes动作FM初始0.004338924，最终none0.004306004/current0.004289339/future0.004304935；尚无新控制收益。训练合计7.3922 H100分配小时，含加载/验证/IO/扫描/保存，不是纯更新耗时。CPU7166032实际完成三张PNG/PDF学习图，已查看，原始标量与实际点保留。

容量CPU7164498已通过：Shared 397,051,189,248B，加评测/日志预留2.15GB仍低于400GB。clean GPU7164499/7164500/7164501已在原H100节点启动，当前staging/startup；实际5000部署/renderer/IPC仍待回执，0新增已计分rollout。汇总CPU7164746等待。OOD未提交，先审阅clean；未追加训练或重跑旧结果，整体OOD接近clean目标尚未达到。[训练、曲线与限制](/path/to/Conv_AI/alignment/v94_parallel_predictive_evaluation/learning_all5000/findings.md) · [独立CPU主回执](/path/to/Conv_AI/alignment/v93_parallel_predictive_main/completed.json)。

## 2026-11-19T02:47:27.268861+00:00 第二组固定5000完成；未来绝对读出有进展，控制收益仍未测

none7164001与future7164003均COMPLETED0:0，实际5000更新、308clean训练episodes/4877窗口，共同初始化一致，完整FP32 optimizer/RNG保存及GPU参数/optimizer/RNG/动作读回均通过。future最终376,066,645B checkpoint，H100分配8406秒；current7164002仍RUNNING。统一CPU7164004、容量7164498、clean GPU7164499/7164500/7164501、汇总CPU7164746仍等待依赖，没有新成功率或OOD。

future完整142窗口/71独立验证episodes动作FM0.004338924→0.004304935；实际aux（SmoothL1+cosine，绝对+delta）2.663460→1.851044。绝对读出MSE相对零state参照改善4.5%–7.3%，delta MSE仍未胜零变化。置零参照不能单独证明跨样本语义/动态信息；方向cosine未单独保存，不由总loss反推，不能称全状态无动态信息或已有控制收益。全部5000训练原始标量及固定验证点已CPU整理；4849训练窗口至少有一组有效future教师目标。[实际学习记录](/path/to/Conv_AI/alignment/v94_parallel_predictive_evaluation/learning_future5000/findings.md)。

未来教师真实使用每端点的四帧因果clip，两相机分开编码，未来组平均四端点，非单静态帧伪称视频。按实际before/after计数分离：训练编码86568 clips/907.447记录秒，验证10548/110.526秒；不把总费用当纯训练/纯forward或在线教师费用。未增加训练、换checkpoint或提交OOD，目标仍未达到。[两组完成回执](/path/to/Conv_AI/alignment/v93_parallel_predictive_main/two_completed_arms.json)。

## 2026-11-19T02:23:10.447540+00:00 首组固定5000完成；其余两组继续，尚无新控制结果

无对齐GPU7164001已COMPLETED0:0/1:59:29（1.9914分配GPU小时，含加载/验证/容量扫描，不是纯更新耗时）。实际5000更新覆盖308clean训练episodes/4877不同窗口。最终328,787,134B无损gzip checkpoint保留完整FP32AdamW/RNG；GPU参数、optimizer/RNG及物理动作读回均通过，前16冷重建证明保留。完整142窗口/71独立episodes验证动作FM 0.004338924→0.004306004；不能当clean或OOD收益。

current7164002/future7164003仍RUNNING；统一独立CPU7164004继续等待全部三组完成。容量CPU7164498、clean GPU7164499/7164500/7164501及汇总CPU7164746仍等待依赖；0新增完成rollout、0新OOD、无训练扩步或重跑。旧失败32不续训，所有旧checkpoint/成绩保留。下一步仍是完成已有两组→CPU完整核验/实际容量→严格部署与原20clean/模型；未达成整体OOD接近clean目标。[首组真实回执](/path/to/Conv_AI/alignment/v93_parallel_predictive_main/none_completed.json) · [执行入口](/path/to/Conv_AI/alignment/v94_parallel_predictive_evaluation/README.md)。

## 2026-11-19T01:09:21.318154+00:00 固定5000评测入口CPU完成；clean优先作业等待主训练

三组主训练7164001/7164002/7164003经Slurm仍RUNNING；前1000步完整142窗口/71独立episodes验证已全部完成。动作FM相对共同初始只变+0.342%/−0.125%/+0.109%；不等于clean成功。未来aux降23.5%，但绝对特征MSE相对零state参照仅好0.56%–0.65%，变化预测仍比零变化差1.55%–2.72%，不能把loss下降当有益预测或OOD收益。[实际分析](/path/to/Conv_AI/alignment/v94_parallel_predictive_evaluation/learning_at1000/findings.md)。

v94真实CPU7164473已COMPLETED0:0，跨进程写者/容量/失败租约测试通过；原140-case CPU契约保留。新CPU7164498等待主训练CPU7164004后重新容量准入，GPU7164499/7164500/7164501仅各20clean，等待容量依赖。每项先真实同allocation零动作renderer资格、5000恢复和IPC，再闭环；当前均PENDING，0新增完成rollout。OOD未提交，须先审阅clean；固定5000及140开发案例不改，不使用v3 final选点。本轮没有新训练提交/增加步数，旧失败32不续训。整个目标未完成。[执行入口](/path/to/Conv_AI/alignment/v94_parallel_predictive_evaluation/README.md)。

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

## 2026-11-18T22:27:35.135675+00:00 clean启动输入不匹配：0动作infra错误已诊断并严格恢复

原7162520/7162521在0策略动作前被canonical guard拦截，0有效rollout；不是0/20策略成功。模型部署/IPC通过，原物理初值及postwarmstate精确。零动作probe复现node010-25的RGB漂移，proprio/指令/状态仍一致；node011-28四次全精确，尚未解释其原完整进程失败。

不放宽guard、不改模型/案例/噪声；GPU7162755/7162756已在通过资格的node011-28重做4次精确输入probe后继续恢复，CPU7162757 afterok等待。原失败证据留原处，新observer在原断言前保存实际字段，先作物理动作passthrough验证。尚无新成功率/OOD/训练扩展。[诊断与真实恢复](alignment/v87_input_recovery/README.md)。

## 2026-11-18T22:06:20.845067+00:00 三组512步训练已完成，开始真实clean控制检查

v86三项GPU和CPU7162251均完成，报告CPU7162330完成，1536保留更新/3个完整optimizer checkpoint。验证FM512：joint0.255088、固定输入参考头0.251150、固定输入随机头0.363137；随机头仍在下降，不能称训练失败；联合已追上固定输入，早期退化不能当持续故障。训练池20episodes，未冒称全部308覆盖。

曲线已生成并实际查看。按独立clean验证选择固定输入参考头后，锁定原20个clean开发案例和原协议，GPU7162520/7162521正在执行，CPU7162522 afterok等待；暂无新成功率，无新增OOD或训练续步。[曲线与决定](alignment/v86_stable_input_fit/decision_after512.md) · [真实闭环状态](alignment/v87_clean_control/README.md)。

## 2026-11-18T21:25:05.000463+00:00 模块拆分完成，三组固定输入拟合已启动

v85 GPU7162129/CPU7162139均完成；原0/16端点80项精确重现。固定验证FM：初始化0.582542、头16/其余0为0.625257、头0/其余16为0.768548、全部16为0.779579。非动作组变化更大，仍不能单独归因视频encoder；无新增控制收益证据。

据此v86固定三个条件：joint_reference、fixed_nonhead_reference、fixed_nonhead_random，独立C0、相同clean20训练窗口/20episodes与20验证窗口/10episodes、LR/架构/采样不改；每组预定512更新，完整保留检查点。CPU7162209已通过，GPU7162248/7162249/7162250已RUNNING，CPU7162251 afterok等待。正在运行不计完成，旧模型不续步，大规模对齐训练未启动。[已完成拆分](alignment/v85_component_drift/findings.md) · [正在执行](alignment/v86_stable_input_fit/README.md)。

## 2026-11-18T21:07:29.851091+00:00 真实更新恢复已通过，拟合改善尚未证明

v84 GPU7161932/CPU7161933完成：16保留更新+2次恢复重放；完全重建Runtime后全部参数/非零AdamW/RNG/下一步损失精确一致，Shared保存2.209GB checkpoint。固定独立验证FM0.582542→0.779579（6改善/14变差），已训练16窗口也整体变差。16次不足判断最终学习能力，但不支持直接扩6×512，因此这些仍notrun。

下一项为v85 GPU7162129/CPU7162139固定零更新模块拆分，需重现原0/16端点后分析。0新rollout，无新clean/OOD成功率；旧模型不续步，大训练未启动。[实际报告](alignment/v84_head_fit/qualification_review/findings.md) · [当前执行](alignment/v85_component_drift/README.md)。

## 2026-11-18T20:49:20.040185+00:00 非零优化器恢复与训练能力检查已提交

v84固定clean20训练窗口/20episodes、20验证窗口/10独立episodes。原接口/采样不改，保留对应非action学习率。CPU7161924→GPU7161932→独立CPU7161933按afterok；先16次更新加2次恢复重放，要求重新构建Runtime后参数/optimizer/RNG/下一步损失精确一致。512×6拟合尚planned/notrun，未自动提交。旧模型不续训，大规模对齐训练继续停止。尚无新闭环或OOD结果。[范围、状态和证据](alignment/v84_head_fit/README.md)。

## 2026-11-18T20:35:29.888689+00:00 完整动作头接入检查已完成

两种真实策略接口×参考/随机完整头4条件已GPU7161728/CPU7161729核验：163,548,680头参数可训练，8次参考策略动作输出精确不变，action对full头/reader/videoLoRA梯度非零且finite，原video loss梯度通过；4次whole-policy step0空优化器恢复通过。共同videoLoRA初始化哈希完全一致。原新probe的未配对初始化尝试与失败复验保留，修正全局种子后通过，不改旧实验。

**0训练更新、0新rollout；非零优化器恢复/拟合尚未运行。** 总829GPU秒含原取消/失败尝试。旧32分支不继续加步数；现有native开发OOD仍53.3%/55.0%/56.7%，尚无可信普遍提升或接近clean证据。[实际实现与证据](alignment/v83_policy_head_integration/README.md)。

# Cosmos visual alignment

代码及小记录在personal scratch，模型与资产在课程Shared；GPU仅在分配的Slurm计算节点运行。

# 当前结果：完整420条开发评测已完成

UTC 2026-11-18T19:09:07.751792+00:00。全部GPU、主CPU、配对CPU和报告CPU均正常完成；训练保持暂停，项目目标尚未达到。

| 7500更新分支 | Clean | 光照 | 背景 | 传感器 | OOD |
|---|---:|---:|---:|---:|---:|
| 无对齐 | 100.0%（20/20） | 85.0%（34/40） | 25.0%（10/40） | 50.0%（20/40） | 53.3%（64/120） |
| V-JEPA2当前对齐 | 100.0%（20/20） | 87.5%（35/40） | 25.0%（10/40） | 52.5%（21/40） | 55.0%（66/120） |
| V-JEPA2近未来对齐 | 100.0%（20/20） | 90.0%（36/40） | 27.5%（11/40） | 52.5%（21/40） | 56.7%（68/120） |

完整OOD配对：current−none 7胜/5负，+1.67个百分点，任务bootstrap95%描述区间[-1.67,+5.00]；future−none 8胜/4负，+3.33，[-0.83,+8.33]；future−current 8胜/6负，+1.67，[-3.33,+8.33]。区间均跨0，不是跨seed或未见测试的显著性证明。未来分支OOD56.7%距clean100%仍差43.3个百分点，不能称已实现接近clean的鲁棒性。背景仍共同薄弱。

低clean诊断：旧同权重32→原生784输入5/20→20/20，0更新；原动作头仅LoRA而非从头训练。v81完整视频动作条件前向补测已完成：C0/none20k固定4窗口、2episodes、两类噪声下flow/H8/H17/H27及两条动作读取输出全部数值与字节一致，0更新。小范围未发现模式差异，不能外推排除全部错误。

本轮v80计分420条（clean60+OOD360）；所有真实策略失败保留，原guard未放宽，三项0动作基础设施失败归档并严格恢复。v80分配22.469GPU小时含失败/加载/容量检查，不是纯推理耗时；v81独立诊断948GPU秒另记。三组已有10000训练端点保存核验，但评测固定7500；无12500+续训。

[完整中文报告](/path/to/shared/assets/cosmos_visual_alignment/v80_native7500_evaluation/results/final_review/20261118T190310017712Z/findings.md) · [英文图](/path/to/shared/assets/cosmos_visual_alignment/v80_native7500_evaluation/results/final_review/20261118T190310017712Z/success_rates.png) · [全部配对及视频](/path/to/shared/assets/cosmos_visual_alignment/v80_native7500_evaluation/results/paired_analysis/20261118T190030889875Z/case_pairs.csv) · [视频模式补测](alignment/v81_video_mode_audit/README.md) · [动作头训练范围](alignment/clean_interface_diagnosis_20261118/action_head_training_scope.md)

一个训练seed、10任务的已暴露Long/LIBERO10开发子集，非完整Plus或未见final。发布C0见过libero_all，后训练仅308个clean LIBERO10训练episodes，71验证episodes独立，7500端点覆盖7206窗口。Shared≤400GB，旧结果保留，无新训练。

## 2026-11-18T19:43:33.948590+00:00 动作头实现与检查

新接口已实现参考+LoRA、参考+完整微调、随机+完整训练的明确区分。CPU7161197全部通过；完整头实际可训练163,548,680参数，保留原计算dtype/采样协议。GPU7161290零更新检查运行、CPU7161291等待；尚无新策略训练或新OOD结果。[实现与状态](alignment/v82_action_head_contract/README.md)。

## 2026-11-18T20:04:56.389164+00:00 动作头零更新检查最终完成

GPU7161422/CPU7161423均COMPLETED0:0。真实C0/none20k的16组采样动作字节一致；完整163,548,680参数可训练，主体梯度、原精度、8路4步路由与零更新actor恢复通过；随机完整原架构finite前向通过。旧诊断形状断言失败7161290完整归档，不是模型失败。总808GPU秒含失败。0优化器更新、0新rollout；尚未验证完整策略优化器恢复、拟合或收益。训练继续暂停。[实际实现与证据](alignment/v82_action_head_contract/README.md)。
## 2026-11-20 UTC — 原生接口对照继续；独立新多层完整head进入实际GPU

[v111执行入口](alignment/v111_scratch_multilayer_head/README.md)：CPU7180375/7180928通过，GPU7181030已RUNNING，完整C0加载/16保留更新/FP32AdamW恢复/20k训练待实证。所有6,538,088个新head参数可训练，保留三层784token空间/时间/相机位置；视频冻结，属于新head读出基线，不称AGRA或S-VAM完整集成。新方案与现有v107结构/训练范围/预算暴露不同，不能解释成单一alignment loss的比较。独立CPU7181031已排队。

v107三组训练仍用原冻结科学计划和有效句柄。首个共同完整5k动作FM为none0.004297896/current0.004314053/future0.004306945，两种对齐尚未优于无对齐基线；新clean/OOD未运行。CPU7181050只更新已测学习曲线。旧32失败分支不续训，400GB共享上限和旧资产保留不变。目标尚未达成。

## 2026-11-20 UTC — 新head的真实闭环依赖链已接好，CPU8契约完成

[v112新head评测入口](alignment/v112_fresh_head_evaluation/README.md)已由CPU7181427实际执行并通过八项契约；20clean+120已暴露Plus开发案例在新模型控制结果出现前固定。只接受v111实际完成且CPU核验的final20k，不接受旧成绩、partial或resource-yield。容量7181586→clean7181587→汇总7181588已实际排队，但新rollout仍0；还需训练与容量/部署/renderer/IPC通过。OOD未提交，且需固定18/20clean门槛及AIreview。原v107/v110实验不变，原新head AGRA/S-VAM集成任务仍开放。

## 2026-11-20 UTC — 实际新head GPU16资格通过，主训练已运行

v111GPU7181030已完成完整C0加载、5000train/142val三层特征缓存，以及16保留更新/非零AdamW/RNG/第17更新精确重放；所有8reader实际读2352tokens、动作位置0–7不变、冻结encoder无梯度。后续20k预算主训练已开始，初始随机head完整动作FM1.134600842不代表训练后效果。新head全部654万参数可训练，但视频冻结、属于独立读出基线，AGRA/S-VAM真实集成仍未完成。[GPU实际证据与进度](alignment/v111_scratch_multilayer_head/STATUS.md)。新clean/OOD结果保持空；原v107/v110锁定比较继续。

## 2026-11-20 UTC — 新head clean可在独立训练完成后先做，保留原三组全部资源预留

[资源执行补充](alignment/v112_fresh_head_evaluation/early_clean/README.md)已通过CPU7182584四项检查，不改原科学计划和评测协议。容量7182645→clean7182646→原汇总7181588等待head实际20k/独立CPU7181031；仅在当前Shared加原v107/v110完整剩余预算和本项85–90MB+5MB安全不超400GB时放行。旧PENDING7181586/7181587取消0秒并保留回执，训练/旧结果均未动。OOD未提交。

head15k完整动作FM0.070086516比10k0.065345683回升，不能从早期下降推断收敛或控制收益；最终点仍按原计划20k，实际clean/OOD保持未运行。

## 2026-11-20 UTC — 新head完整20k及真实恢复已完成，clean进入CUDA基础设施恢复

v111GPU7181030/CPU7181031均COMPLETED0:0；71.2MB完整FP32AdamW/RNG checkpoint与物理动作恢复精确。[实际完整学习曲线](alignment/v111_scratch_multilayer_head/learning_progress.md)保留20kraw训练点和7个完整142/71验证点，10k之后验证回升，不能自动增加步数或宣称control收益。CPU7183024生成实际PNG/PDF并由AI查看；图仅258048B，记在已准许clean资产额度内。

clean容量7182645已通过并保留原main/v110全部剩余预算。首次GPU7182646在已观察问题节点CUDAinit失败，16秒、0动作、未加载C0；已保留错误并仅通过提交参数排除已观察节点，同协议recovery7183061真实排队。汇总7181588等待新句柄。旧结果、原三组/v110科学计划不变；当前clean/OOD依旧没有新分数。

## 2026-11-20 UTC — 完整共同10k结果已记录，控制仍等待合格预检查

原三组同142/71验证FM none0.004303638/current0.004345841/future0.004341395，辅助拟合尚未转为更低动作FM，不宣称OOD收益。[最新完整表](alignment/v107_action_key_main/learning_progress.md)。

新headclean的H200尝试7183061 CUDA正常，但完整simstate与旧canonical有最大1.919e-14差异（图像/proprio一致），严格guard在0策略动作时停止。已保留真实数值和日志，未放松检查；同模型/案例恢复7183545回原H100/8462条件，汇总7181588等待。硬件原因未隔离，不把该尝试算控制失败或成功。[当前评测状态](alignment/v112_fresh_head_evaluation/STATUS.md)。
