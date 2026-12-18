## 2026-11-24T07:13:09.508649+00:00 完整140条已完成；单因素权重后续正在GPU验收

| 设置 | clean | 已暴露LIBERO-Plus开发子集 |
|---|---:|---:|
| 共同v184 10k | 20/20（100%） | 72/120（60.0%） |
| 匹配无新增K/V对齐15k | 20/20（100%） | 66/120（55.0%） |
| K/V对齐0.001、15k | 20/20（100%） | 65/120（54.2%） |

原定新增5000更新、checkpoint/完整AdamW/RNG恢复和140条评测均已完成；最终CPU报告7266430已COMPLETED。相对匹配对照4例新增成功、5例失去成功，净−0.83个百分点，没有可信额外收益。光照35/40、背景11/40、传感器19/40；这是一个训练seed、已暴露的LIBERO-10/Long视觉开发子集，不是完整Plus或未见最终测试。无新增对齐的继续训练也低于共同起点，不能把全部退化归因于对齐。

唯一已预登记后续只改辅助权重0.001→0.01：独立恢复同一v184权重及完整AdamW，原生784-token、现有动作DiT、教师/层/学习率/clean数据与噪声顺序不变。独立CPU准入7273886已完成，预计整个共享空间399,865,782,528B<400,000,000,000B。GPU7273783真实RUNNING，两个分支均已执行16次更新，但冷恢复及17步原生前缀资格尚未审核；5000步GPU7273785仍PENDING依赖。不能把资格步数或排队当作正式训练完成。

原launcher7270413曾因CPU提交数上限失败；错误和旧源码均保留，已有六个作业ID保留，只修复资格依赖。CPU7274045正在合法额度内等待并只补交尚未提交的后续评测/报告阶段，不重新训练旧模型。mocked CPU重试测试全部通过，不代表GPU资格。所有旧结果与正式协议保留，训练不使用Plus或增强。

[完整结果与逐例得失](results_review/CPU_7266430/findings.md) · [训练曲线](learning_review/CPU_7262994/learning_progress.md) · [单因素后续](../native_kv_weight_followup/README.md)。

## 2026-11-24T06:11:51.193550+00:00 前100个OOD已完成：62/100，匹配64/100；仅剩20

GPU7272380已COMPLETED0:0/841秒，原控制器完成20条逐例审核；累计原顺序前100：新KV62/100、匹配无新增KV64/100、共同10k69/100。对匹配2胜4负，当前没有收益证据；不是完整各类40case或完整Plus，最后20未完成。clean此前三者均20/20。

最后原作业7272894已在compute-node真实RUNNING，实际8CPU/96G/00:40:00；观察到已运行后没有做CPU/时间更新或重投。后续0.01独立权重实验仍0GPU训练，严格等待全部140及报告、实际容量准入。

[前100完整得失与来源](development/partial_reviews/first100/findings.md) · [最后请求观察及未改动记录](evaluation_cpu_fragment/last_shard_resource_7272894.json)。

## 2026-11-24T05:55:10.181706+00:00 原定前80个OOD已完成：46/80，匹配48/80；还剩40

GPU7271796已真实COMPLETED0:0，4CPU共1232秒，原控制器已逐case审核完整20条。本原顺序前80汇总为新KV46/80、匹配无新增KV48/80、共同10k53/80；对匹配2胜4负，当前没有额外收益证据。类别分母分别28/28/24，只是开发前缀，不是完整各类40或完整Plus。clean此前三者均20/20。

下一片7272380已在compute-node真实RUNNING，实际8CPU/96G/80分钟；没有为统一资源而修改或重投这个运行中作业。剩40个固定OOD尚未完成。0.01独立权重实验仍0GPU训练，继续等待原完整140及结果报告，数据/模型/案例/科学source52和后续source83均未改。

[前80真实配对、所有得失与来源](development/partial_reviews/first080/findings.md) · [下一片真实分配及保留原配置](evaluation_cpu_fragment/next_original_8CPU_already_running_7272380.json)。

## 2026-11-24T05:28:51.745588+00:00 前60个OOD已完成：35/60，匹配36/60，共同起点41/60

GPU7270767已COMPLETED0:0/840秒/4CPU，原调度器逐例审核了本片20条；新只读汇总器亦已核验原顺序前60案例/三个checkpoint与协议/真实Slurm完成和完整得失清单。新KV35/60、匹配无新增KV36/60、共同10k41/60；对匹配1胜2负，净-1例，尚无额外OOD收益。本前缀只含任务0–4，各类20case，不当作全120或完整Plus。剩余60未完成；clean仍20/20。

4CPU分片14分钟不是CPU速度因果比较，case和I/O条件不同；还复用现有IPC记录核对同一训练current/seed7，8CPU与4CPU下该固定8×7物理动作SHA完全相同，不能扩大为所有输入等价。下一原请求7271796已按真实4CPU完整验收依据改4CPU/MinCPU4/96G/45–60分钟，未重投或改模型/case。后续0.01训练仍等待完整140及报告。

[真实前60逐例配对与来源](development/partial_reviews/first060/findings.md) · [已有4vs8固定动作核对](evaluation_cpu_fragment/existing_IPC_four_vs_eight_exact.json)。

## 2026-11-24T05:14:30.933412+00:00 4CPU实际严格部署检查通过，原OOD分片正在计分

GPU7270767真实RUNNING；原四重置exact、C0 fixture、IPC物理动作bitwise以及固定15k checkpoint/fingerprint均通过，持久状态scoring。当前快照记录3条trial，整片20尚未完成/审核；已出现的真实520step失败保留，不为提高分数重跑。4CPU完整分片耗时仍未知，不能由部署fixture宣称全面4vs8数值等价或更快。

完整已审核结果仍clean20/20、前40OOD24/40；剩80尚未完成分片审核。下一权重实验仍0GPU训练，等待原全部140及报告。科学源码/模型/案例/RNG不变。

[真实4CPU部署与捕获快照](evaluation_cpu_fragment/four_core_deployment_verified.json) · [当前已审核子集](development/first40_OOD_findings.md)。

## 2026-11-24T05:09:40.039139+00:00 原GPU7270767已真正获配H100/4CPU，正初始化

同一个原定OOD分片3请求已RUNNING于compute-node，实际4CPU/96G、TimeLimit01:00:00；授权H100 preflight通过。尚未完成四重置、C0/checkpoint/IPC及20case计分，不能称4CPU等价验收或评测完成。此前PENDING是历史状态。

已有结果仍clean20/20、前40OOD24/40（匹配24/40，共同10k29/40），后80尚未完成；原140固定清单、case/RNG/模型/动作协议不改。后续0.01训练仍等待完整报告与容量准入。

[真实分配凭据](evaluation_cpu_fragment/actual_four_CPU_GPU_start.json) · [已完成子集](development/first40_OOD_findings.md)。

## 2026-11-24T04:55:23.648697+00:00 仅修正原待运行评测的资源请求，结果不变

GPU7270767还是原同一请求，当前4CPU/MinCPUsNode4/60分钟/96G，仍等待Slurm；没有取消重投或新增case。实际观察到H100+4CPU资源碎片，前三个评测峰值RSS约63–65GiB，因此不减内存。旧两个CPU辅助器会强制改回40分钟，已只替换这两个本实验的1CPU helper；新CPU7271036真实运行，scope/4CPU60min/8CPU40min检查通过。原评测主控制器7260528不动，科学source52和后续source83哈希全部不变。4CPU实际吞吐和严格GPU检查尚未运行，不能称已通过。

当前实测成绩仍clean20/20、原顺序前40OOD24/40（匹配24/40，共同起点29/40）；剩80未完成。独立权重0.01后续继续等待原完整140报告及实际容量准入。

[实际资源更改与冲突证据](evaluation_cpu_fragment/README.md) · [已完成的逐例子集](development/first40_OOD_findings.md)。

## 2026-11-24T04:38:09.154195+00:00 原定前40OOD已完成：24/40，匹配对照24/40；仍余80

新KV15k模型前40OOD24/40，同预算无新增KV对照24/40，共同10k29/40。相对匹配对照1新增成功/1失去成功，非逐例完全相同，净差0；相对共同点0胜5负。这只覆盖按原顺序前三任务全部及第四任务4例，不能外推全120/完整LIBERO-Plus，后80未完成。新clean此前20/20。GPU7269410已COMPLETED0:0/1153秒并被原控制器审核，下一片7270767已提交。

容量整改CPU7270635已完成339秒：59组旧诊断中460份完全相同副本改硬链接，全部519原路径及内容SHA保留，0独有内容删除，不触碰v3正式、增强或活动试验。团队实测398.628GB，加入下一轮700MB及其他512MB预留约399.840GB<400GB；原路径时间戳共享的限制在保全报告明确记录。独立权重0.01后续仍0GPU训练，CPU7270413等待原完整报告7266430，保存/准入仍实际重测cap。

[前40真实配对结果](development/first40_OOD_findings.md) · [字节不变保全证据](../storage_preservation_20261123/small_reset_preservation/README.md) · [后续固定方案](../native_kv_weight_followup/README.md)。

## 2026-11-24T04:20:23.511059+00:00 原配对模型继续评测；单因素权重后续仅完成CPU准备

原模型新增5000更新与恢复审核已完成，clean20/20；已审核首20OOD17/20，与匹配15k对照逐例相同。剩余100OOD尚未完成，其中下一片7269410真实RUNNING，不能发布全120成绩。原140与报告控制器保持，不重跑旧case。

唯一预登记后续固定辅助权重0.001→0.01已在独立目录完成CPU7270289（42秒）：数值训练/教师/恢复代码逐字相同、同308train episodes/4880窗口、零权重等价及0.01的非零AdamW下一步恢复通过。它不是Cosmos GPU验收，0新权重后续训练更新。CPU7270413严格等待原完整140报告7266430后，重新核对真实容量≤400GB，才可提交16步GPU资格→CPU→同序5000→开发评测依赖链。缺容量则在GPU提交前失败，不删旧资产、不放宽cap、不改教师/层/动作头/LR。

[后续独立入口](../native_kv_weight_followup/README.md) · [实际CPU与排队凭据](../native_kv_weight_followup/queued_admission.json) · [原配对实时进度](execution_progress.md)。

## 2026-11-24T03:52:23.150377+00:00 首20 OOD与全部90梯度测量均已真实完成并审核

OOD7267889实际COMPLETED0:0/1125秒，首片20case候选17/20、匹配15k17/20、共同10k18/20；相对匹配逐例完全相同。只完成前两个任务为主的预定首片，剩余100 OOD未完成，不能外推全120或完整Plus。下一片GPU7269410已由原控制器提交。

只读诊断GPU7267423 COMPLETED0:0/512秒，三个checkpoint各30窗全部90测量齐全，三份参数/AdamW/RNG不变证明通过；独立CPU7268180 COMPLETED0:0/1秒，全部case矩阵和450参数组标量检查通过。全参数加权辅助/主梯度中位0.486%/0.547%/0.547%，cosine近正交，既不能由负号计数称强冲突，也不能当作实际AdamW更新或OOD因果。

有依据的单一后续候选仅提高固定权重0.001→0.01，其他方法因素/共同初始化/5000预算/样本及噪声顺序保持。基于clean梯度的代数缩放已实际完成，不是训练结果；尚未启动训练，先完成原全部140、容量和保存恢复资格。不是用户审批新门槛，沿用既有广泛授权。[诊断解释](gradient_diagnosis/interpretation.md) · [20例子集真实对照](development/first20_OOD_findings.md) · [条件后续契约](weight_scale_preview/conditional_followup.json)。

## 2026-11-24T03:35:39.748681+00:00 OOD已真实执行，90只读诊断也已获配GPU

OOD GPU7267889通过实际四次严格reset、IPC物理动作逐值相等和固定15k checkpoint/fingerprint验证，持久状态scoring，当前记录14条；完整分片尚未审核，不报告整体OOD成功率。已记录的真实520step策略失败按原规则保留，不重跑改善分数。

只读梯度GPU7267423已在H100 compute-node实际RUNNING、获准COE，处于初始化。CPU桥合法迁移已完成，不再以排队当作它的当前状态；90测量仍未产生，不能把CPU数值fixture当作模型梯度。原后处理7268180继续等待该GPU成功结束，全部90固定窗口/点和状态不变证明缺一不可。

两个GPU并行、未增加训练步数或新策略，没有把Plus进入训练。模型/教师/损失/初始点及原140案例不变，clean20/20已完成结论仍有效，OOD和梯度不提前解释。[实际并行观察](parallel_actual_GPU_progress.json)。

## 2026-11-24T03:28:40.461707+00:00 较早只读诊断已成功迁入获准COE，仍待并发资源

CPU队列桥7268952的实际scontrol迁移返回0；原只读GPU7267423现为coe-gpu/coe-ice，未取消重提。当前状态PENDING，Reason=MaxGRESRunMinsPerUser；提交名额问题已解除，但仍须满足Slurm并发资源限制，不是本项目GPU小时预算用尽，也不代表90测量已完成。Scope保护不触碰模型、case或其他项目。[实际迁移凭据](gradient_diagnosis/queue_migration_accepted.json)。

首个OOD GPU7267889继续在H10001313真实运行，持久状态仍是reset、0已完成trial；以接下来的actualreset/IPC/逐例文件为证，不推测成功率。clean20/20既有结果不变，原140和源码保持冻结。

## 2026-11-24T03:27:16.271413+00:00 首个OOD仍初始化；只读诊断队列桥已实际启动且保护检查通过

原OOD GPU7267889在H10001313实际RUNNING，已完成C0暂存校验135.906秒，尚无完成且经过审核的OOD trial。不是新模型或补跑；原固定140清单、动作协议与source52未改。

只读诊断GPU7267423仍PENDING。观察到较新的评测通过允许的COE迁移启动、较早诊断仍留ICE，新增单请求CPU桥7268952已实际RUNNING并生成admission.json，归属、具体Command、运行中/held/其他项目的拒绝检查通过。它只尝试将原诊断请求迁入COE，Slurm配额拒绝会保留原请求；不新建GPU、不取消、不release或提优先级，不修改模型、数据、原评测控制器和旧held支线。

首次CPU桥提交带历史CPU7267260依赖被Slurm拒绝；已从sacct确认该CPU真正COMPLETED0:0后去掉已满足的调度依赖，实际worker启动仍再次核对。原错误、重试参数和范围保留。[提交与恢复](gradient_diagnosis/queue_bridge_submission.json) · [实际保护检查](gradient_diagnosis/queue_bridge/admission.json)。新OOD成功率与90梯度结果仍为空。

## 2026-11-24T03:20:40.753077+00:00 首个OOD分片已真实获配H100，正在初始化

原GPU7267889在compute-node实际RUNNING，使用coe-gpu/coe-ice，固定TimeLimit00:40:00；不是补跑或新策略。原140开发调度7260528正常运行，clean20/20已完成，第一片OOD尚无经过审核的trial或成功率。只读梯度GPU7267423仍PENDING，未推断其结果。此前PENDING为历史观察，未因等待重启或修改案例/协议。[实际OOD启动观察](development/first_OOD_GPU_start.json)。

## 2026-11-24T02:51:25.385939+00:00 只读梯度结果审核已接入并通过CPU检查，两个GPU请求仍排队

OOD7267889、只读梯度7267423均由实际Slurm确认PENDING，原调度器7260528仍RUNNING；不是失败/停止，不重启或重投。已完成clean20/20结论不变，新OOD和梯度结果为空。

新增独立CPU审核将严格检查所有90固定点/窗口和全部参数组、原始标量计算及GPU状态不变凭据，不选择有利行。新汇总器代码审查复现了generator无len的错误，原源码/实际TypeError/旧标量fixture收据保留；只影响尚未执行的后处理。修复后CPU7268137实际COMPLETED0:0，新检查涵盖generator、unavailable渲染、各向异性/零梯度与错误cosine/范数/非有限值拒绝。它不替代真正GPU梯度证明。

真实CPU后处理7268180已提交，严格afterok GPU7267423+CPU7268137，尚未运行。没有任何策略更新、新checkpoint、Plus训练或新case选择，原140比较保持冻结。[审核提交](gradient_diagnosis/review_submission.json) · [问题复现与修复范围](gradient_diagnosis/analysis_recovery/README.md)。

## 2026-11-24T02:38:04.769759+00:00 新clean20已实际完成并审核：20/20，首个OOD分片已提交

首片GPU7266991实际COMPLETED0:0/973秒；冻结控制器已生成verified_shard0，全部20条clean结果合法、checkpoint/protocol和case列表一致。新候选20/20，共同v18410k20/20、匹配无新增KV15k20/20（两者复用旧已核验结果，不算新seed/新rollout），配对新增成功0/失去成功0。此开发小样本只说明未观察到clean成功率下降，不能证明普遍等价或OOD收益。

原控制器已自动提交第一片OOD GPU7267889，剩余120个固定Plus案例尚未完成。只读梯度GPU7267423仍排队，无测量结果；没有加步数或修改模型/教师/loss/动作头/数据和case清单。全部科学源保持冻结。[clean原始来源与说明](development/clean_findings.md)。

## 2026-11-24T02:30:19.321939+00:00 新候选首片通过真实部署/重置/IPC，进入实际scoring

H1007266991仍真实RUNNING。持久状态已进入scoring，模型SHA与锁定15k终点一致、参数指纹与冻结评测plan一致；actual reset proof四次全部exact，IPC_action_equivalence的物理动作bitwise_equal为true。已进入真实trial执行，当前观察完成3条，分片审核尚未完成，不提前给整体clean/OOD成功率。读出的是实际GPU文件，不是CPU夹具或旧模型结果。

只读梯度GPU7267423仍pending；本轮尝试把这一个自己的待运行请求迁移COE被QOS配额拒绝，原ICE40分钟请求保留，没有取消/重提/改其他项目。原140案例与模型/动作/RNG协议均不改。[真实部署观察](development/deployment_observed_7266991.json)。

## 2026-11-24T02:23:53.263196+00:00 首个开发GPU分片已真实启动

Slurm7266991真实RUNNING在compute-node，分区coe-gpu/coe-ice，time-limit00:40:00。CPU迁移桥在允许名额出现后成功使用获准COE队列；实际GPUpreflight已打印AUTHORIZED_H100_ALLOCATION。当前仍初始化，尚无完成trial和新成功率。前面本轮开始时的PENDING是历史观察，不是当前状态。

只读梯度诊断CPU7267260已COMPLETED268秒，GPU7267423已实际提交，当前测量仍not run；其固定90测量不会更新策略，也不影响140开发评测。完整新模型/原始正式结果都保留，目标尚未实现。[真实GPU启动观察](development/first_actual_GPU_start.json) · [诊断契约](gradient_diagnosis/README.md)。

## 2026-11-24T02:22:21.194664+00:00 首个开发分片继续等待资源，新增只读clean梯度诊断已真实通过CPU并提交GPU

上一轮为实际进展：完整终点审核/曲线和time-only资源恢复已执行，不是重述准备。本轮先重新检查原GPU7266991仍真实PENDING；不会因排队或观察超时重启、补造成功率或改变固定140清单。

新增CPU7267260实际COMPLETED0:0/268秒，几何度量五项数值检查与数据/source/权重点核验通过；固定原训练前30行，30episodes/十任务各三个名义时间段，不依赖rollout成败。GPU7267423已提交ICE，COE首先被QOSMaxSubmitJobPerUserLimit拒绝，原错误保留。它只读三个已有权重点C0(10k)/matched15k/currentKV15k，同30clean窗、原action+video主目标和lambda0.001辅助梯度，共90测量；不训练、不生成新checkpoint、不评测Plus，不影响原评测。

该诊断将检查真实可训练参数上的梯度量级/方向与保存的AdamW二阶矩度量。后者不是实际AdamW更新或控制因果证据，禁止由CPUfixture、梯度方向或辅助下降直接宣称OOD收益。全部GPU恢复/梯度/状态不变测量当前尚未运行，不提前报告结果。[固定范围与限制](gradient_diagnosis/README.md) · [真实提交](gradient_diagnosis/submission.json)。

## 2026-11-24T02:07:38.158096+00:00 独立终点审核及曲线均完成，首个固定开发分片已排队

CPU7262337 COMPLETED0:0/288秒，完整5000样本顺序/覆盖/检查点/来源检查通过；额外只读CPU7266973 COMPLETED0:0/11秒，最终保存文件全参数+AdamW+RNG SHA与GPU保存时一致，336个FP32 optimizer moments均有限，计数全部15000。主GPU已成功退出，尚无新的策略成绩。

最终曲线CPU7262994 COMPLETED0:0/11秒，五个预定验证点全部实测，图已实际检查。教师20窗相对同预算KL下降0.093%，20/20窗口与十个episode均微幅改善；动作FM36/71episodes改善、35退化，平均仅低0.0132%，没有广泛控制收益证据。固定15k不按开发分数选点。[最终曲线](learning_progress.md) · [逐例离线差异](matched_validation_15000/findings.md)。

实际GPU训练相关总成本2.5791667小时，包含排错/资格/只读基线与两次主分配，明确不含旧复用对照训练及后续评测。当前仍无总GPU小时预算限制，继续遵守PACE和400GB上限。

原CPU调度7260528与队列桥7265582均运行。首片GPU7266991已提交，PENDING Priority；COE/QOS迁移被Slurm配额拒绝，组合请求导致40分钟缩短也未生效。已单独实际执行time-only update，返回0，当前TimeLimit00:40:00；没有修改模型、案例、物理/RNG/动作协议或其他项目。新CPU7267021已实际RUNNING，只为本实验自己的后续pending评测单独缩短原预先批准的请求，原迁移桥继续独立尝试COE，避免相同耦合错误。旧失败事件完整保留。[实际单独调整](evaluation_queue_bridge/separate_time_update.json) · [time-only准入](evaluation_time_bridge/admission.json)。

结果CPU7266430现严格等待原140调度、最终曲线与新增序列化检查全部成功，尚未运行。新clean/OOD成功率为空，不把排队算完成。

## 2026-11-24T01:58:51.754338+00:00 主GPU成功退出，最终离线验证完成，独立CPU正在审核

Slurm7262336实际COMPLETED0:0；第二次分配3822秒，第一段3749秒，不能只拿sacct最近一段当总GPU时间。最终checkpoint15000已真实保存91017668B，SHA b85f8c7b588be1191e525095dca505302f9eedbd665ab9c48d00452beb020271；GPU端FP32可训练参数/AdamW/RNG及物理动作恢复通过。独立CPU7262337当前RUNNING，尚未写training_verified；最终曲线7262994和开发调度7260528仍等待它。

固定终点离线验证full142/71episodes动作FM0.003106715047、MAE0.012054922977、first-four0.012080046984；匹配无新增KV对照分别0.003107126408、0.012061008646、0.012053789378。教师KL仅20窗/10episodes，候选2.390258014202，对照2.392483949661，下降约0.0930%；不能由此宣称OOD收益或充分收敛。完整曲线由已排队CPU生成，不重复提交。

Shared保存前398722354176B，含全部在途预留399762150400B<400GB；最后91MB计入该预留。新clean/OOD尚未运行、成功率保持为空。[真实完成观察](final_gpu_completion_observation.json)。

## 2026-11-24T01:52:11.836891+00:00 5000次新增更新真实完成，最终验证与保存仍在运行

三份原始日志（资格16+前段2484+后段2500）已完整记录10001–15000共5000次保留更新；实际Slurm7262336仍RUNNING，正在执行固定终点验证/保存流程。此观察不是最终模型验收；独立CPU7262337、最终曲线7262994和140开发评测仍等待主作业成功退出。没有新clean/OOD成功率。参数/AdamW/RNG的跨节点下一步逐值恢复已通过，全部52冻结来源SHA不变，模型/loss/教师/LR/样本清单未修改。

[真实5000行观察凭据](all5000_updates_observed.json) · [当前作业链](submission.json)。

## 2026-11-24T01:38:17.161600+00:00 纠正独立多层头历史状态，不重跑既有140条

从v112 full_completed、原始140逐例CSV、配对CSV和两个CPU的Slurm完成记录核实：随机初始化多层头已完成20k与140开发，clean18/20、OOD20/120；旧status/README是过期快照。本次只有CPU文件读取，0新训练/rollout。AGRA/S-VAM真实集成仍未完成；它不是当前对照，不混入本轮分母。当前主GPU7262336真实RUNNING，总step14323；最新精确状态以作业和日志为准。[核验记录及解释](head_history_readback/findings.md)。

## 2026-11-24T01:33:04.380134+00:00 当前配对实验：新增4050/5000，完整结果报告已接入

H1007262336第二次分配继续RUNNING，总step14050；跨节点完整下一更新已精确验证。固定15k尚未完成，独立审核7262337、学习曲线7262994和原140开发调度7260528仍待依赖；新成功率保持为空。

新增只读CPU汇报7266430已实际提交，严格等待开发调度与最终学习曲线均完成，只接收280条原140对照+新140候选完整矩阵，并核对全部配对、checkpoint/protocol及来源SHA。同时报告匹配15k对照与共同10k起点；原始逐案例数据/paired差异、分场景英文简图及中文解释保留。CPU内存夹具已通过，缺失/重复案例、错误分子、错误配对和错误起点计数均拒绝；夹具不是模型结果。该报告尚未运行，不增加GPU/策略调用。[报告任务](results_review_submission.json)。

CPU小资产查重7266202实际COMPLETED0:0/762秒：完整SHA找到776组同字节候选，可能释放3462528512B；其中包含受保护旧归档，尚未逐组批准，因此本次没有执行硬链接或删除，不能算已腾出空间。当前训练与后续140已有容量预留。本轮模型、教师、动作头、loss、LR、数据与评测清单均未更改。

## 2026-11-24T01:07:03.667559+00:00 真正跨节点完整下一步已逐值复现，后半段实际更新

H1007262336第二次分配已在compute-node运行，第一段为compute-node。重新建模并新建冻结V-JEPA2教师后，12500的全部可训练参数/AdamW/RNG和物理动作检查通过；首个12501更新的整条loss记录、更新后全部可训练参数/optimizer/RNG的SHA与第一段丢弃探针完全一致。独立CPU只读检查再次比对实际第一行和预存探针、对应state SHA、52份冻结来源，均通过。[真实跨分配证据](segmentation/cold_resume_independently_checked.json)。这不是仅CPU夹具或同进程重建，未重置AdamW、噪声种子或采样位置。

最近status总step12800，新增2800/5000；第二段实际落盘311条更新，最近最多50条平均1.206秒/更新。第二段按第一段3749秒实测将请求从90降为75分钟，固定剩余2500更新和全部loss/数据/教师/头/精度不变；不是全项目GPU小时上限。[资源调整凭据](segmentation/second_allocation_measured_walltime.json)。最终15000 checkpoint、独立CPU7262337及新140开发评测仍未完成，成功率留空。

新增CPU7265579已COMPLETED，独立队列桥接器7265582已提交并等待实际终点审核。它只检查本实验EVAL_GPU命令的待运行作业及UID/账号，不触碰主训练、运行中/挂起或其他项目作业；不创建GPU作业、不取消/释放、不写case或dispatch。七个旧同接口参考分片最长843秒，预先将未来待运行评测请求设为40分钟；有空名额时可将ICE/coc-ice转至COE/coe-ice。案例、源脚本、物理/动作/RNG协议和fixed15k均不改，原GPU评测仍由冻结控制器执行。[实际CPU准入](evaluation_queue_bridge/plan.json)。

新CPU逐例描述：相对10k共同点，12.5k教师KL20窗口18改善/2退化，10episodes均值9改善/1退化；动作MAE142窗口72改善/70退化，71episodes均值31改善/40退化。这些相关窗口不是独立试验，预算未匹配到15k，因此不视为alignment的因果收益或控制成功率。[完整逐窗口表](clean_progress_12500/findings.md)。

教师“当前”目标真实为[-12,-8,-4,0]因果片段的两个tubelet时间组平均，再从16×16池化为8×8；actor仍保留原生future noise tokens。空间关系对齐没有历史光流重投影，腕部移动可能增加目标难度，仅记为未验证限制，没有据此改配置。[当前方法精确范围](method_fidelity.md)。

## 2026-11-24T00:20:43.055394+00:00 原生KV2500恢复点真实保存且独立CPU通过，第二段等待GPU

主H1007262336第一段实际完成2500次新增更新（资格16+主2484），另一次12501探针已恢复丢弃。checkpoint12500已写Shared，90716697B，SHA a24e2c7b82c68ac2033ed7f5f257358361818302ebed37e4316257300ef3b917；同分配的完整参数/AdamW/RNG恢复和物理动作一致性检查通过。独立CPU7264346实际COMPLETED0:0/114秒，压缩/原始SHA、全state SHA、参数指纹和实际2484行顺序均通过；336个FP32可训练tensor/8160256参数、336个AdamW状态、所有计数12500且moments有限。真实梯度覆盖308train episodes/2485不同当前窗口，不算2500个独立示范。[真实保存与CPU证明](segmentation/boundary_cpu_verified.json)。

Slurm按计划自重新排队，Restarts1，当前`PENDING|(Priority)|coe-gpu|coe-ice`；原afterok终点审核7262337、开发调度7260528仍等待主模型完成，没有提前评测。实际跨分配的新模型/新教师12501更新比对仍未运行，不能把CPU完整性或同分配roundtrip称为它已通过。第一段实际分配3749秒（62分29秒），不是当前sacct重新计时的0秒；排错/资格/补测加第一段的已关闭分配合计5463 GPU秒，整个新试验总GPU小时仍为空。[逐分配实际成本](learning_review/CPU_7264347/training_costs.json)。

CPU7264347实际完成四点学习曲线10000/10016/11000/12500。10k→12.5k：full142动作FM0.003039511253→0.003083071068（+1.4331%），动作MAE0.012050627031→0.012088669053（+0.3157%），first-four MAE0.012054461747→0.012073311738（+0.1564%）；固定20窗教师KL2.393391466141→2.390943765640（-0.1023%）。目标仅小幅拟合，动作指标略退，尚不能判断平台期，更不能宣称OOD增益。保持固定总5000更新/15k终点，不因中途指标改变配置；新140开发成功率仍为空。[真实曲线与全部原始点](learning_review/CPU_7264347/learning_progress.md)。

Shared保存前398631636480B，含原800MB本试验与512MB其他在途资产预留399762150400B<400GB，当前新增约90.7MB恢复点计入该预留，不删除旧结果。新方法仍用原784/原动作DiT的QVLoRA、视频LoRA和8bridge；不称从头训练完整action head，旧完整scratch head要求仍开放。无新增教师、扰动增强、测试环境训练或在线教师。

## 2026-11-23T23:17:40.770933+00:00 原生KV主续训已真实运行：新增保留166/5000，恢复读出逐值一致

H100主作业7262336已在compute-node获配并真实更新，当前观测总step10166，包括16次资格前缀和150次新增主更新。不是5000完成，也没有本候选新成功率。共同起点142验证窗/71episodes的逐窗口动作MAE和first-four误差与原v184记录完全一致；恢复10016后，20个资格窗口的完整指标逐值复现。主训练首更新的辅助梯度到视频LoRA与bridge均非零。指标相等不冒充逐元素动作张量相等。[CPU只读实际启动核验](segmentation/actual_startup_verified.json)。

仅16步的同20窗辅助KL从2.393391466140747到2.39315687417984；两个早期点不能证明收敛或OOD收益。固定5000预算、原784-token/动作DiT/完整AdamW、教师/损失/学习率/样本顺序/精度均保持原冻结协议。12500边界之后仍须实际跨分配验证完整参数/optimizer/RNG和下一更新；CPU9=4+5夹具通过不能代替尚未运行的GPU边界检查。

独立终点审核7262337和固定20clean+120Plus开发调度7260528继续等待真实训练完成。已完成的无对齐15k模型/结果按既定代码等价与17步精确前缀规则复用，不作为新seed或新增rollout。既有只读匹配基线教师验证7260847已成功转入获准coe-gpu/coe-ice，仍以实际完成证据为准；未修改其他项目作业。Shared最近全量398631636480B，含全部预留399762150400B<400GB；当前主作业尚未新增checkpoint。训练覆盖仍308episodes/4880重复RGB窗口，不宣称扩数据。整体OOD接近clean的目标仍未实现。

[主日志](segment-gpu-7262336.log) · [实时训练状态](training_status.json) · [执行协议与证据](segmentation/README.md)。

