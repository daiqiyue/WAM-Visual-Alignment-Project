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
