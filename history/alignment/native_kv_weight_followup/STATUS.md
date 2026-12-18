## 2026-11-24T14:56:49.270988+00:00 固定5000更新与140条开发评测/报告全部完成，无OOD净收益

原最终GPU7285687实际COMPLETED0:0/1158秒，全部7分片140案例已审核；调度7284010、监督7284011和结果CPU7286116均COMPLETED0:0。高权重clean19/20、OOD65/120；0.001为20/20、65/120；匹配无新增KV20/20、66/120；共同10k20/20、72/120。高权重相对匹配6赢7输，相对低权重6赢6输；不追求正结果、不重新评测正式集或真实失败。

0.01相对0.001验证KL−1.502%、动作MAE+2.740%（58/71 episode变差），相关参数确已变化，但无控制净收益。所选高权重完整分配共4.79361GPU小时，含原失败/零策略诊断，不冒充全项目费用；旧控制复用，不计新seed。下一步为真实C0参考GPU验收，CPU小网络通过不是准入训练；新容量只读CPU7286215已提交，不删除旧资产或恢复历史hold。整体目标仍未达成。

[完整四组表、逐例/成本与下一决定](current_result.md) · [英文图](progress_readback/fixed_prefix_OOD120_20261124T144800Z/four_arm_success_rates.png)。

## 2026-11-24T14:30:08.871110+00:00 OOD前100已审核：高权重61/100、低权重62/100、匹配64/100

新增累计120/140条有效评测；高权重clean19/20，其余三组20/20。固定OOD前100/120，高权重61/100、低权重62/100、匹配无新增KV64/100、共同10k69/100。相对匹配3新增成功/6失去成功，相对低权重4/5；仍无净收益。高权重三类光照33/36、背景10/32、传感器18/32，前缀不等同完整Plus或新正式测试。

原GPU7285369实际COMPLETED0:0/815秒，20案例和原严格reset/IPC审核通过；最后原GPU7285687已实际RUNNING，调度7284010/监督7284011运行。剩余20个固定OOD，不重跑真实失败、不改权重/教师/头/LR或新增训练。

已完成前缀评测7210GPU秒（含失败842秒与诊断449秒），训练8889秒，所选已完成分配合计4.47194GPU小时，不计未完成分配、复用控制或旧研究。[全部逐案例/来源和费用](progress_readback/fixed_prefix_OOD100_20261124T142906Z/findings.md) · [旧机制与实际状态核对](prior_method_review/findings.md)。

## 2026-11-24T14:21:31.642621+00:00 旧方法只读核对完成，未恢复历史hold或增强

核对已有终态记录而非README计划快照：v123旧DINO投影OOD67/120、限幅62/120，描述区间含零；v126未来噪声一致性61/120、匹配65/120。v72实际到10k后hold，不是20k已完成；其anchor为视觉读出监督。不同历史配方不混入当前四组表。v370生产7238640/另一历史7241684仍JobHeldUser，不释放；取消的v417不冒称已训练失败，旧Plus外观训练配方不复用。

本次0新训练/GPU申请/rollout/Shared写入，当前7285369固定评测继续。[关键机制、实际状态与来源SHA](prior_method_review/findings.md)。

## 2026-11-24T14:15:17.537395+00:00 OOD前80已审核：高低权重46/80，匹配对照48/80

新增累计100/140条有效评测，clean19/20（其余三组20/20）；固定OOD前80/120，0.01与0.001均46/80（57.5%），匹配无新增KV48/80（60%），共同10k53/80（66.25%）。相对匹配3新增成功/5失去成功，相对0.001为4/4；相同总分不代表逐案例结果相同，仍无可信净收益。高权重光照25/28、背景8/28、传感器13/24，是前缀而非全120或完整Plus。

原GPU7284625实际COMPLETED0:0/1115秒，原reset/IPC与20案例审核通过；较慢启动未改worker或重启，一次只读CPU观察未得到进程映射，不作为原因解释。下一原流水线GPU7285369已实际RUNNING，调度7284010/监督7284011运行；剩余40个固定OOD继续，不改因素、不新增训练或重跑真实失败。

本前缀评测含失败842秒/零策略诊断449秒共6395GPU秒，训练8889秒，所选已完成分配合计4.24556GPU小时；尚未完成分配、复用控制和其他研究排除。[全部逐案例配对及真实费用](progress_readback/fixed_prefix_OOD080_20261124T141416Z/findings.md)。

## 2026-11-24T14:07:19.300802+00:00 第四批OOD原验收通过，启动后计分继续

原GPU7284625在合格012-18 H100实际RUNNING；原4次canonical reset和8×7 IPC物理动作逐字节一致，实际进入scoring。启动较慢期间未重启、改模型或放宽检查；一次独立CPU-only只读step未取得cgroup进程映射，该空结果不能推断停止或根因，原worker自行继续。两个CPU调度7284010/监督7284011仍运行。

累计仍80/140已审核；60个固定OOD含当前分片仍待完整执行/审核，不把当前部分计分混入表格，不重跑真实失败、不改方法或训练预算。[Slurm、严格验收与只读观察记录](progress_readback/startup_inspection_20261124T140226Z/qualified_scoring.json)。

## 2026-11-24T13:59:59.052103+00:00 完整5000步终点参数差异CPU实测完成

CPU7284885实际COMPLETED0:0/46秒，四个已有checkpoint的336个FP32张量/8,160,256参数读取并核对指纹，0模型/仿真/GPU调用、0训练或Shared写入。相对匹配原生15k，video LoRA数学B@A差值/原生自身更新范数：0.001为9.48%、0.01为97.01%；bridge原始参数对应8.90%/72.65%。不能再把未观察到控制收益简单归结为对齐完全未改变模型。

上述是完整训练轨迹差，包含主loss与AdamW交互，不是单独辅助梯度、整个视频主干变化百分比、BF16表示变化或控制贡献。固定140条评测继续；不据此新增训练、加权或修改方法。[原始数据、中文解释与限制](parameter_readback/interpretation.md)。

## 2026-11-24T13:46:28.026191+00:00 OOD前60已审核：高低权重35/60，匹配对照36/60

新增累计80/140条有效评测，clean19/20（其余三组20/20）；固定OOD前60/120，0.01与0.001均35/60，匹配无新增KV36/60，共同10k41/60。三类各20个案例：高权重光照18/20、背景7/20、传感器10/20。相对匹配1新增成功/2失去成功，相对0.001为1/1，未证明OOD净收益；仍是单seed已暴露开发子集。

原GPU7284009实际COMPLETED0:0/983秒，严格reset/IPC和逐案例审核通过；下一原流水线GPU7284625实际PENDING，调度7284010/监督7284011运行。剩余60个固定OOD，不重复真实失败、不改模型因素/终点或案例。前缀评测含失败842秒及诊断449秒共5280GPU秒，训练8889秒，所选已完成分配合计3.93583GPU小时；不包含未完成分配、复用控制或旧研究。

[真实逐案例配对与成本](progress_readback/fixed_prefix_OOD060_20261124T134504Z/findings.md) · [既有clean验证逐episode分析](validation_readback/CPU_20261124T134331Z/findings.md)。

## 2026-11-24T13:44:24.931881+00:00 已有clean验证逐episode分析完成：较强对齐动作误差普遍上升

新CPU分析只读取锁定终点的142个验证窗口/71个episode，六组预先固定配对，0训练/模型/仿真/GPU调用，不选checkpoint、不使用OOD输入。权重0.01相对0.001 MAE+2.740%，58/71 episode增加；相对匹配原生15k MAE+2.688%，53/71增加。已有平均动作误差退化不只是少数窗口拉高；这不是闭环成功率或多训练seed显著性，不能用作已证明的OOD因果解释。固定140条开发评测继续，不改变任何因素。

[全部指标、逐窗口差值与固定分析协议](validation_readback/CPU_20261124T134331Z/findings.md)。

## 2026-11-24T13:35:34.679064+00:00 恢复分配原严格reset/IPC全部通过，真实计分中

GPU7284009实际RUNNING；该分配4次canonical reset逐字段/图像精确，IPC的8×7物理动作逐字节一致，worker进入scoring。调度7284010与监督7284011运行。该结果证明本次执行资格，不证明历史渲染差异根因，也不算新任务成功。原模型/方法/83科学源码、固定案例和随机数规则保持；此前60条审核结果保留，80个OOD仍待完整执行和审核，不因中途结果调参或重跑真实失败。

[实际reset、IPC和Slurm凭据](progress_readback/qualified_scoring_20261124T133534Z/observation.json)。

## 2026-11-24T13:29:47.650039+00:00 固定OOD评测在已诊断节点实际启动

原请求7284009已获配012-18 H100，实际RUNNING；调度7284010、监督7284011保留。此前16次零策略reset通过是资格诊断，新分配仍需原canonical reset、C0动作与IPC验收；启动不算新增有效rollout。已审核保持60/140：clean19/20、OOD24/40；剩余80个固定OOD，不重复已完成案例、不续训或修改方法。

[实时Slurm证据与结果来源](progress_readback/qualified_worker_started_20261124T132947Z/observation.json)。

## 2026-11-24T13:16:46.901130+00:00 零策略诊断16/16通过，原OOD评测请求在合格节点恢复

实际诊断7283401 COMPLETED0:0/449秒，A/B原环境与C/D固定Python hash均4/4 canonical精确；对应31场景数组、编译XML、GL一致。没有复现原差异，不支持hashseed解释；根因仍未知，不改生产随机设置。16次reset不是任务rollout。原失败842秒与449秒诊断都真实计费，不记策略失败。

新GPU7284009当前PENDING，ICE/coc/H100、指定已测试012-18节点、保留原8CPU/96G/40分钟；新分配仍须完整原reset/IPC验收。调度7284010/监督7284011已RUNNING，资源入口及原body SHA另存，83科学源码保持不变。只提交剩余shard3–6，已有60有效结果不重复；80OOD尚未完成，不新增训练或改方法。

现有效clean19/20、OOD前40为24/40（匹配/0.001均24/40），整体收益仍未证明。已完成本前缀及基础设施4297秒+训练8889秒=3.66278GPU小时，当前未完成分配费用保持未完成。

[完整实测诊断、恢复入口与实际费用](renderer_reset_diagnosis_7282829/README.md)。

## 2026-11-24T12:46:30.279813+00:00 第三批OOD再次零动作reset失败，零策略GPU诊断PENDING

原GPU7282829在同一010-30节点的另一GPU分配上canonical RGB失败，物理状态/proprio/指令逐值一致，0策略执行；471秒费用和原路径错误记录保留。此前该节点另一分配已通过并产生有效20例，所以节点排除本身未解释原因。调度7282391与监督7282392均已因终态退出，不再标running。

现有60有效结果不变：clean19/20、OOD前40为24/40（匹配及低权重也24/40），剩余80OOD未执行。实际新诊断7283401为PENDING，同一H100上四个独立进程检查继承环境/固定Python hash，0模型加载/动作推理/训练；四条件结果未测保持unavailable。原canonical gate、案例及83科学源码不变，未据中途成绩改参数。

两次失败累计842GPU秒，不计策略失败。已完成前缀及失败费用3848秒+训练8889秒=3.53806GPU小时，诊断与后续未完成费用不填。只读报告所有计数和逐例配对复现，新增来源快照可追溯。

[实际失败、图像对比、诊断方案与费用](renderer_reset_diagnosis_7282829/README.md)。

## 2026-11-24T12:14:36.556834+00:00 OOD前40已审核：新旧两权重和匹配对照均24/40，下一批PENDING

新增累计60/140条有效评测：clean19/20（0.001、匹配对照和共同10k均20/20）；固定OOD前40/120，新0.01为24/40（60%），0.001及匹配对照也均24/40，共同10k为29/40。相对匹配及低权重均1新增成功/1失去成功，没有净收益；仍只是单seed已暴露开发前缀，不称完整Plus或最终OOD结论。

恢复GPU7282390实际COMPLETED0:0/1119秒，原严格reset/IPC及20条逐案例审核通过；原失败7282034的371秒保留，不混作策略失败。下一GPU7282829当前PENDING，恢复调度7282391与监督7282392继续，剩余80OOD固定案例。83科学源码及另外记录的节点排除wrapper保持；不改参数、加训练或挑案例。

实际已完成前缀评测3377GPU秒（含失败371秒），训练相关8889秒，所选已完成分配合计3.40722GPU小时；不含正在排队/运行的后续分片、复用对照或其他旧研究。只读通用汇总已在真实20/40前缀执行，旧20前缀四组计数/逐例配对完全复现，0新增GPU调用或训练。

[全部计数、逐案例CSV、费用及源码快照](progress_readback/fixed_prefix_OOD040_20261124T121325Z/findings.md)。

## 2026-11-24T12:02:35.161827+00:00 恢复GPU精确reset与IPC均通过，OOD实际scoring继续

替代GPU7282390在010-30 H100实际RUNNING，原四次canonical初始化逐字节一致、进程间物理动作逐字节一致；worker进入实际scoring，调度7282391/监督7282392运行。全部检查与83原科学源码未变，恢复入口wrapper SHA另核对。已有40有效案例保持，剩余100OOD继续原计划；新分片尚未审核，不能把恢复资格通过算作新增成功。

原GPU7282034的0动作图像检查失败、原路径日志/数组及371GPU秒费用保留；原始差异根因尚未确定。本次操作恢复不计为alignment方法贡献，也未重跑真实策略失败。

[实际恢复资格与完整失败记录](renderer_reset_recovery_7282034/README.md)。

## 2026-11-24T11:54:54.466762+00:00 第二批OOD零动作reset失败已归档，恢复作业已提交

原GPU7282034在010-20节点canonical初始RGB检查失败，物理状态/proprio/指令逐值一致，尚未加载策略、0scored rollout；371GPU秒计入基础设施成本，不记策略失败。失败图像差异为外部5.33%/腕部2.11%的RGB元素，不能忽略；根因尚未确定。旧日志和失败运行目录保持原路径，已有40有效结果保留。原调度7281203/监督7278371均FAILED并归档。

实际新提交GPU7282390（已RUNNING，H100/010-30节点）、调度CPU7282391/监督CPU7282392（运行）。只增加该节点排除，复用原GPU入口、模型、140案例和全部严格reset/IPC/动作检查；恢复入口wrapper另记SHA，83原科学源码不变。本地0GPU范围fixture通过，不重复已完成shard0/1；新的GPU资格仍待验明，不能提前写恢复成功。原6个资格/训练/审核ID保留。

当前已审核仍clean19/20、首批OOD16/20（匹配及低权重17/20），剩余100OOD未完成，不续训或改参数。

[实际错误、像素对比、恢复入口与提交凭据](renderer_reset_recovery_7282034/README.md)。

## 2026-11-24T11:39:42.072557+00:00 首批OOD20已审核：16/20，对照均17/20；下一批运行

本轮已审核40/140条：clean19/20（对照和0.001均20/20）；固定OOD前20为16/20（匹配无新增KV及0.001均17/20）。首批OOD光照8/背景8/传感器4，不是全部120或完整Plus。相对匹配和低权重，OOD0新增成功/1失去成功plus_t01_c1_v0_i07；clean失去clean_t05_i08。保留原失败，不重跑。

原GPU7281640实际COMPLETED0:0/1020秒；下一GPU7282034实际RUNNING，调度7281203及监督7278371运行。剩余100旧Plus开发案例继续固定计划；83科学源码SHA不变，没有依中途成绩改因素、续训或挑案例。当前未证明整体OOD收益，目标仍未完成。

[完整首批表格、逐例配对及作业凭据](progress_readback/OOD20_verified_20261124T113942Z/findings.md)。

## 2026-11-24T11:22:21.515504+00:00 新权重clean20审核完成：19/20；原OOD作业已运行

新权重0.01固定终点clean为95%（19/20），GPU7281258实际COMPLETED0:0/867秒，20案例、checkpoint、protocol逐条审核通过。同预算无新增对齐与0.001均20/20；新失败clean_t05_i08保留，不重跑。这里只是单训练seed/20例已暴露开发集差异，不扩大为因果或普遍显著性。

原首批OOD_GPU7281640短暂配额等待后已实际RUNNING，COE/ece/H100，CPU调度7281203与监督7278371继续运行。剩余固定120旧Plus开发案例尚无审核成绩，继续原计划，不根据clean结果改教师/头/LR/权重、加步数或选中途checkpoint。83科学源码SHA保持。

[clean完整结果与真实OOD状态](progress_readback/clean20_verified_20261124T112221Z/findings.md)。

## 2026-11-24T11:06:47.836306+00:00 第一批固定clean开发评测GPU已运行，成绩未出

独立审核7273786/87/88均COMPLETED0:0，完整5000更新与checkpoint/FP32参数/AdamW/RNG验明，训练/验证曲线已生成。CPU调度7281203和监督7278371运行；第一批GPU7281258已真实RUNNING，ICE/coc/ece、H100一张、8CPU/96G，对应固定20clean案例。尚无完成shard或新成功率；后续固定120个旧Plus开发案例，不把GPU启动当完成。

评测plan `92e29a277cfd46f0d11ae9fa0aca98f55e211e214b9f7fcd08bf0469967c3884`，checkpoint `ce65a58eda7216223ea9ac2eb0504f7f89c7dc4112a3bca05311748d19ed85c5`。全部140案例与原contract一致，83科学源码SHA不变；只用clean LIBERO-10训练，旧控制按固定协议复用，不计新seed，不混入旧v3正式表。

[真实评测启动/固定清单凭据](progress_readback/development_started_20261124T110647Z/observation.json) · [完整学习曲线](learning_review/CPU_7273788/learning_progress.md)。

## 2026-11-24T11:04:29.612324+00:00 全部独立审核和曲线完成，开发评测调度运行

CPU7273786、7273787、7273788均实际COMPLETED0:0，分别267/10/15秒。完整5000次同序更新、308训练episodes/4880窗口、分段checkpoint、完整FP32参数/AdamW/RNG及实际冷恢复均验明；83科学源码SHA不变。现有动作头和784-token保留，只改变辅助权重，不是从头训练完整action head。

实际训练相关8889GPU秒=2.46917GPU小时，包含资格1109秒、首段3665秒、CUDA失败105秒和末段4010秒；不冒充全项目费用或后续评测费用。训练原始点和全部固定验证点已生成曲线。0.01比0.001最终验证KL−1.502%、动作MAE+2.740%，这些不是控制成功率。

监督7278371已在真实前置完成后提交CPU7281203，现RUNNING。固定20clean+120已暴露Plus开发清单不变；截至本记录尚无新增闭环结果，不把调度运行当作rollout完成，也不启动额外训练或按中途结果选checkpoint。旧v3/v4和原低权重结果保留。

[实际审核/成本凭据](progress_readback/CPU_audits_completed_20261124T110429Z/observation.json) · [完整学习曲线](learning_review/CPU_7273788/learning_progress.md)。

## 2026-11-24T10:57:55.762696+00:00 固定5000更新与GPU保存恢复完成，独立CPU审核中

原GPU7273785实际COMPLETED0:0，最后分配4010秒；此前首段3665秒和CUDA初始化失败105秒须一并计费，不能只报最后一段。新增5000次保留更新已全部完成，308训练episodes、4880不同窗口。全局15000 checkpoint已保存91,007,425B，SHA `ce65a58eda7216223ea9ac2eb0504f7f89c7dc4112a3bca05311748d19ed85c5`。GPU内完整参数/AdamW/RNG和动作恢复通过，跨分配实际12501逐值验收通过。83科学源码SHA保持不变，教师/头/LR/数据/噪声/原生784-token与冻结终点未改。

固定验证142窗口/71episodes；辅助20窗口/10episodes。同预算0.001→0.01：actionFM0.003106715→0.003180603（+2.378%），MAE0.012054923→0.012385240（+2.740%），原始KL2.390258014→2.354348707（−1.502%）。辅助拟合变化不能直接作为控制收益。独立CPU7273786运行，7273787/7273788待依赖，监督7278371运行；终点尚未通过全部CPU审核，固定20clean+120旧Plus开发评测尚未运行。

新保存时程序已执行原持锁额度检查；此前只读Shared快照398,194,906,624B及含预留399,134,703,872B不冒充保存后的当前du。没有删除旧资产或重跑旧v3正式评测。

[实际终点与来源凭据](progress_readback/endpoint_gpu_completed_20261124T105755Z/observation.json)。

## 2026-11-24T09:56:07.261539+00:00 第二段真实冷恢复通过，原5000步实验继续运行

原GPU7273785在ICE/coc的H100节点compute-node实际RUNNING（Restarts2，4CPU/96G）。CUDA检查、C0暂存和模型加载均通过；已加载12500 checkpoint，实际更新12501的loss记录和完整参数/AdamW/RNG摘要与上一分配预存探针逐值一致。83项冻结科学源码SHA一致，没有从头训练、放宽容差或修改方法。

本次观测实际已写至全局12524，即本轮累计2524/5000保留更新；这不是5000完成。原CPU审核7273786–7273788仍等依赖，监督7278371运行；固定20 clean+120旧Plus开发评测尚未运行。已有低权重完整结果仍20/20 clean、65/120 OOD，对照66/120，不能据当前loss变化宣称新收益。

[真实冷恢复与Slurm凭据](progress_readback/cold_resume_20261124T095607Z/observation.json)。

## 2026-11-24T09:46:10.504359+00:00 真实完整头编码成本已CPU测量，未采纳格式或启动新训练

CPU7278803实际COMPLETED0:0/359秒。旧v6完整170,728,200可训练参数状态（动作及bridge167,287,560）原文件2,049,511,589B；普通gzip3为1,890,672,022B，字节平面重排+gzip3为1,730,066,740B。CPU解码后参数/dtype/shape/AdamW/RNG逻辑值哈希完全一致，原checkpoint文件SHA不变；这是RAM大小测量，0Shared新资产/0GPU/0新更新/0rollout。

新的编码不保留原archive字节布局，实际完整模型GPU冷恢复/下一步尚未验明。用已有Shared快照再加单份状态与其他512MB预留已400,436,973,364B，尚不含当前剩余资产和原子保存副本，因此没有据此启动完整头新训练或改当前格式。当前0.01分支仍2500已保存、原7273785在ICE/coc等待，新7278371监督运行；5000和新140评测未完成。

[实际完整头大小与容量边界](../checkpoint_codec_feasibility/full_action_head/README.md)。

## 2026-11-24T09:23:15.893021+00:00 同一主训练请求改用已授权ICE/coc，新监督器已运行

原GPU7273785仅在PENDING且核对UID/ece/本项目命令后从coe-gpu/coe-ice迁到ice-gpu/coc-ice；Slurm已接受，ID/Restarts2/4CPU/96G/实际01:22:00和2,500步checkpoint不变，0新GPU请求。该队列当时本用户无运行GPU，且有处于MIXED+PLANNED状态的H100空闲计数（CUDA可用性仍须在真实分配中检验）；不保证即刻获配，当前PENDING（Priority）。没有改其他项目作业或使用未授权QOS。

旧监督CPU7277917会将主请求自动迁回COE，已只替换本项目这一监督器：先归档、核验取消终态和锁释放，原监督代码加明确主请求豁免wrapper；新CPU7278371真实RUNNING。双份代码SHA与本地0Slurm调用scope检查保留；所有原六阶段ID、终态/依赖/额度重试逻辑保持。83科学源码及方法因素、原5000终点/140开发案例均未改。实际跨分配恢复和第2501更新仍待验收，新闭环成绩仍空。

[迁移与真实监督证据](ice_queue_preference_recovery/README.md)。

## 2026-11-24T09:12:44.734050+00:00 空间操作后实际部署输入核对通过

后续固定评测实际引用的4个fixture已用CPU重新读取，NPZ完整SHA、图像/腕部/proprio字节SHA及指令均匹配原canonical记录；140案例、manifest与protocol哈希未变。没有新GPU推理、策略更新或rollout，不能把本输入检查当作冷恢复/成功率验证。GPU7273785仍PENDING Priority，新监督7277917已实际RUNNING。

[实际consumer读回记录](../storage_preservation_20261123/initial_observation_preservation/consumer_fixture_readback.json)。

## 2026-11-24T09:07:35.738742+00:00 CUDA初始化失败已归档、同ID恢复；731MB保全已真实完成

原GPU7273785第二次分配在011-28节点CUDA初始化失败，105秒、退出1:0，尚未进入segments模块或加载模型，0新增更新；2,500步checkpoint及全部83源码保留。已成功requeue同一ID（Restarts2），排除该节点并保留历史010-25/013-3排除列表；原三个CPU审核依赖重新挂接。当前PENDING（Priority）、4CPU/96G，实际TimeLimit01:22:00处于原75–90分钟范围。跨分配第2501实际更新仍未验收，不能写5000完成。

旧监督CPU7274045因正确检测失败而退出，错误/源码/状态归档；相同代码的新CPU7277917已RUNNING。没有新GPU作业或从头训练，也没有改教师、权重、LR、数据、噪声、动作协议或容差。旧失败JSON是历史记录，当前状态以新监督器的实际Slurm及tail_status为准。

空间保全CPU7277756已COMPLETED0:0/324秒：71组旧初始观察重复数据的4,402原路径、全部SHA和UID/GID/mode/ACL/xattrs前后核验，4331重复inode改硬链接，0独有内容删除。真实Shared398,925,985,280→398,194,906,624B，节约731,078,656B；原每路径mtime归档，合并后共享规范mtime，不宣称全部元数据未变。只处理旧v100–350评测NPZ，正式/增强/当前资产与checkpoint均排除，训练数据划分未变。

[真实CUDA失败与恢复](cuda_initialization_recovery/README.md) · [空间保全完整证据](../storage_preservation_20261123/initial_observation_preservation/README.md) · [当前2500验证曲线](progress_readback/validation_12500/early_validation.png)。

## 2026-11-24T08:41:47.820373+00:00 教师背景诊断已存在：复用完成证据，未追加GPU

只读核对了旧v102的120个静态起点配对和v511的40个真实历史片段背景配对；7个原Slurm作业均COMPLETED0:0。教师并非严格背景不变：静态背景patch cosine中位外部0.7458/腕部0.6634；动态相对背景漂移较原生小，但时序方向保持较弱。已有证据不能证明策略失败因果，也不支持直接扩大未来动态监督或修改标准化。没有重新编码、训练、render或计分。

本轮固定0.01仍待原作业7273785第二次分配，2500已保存，CPU4资源override已记录；5000与新140评测未完成。继续同一实验，不追加重复教师诊断，83科学源码不变。[现有教师证据与全部来源SHA](teacher_existing_evidence/README.md)。

## 2026-11-24T08:33:45.249859+00:00 原第二段待运行请求适配4CPU碎片；数值冷恢复验收仍必需

原作业7273785（2500步已保存、Restarts1）仅在PENDING且核对用户/ece/本项目命令/目录后，CPU6→4、CPUsPerTask4、MinCPUsNode4；96G、H100一张、75–90分钟和合法QOS保持，未新增GPU请求或动其他项目。实际010-15节点当时余4CPU+1H100，增加可利用组合，不保证立刻获配。当前PENDING（Priority）。

模型/教师/层/损失/精度/LR/样本及噪声顺序/原5000终点与140案例不变，83份source SHA一致；Torch/OMP仍8线程。原SBATCH6CPU声明保留，实际override另记。旧4CPU评测固定chunk不等于训练普遍等价；新worker必须通过原有完整参数/AdamW/RNG、动作和第2501实际更新逐值验收，未通过不继续或放宽容差。无新增闭环成绩。

[准入、实时资源与实际更新证据](second_allocation_cpu_fragment/README.md)。

## 2026-11-24T08:21:05.793166+00:00 首2500更新已保存并原地恢复；第二次GPU分配等待中

候选累计2500保留更新（资格16+首段2484），全部步骤/样本/权重/有限loss和梯度核对通过；2485个不同窗口、308训练episodes、每任务250次更新。第2501步边界探针已丢弃，不额外计作保留训练。保存checkpoint90,714,997B，压缩SHA已独立重读核验；原地完整参数/AdamW/RNG及动作恢复一致。状态摘要`6f9c46b95ab51d90548a024094b63921683898999e64c6eef26675794121a0dc`。

同一原作业7273785首段实际3665秒，按计划自requeue，当前PENDING（Priority），Restarts1；没有新增GPU作业或重做前2500步。日志中的CANCELLED DUE TO JOB REQUEUE是计划中的allocation结束，不是模型失败。跨分配恢复及实际第2501更新还未验收，不能提前写完成。CPU7274045继续运行监督后续链。

2500步实际验证：对低权重同预算点，KL2.390943766→2.371138310（−0.828%），动作FM0.003083071→0.003121727（+1.254%），MAE0.012088669→0.012273391（+1.528%）。辅助20窗口/10episodes均改善；动作MAE按71episodes均值21改善、50变差。辅助目标改善未转化为已证控制收益，新权重仍无rollout。继续固定5000终点和140开发案例，不改教师/头/LR/权重或挑中途checkpoint。

保存前真实Shared398,835,269,120B、自己的181,486,592B；含剩余本轮700MB和其他512MB预留的预计399,865,782,528B<400GB。此为保存前观测，不假称当前du；旧文件未删除，保存时强制复查cap。

[完整2500验证与原始拆分](progress_readback/validation_12500/findings.md) · [当前验证曲线](progress_readback/validation_12500/early_validation.png) · [实际保存与恢复凭据](progress_readback/first2500_saved.json)。

## 2026-11-24T07:47:28.230759+00:00 新增1000步验证已实际完成：KL改善、动作误差略升

固定0.01实验已完成预定第11000步离线验证。对同样新增1000步的0.001分支：KL2.392589545→2.382377601（−0.427%）；动作FM0.003059392→0.003077681（+0.598%），动作MAE0.012047942→0.012110931（+0.523%）。所有20个辅助验证窗口/10episodes的KL均降低；动作MAE按episode均值26改善、45变差。不能把辅助loss降低当作控制收益，也不把本小幅动作误差变化直接当闭环成功率。

前1000次训练更新按冻结顺序/权重及有限值全部核对，访问全部308个训练episodes、1000个不同窗口，每任务100次更新；不是1000个独立示范。动作验证142窗口/71episodes与训练独立，教师KL仅20窗口/10episodes。当前GPU7273785继续RUNNING；新权重尚无rollout，继续固定5000终点和原140开发评测，不中途改因素或选有利checkpoint。旧v3正式结果不动。

[真实中途指标与逐窗口/episode配对](progress_readback/validation_11000/findings.md) · [已测验证点图](progress_readback/validation_11000/early_validation.png) · [完整随机头旧结果补充](full_head_history/README.md)。

## 2026-11-24T07:38:47.449156+00:00 随机动作头历史补充核验完成，当前训练不变

旧v6确实训练过完整随机初始化动作模块及多层bridge，动作侧167,287,560参数，另video LoRA3,440,640；原生DiT内核151,922,176只是动作模块的一部分。无对齐基线完成过5000更新，在原四任务clean开发集0/4；当时5k完整OOD未运行。后来v111/v112的654万参数/20k/18-20clean是另一条路线。准确未完成项是“尚无控制充分的完整随机头配对对齐研究”，不能误写成“从未训练完整头”。

本次CPU7275133只读核验实际2.0495GB checkpoint完整SHA/参数表/optimizer与RNG及原Slurm/metadata，COMPLETED0:0/12秒。初次只读统计断言失败7275086已归档，未影响训练；旧文件/协议不改。当前固定0.01训练7273785真实RUNNING，已超过750新增更新，尚无新闭环结果；83科学source hash不变。

[三条路线及完整证据](full_head_history/README.md)。

## 2026-11-24T07:24:06.064919+00:00 前114次保留更新：有限值及固定顺序通过

实际GPU7273785 RUNNING，累计候选新增114更新；首16来自已验收资格，主段已写98条。全部已记录loss/梯度范数有限、step/key/weight与冻结顺序相符；不是完整5000或收敛证明。已记录主更新平均1.269秒/步，首2500段剩余纯更新计算估计约3027秒，不含后续验证、保存/恢复、排队和I/O变化。相对90分钟实际分配，目前无需改变资源请求。无新权重rollout，不据此宣称控制改善。

[逐值检查与受限耗时估计](progress_readback/prefix_10114.json)。

## 2026-11-24T07:23:11.326625+00:00 训练已开始；完整共同起点验证逐值一致

实际GPU7273785 RUNNING。读取其已产生日志，已见第10045步（候选保留45次新增更新），不是5000完成。恢复后的142窗口/71独立validation episodes整份JSON与上一轮相同共同起点逐值一致，文件SHA也一致；其中对齐KL仅20窗口/10episodes。记录的候选更新按冻结样本/噪声schedule前缀核对通过。没有新增GPU计算或闭环结果，不以早期loss变化声称收益。

[完整起点和实际日志前缀核对](progress_readback/initial_clean_validation_exact.json)。

## 2026-11-24T07:18:20.477175+00:00 0.01分支通过GPU与独立CPU资格；5000步训练已真实获配

GPU7273783已COMPLETED0:0（1109秒），独立CPU7273784已COMPLETED0:0（13秒）。两个分支各16次保留更新、完整参数/AdamW/RNG冷恢复、恢复后动作和下一步逐值一致、无新增对齐的原生前17步一致均已验明。教师未进入执行策略。

原定训练7273785已在H100节点compute-node真实RUNNING，6CPU/96G/coe-gpu+coe-ice；之前运行分钟上限排队是历史状态。保留同一原请求，没有重复提交或修改其他项目作业。当前处于加载/初始验证，不能称5000更新已完成。新权重暂无rollout；旧0.001完整结果仍clean20/20、OOD65/120，对匹配66/120没有可信收益。[资格与实际分配凭据](submission_recovery/qualification_passed_main_running.json)。

# 2026-11-24T07:13:09.508649+00:00 Actual status

- Previous weight0.001: all5000 retained updates, all140 evaluation and report completed. Clean20/20, OOD65/120; matched66/120, common72/120; no credible benefit.
- CPU prepare7270289 and standalone real admission7273886 completed. Admission allocated398,653,782,528B; own700MB+other512MB projected399,865,782,528B<400GB.
- Original launch7270413 failed at CPU QOSMaxSubmitJobPerUserLimit after six jobs accepted. Original error/source/ledger archived. No model rerun.
- Existing GPU qualification7273783 RUNNING on coe-gpu H100. Both native and candidate have logged16 updates; complete cold restore/17-update-prefix GPU and independent CPU7273784 audits still pending.
- Existing main GPU7273785 PENDING dependency, not completed5000 updates. CPU audits7273786/87 and curves7273788 PENDING. No new-weight rollout.
- Recovery CPU7274045 RUNNING: preserves all six accepted IDs, legal quota-aware retry only for missing later development/report submissions. Mocked local retry/scope tests passed; zero real GPU submissions by tests.
- Commonv184 weights/fullAdamW, original native784+actionDiT retained; only fixed loss weight changes0.001→0.01. No augmentation/Plus training. All old assets kept.

[Previous complete report](../native_kv_alignment_followup/results_review/CPU_7266430/findings.md) · [Recovery evidence](submission_recovery/README.md).

# 2026-11-24T06:11:51.193550+00:00 Actual status

- Weight0.01 still has0GPU submissions,0Cosmos updates,0rollouts. CPU7270413 waits original full140 report7266430.
- Original lower-weight model: clean20/20; fixed first100OOD62/100 vs matched64/100/common69/100; remaining20.
- Last original7272894 actuallyRUNNING; existing allocation retained.
- Whole-team400GB admission remains mandatory before any new GPU submission. Old results retained.

[Actual100case evidence](../native_kv_alignment_followup/development/partial_reviews/first100/findings.md) · [Frozen coefficient-only plan](README.md).
