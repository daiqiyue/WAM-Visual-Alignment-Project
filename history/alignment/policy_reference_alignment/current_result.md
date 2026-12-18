## 2026-11-24T21:29:13.898227+00:00 首20个配对OOD均16/20、逐例相同；clean均20/20，新均值读出GPU已提交

两组固定5k和完整恢复/审核已完成。本轮累计100/280条有效rollout：匹配参考对照clean20/20、OOD前40为26/40；参考+V-JEPA2当前K/V对齐clean20/20、OOD前20为16/20。相同前20个OOD对照也是16/20，0赢0输、逐例结果相同；不能拿不同前缀直接比较或声称已有额外鲁棒性收益。原调度7291936/7292440继续，现GPU7293114/7293375运行；固定140/组与原报告/上下文依赖保持，不重跑真实失败或据中途结果改训练。已终态本研究GPU分配合计24342秒/6.761667GPUh，排除未完成分配和旧复用研究。

独立新增clean均值可学性检验已锁定并实际提交GPU7293657、afterok CPU7293658：冻结共同v18410k/现有教师，从924训练窗/308episodes和原142验证窗/71episodes提取后四实际reader的当前两视角K/V均值。仅小型统计量，不存全层空间hidden states。训练episode五折选ridge，与任务均值/任务内乱配教师比较；验证不选参数，0策略更新/新增rollout/Plus输入。CPU独立primal-dual数学检查已完成；GPU提交尚非执行完成，真结果unavailable。它检验当前关系loss直接忽略的均值分量能否泛化预测，不把不辨识性说成OOD根因，也不自动开始新策略训练。

准入真实Shared397879726080B，保留旧配对剩余reservation、新500MB与其他512MB后399316999424B<400GB；每次写入仍持锁复查，旧资产不删。模型/教师与数据已存在，不重复下载、不覆盖环境/旧checkpoint或正式结果。主训练和主评测源码锁保持。

[逐案例配对与费用](progress_readback/development_20261124T212711Z/findings.md) · [新检验、判据和真实执行](../absolute_kv_teacher_feasibility/README.md)。

## 2026-11-24T21:12:50.096116+00:00 两组clean均20/20；对照OOD前40为26/40，固定评测继续

两组已完成各5000新增更新及完整保存/恢复/独立审核。对齐GPU7292531实际COMPLETED0:0/927秒，严格reset、恢复、IPC和动作/counter/RNG计量资格全通过；20条clean逐案例独立审核，20/20成功。匹配参考对照也20/20。对照GPU7292584实际COMPLETED0:0/1182秒，第二批20 OOD审核10成功，累计OOD26/40（光照13/16、背景7/12、传感器6/12）。两组累计80/280有效评测；这是固定已暴露开发前缀，不能叫完整/未见LIBERO-Plus或直接跨不同前缀比较。

对齐首批OOD GPU7292870实际RUNNING；对照下批7293114实际PENDING/Priority；调度7291936/7292440运行，原报告7287569和上下文7290312等待原固定依赖。旧真实520-step失败保留，不重复、不加步数或据中途成绩改教师/头/权重/案例。资格、两组主训练全部allocation、已终态评测/失败及129秒诊断合计23506 GPU秒（6.529444 GPUh）；运行/排队费用尚未计作终态费用，旧复用控制、此前primitive和旧完整头codec排除。

CPU只读补充完成：全部10000条原始JSON与CSV逐值相同。后半程reference MSE均值对照3.185e-5、对齐8.498e-5；两组只有相同4个更新的clip前norm>1，不支持普遍clipping解释。reference是训练噪声条件下有效坐标flow velocity，标量占比不是梯度/AdamW比例，更不是执行动作漂移；reference验证损失未测，保持unavailable。本轮308训练episodes全覆盖，但只用82651个可用当前帧位置中的4880个（5.904%），不是模型历史总曝光；尾部mask原规则保留。没有validation进入训练、没有新增GPU前向/训练/Shared写入，也不据此自动扩步。

只读进度脚本遇到新排队GPU的空AllocTRES时曾错误assert，旧失败源码/sacct保留；现已明确按0已分配GPU/0秒处理并成功复算80案例。此修复仅影响观察器，不影响模型、评分或队列。两组各103训练来源、两份评测13来源、报告/计量锁均重新核对通过。

[80案例原始表与真实费用](progress_readback/development_20261124T211201Z/findings.md) · [参考约束与数据覆盖CPU分析](anchor_objective_readback/CPU_20261124T210142Z/findings.md) · [完整学习曲线](training_report/CPU_7291472/findings.md)。

### 对齐恢复已实际进入评分

GPU7292531已通过原canonical reset、严格模型恢复、IPC物理动作逐值相同、计量fixture的动作/counter/RNG逐值相同检查，并实际进入clean scoring。尚未完成整个分片，不加入已审核成功率。证据：`recovery_render_7292023/GPU_7292531_scoring_admission.json`。后续固定案例与终点不变。

### 2026-11-24 对齐恢复的新实际证据

GPU7292531在01010节点已完成原4/4 canonical RGB/proprio/物理状态/指令精确检查。此时仍在模型加载/后续验收阶段，0新增已审核评分；不能把reset通过写成clean成功率。原始证据与SHA见 `recovery_render_7292023/GPU_7292531_reset_verified.json`。没有放宽阈值，RGB根因仍未确定。

## 2026-11-24T20:53:16.017315+00:00 两组训练完成；对照clean20/20、OOD前20为16/20，对齐恢复评测中

两组独立5000新增更新和完整保存/冷恢复已完成并独立审核；固定原生784-token接口、现有action DiT、共同v18410k及完整AdamW、同样本/噪声顺序。v184有既有clean腕部定位监督，不能叫原发布C0或从头训练action head。推理移除teacher/reference，训练只clean LIBERO-10，未加增强或Plus训练。

终点对齐组相对同样带参考的对照：验证KV KL低1.2130%，动作MAE高1.1593%、FM高1.8926%；这不是OOD收益。资格+主训练全部5个真实分配含requeue共18091 GPU秒。学习曲线、10000原始训练行和10个验证点已保存。

新增已审核40/280条：对照clean20/20，固定OOD前20为16/20（光照8/8、背景6/8、传感器2/4）。只是开发前缀，类别/任务覆盖尚不完整；对齐组当前无有效评分，不能做两组控制结论。对照GPU7292193已完成且原reset/IPC/计量与逐案例检查通过；后续7292584运行，调度7291936运行。对齐GPU7292531在先前通过同协议的01010 H100/COE上运行，调度7292440运行，未完成结果unavailable。

零策略基础设施失败7291500/7291543/7292023共1302 GPU秒保留：两次严格RGB reset失败、一次大写模型标签被旧小写锁接口拒绝。锁问题CPU复现并以仅锁命名空间alias恢复，科学代码/模型标签不变。RGB根因未知；129秒独立诊断在另一获配GPU完成8/8精确reset，不能据设备关联认定硬件故障。没有放宽检查、重跑真实520-step失败、覆盖旧结果或新增训练。主报告原7287569依赖已修为7291936/7292440，后续7290312不变，全部模型/评测/报告来源锁重新核对通过。

[真实进度与逐案例](progress_readback/development_20261124T205153Z/findings.md) · [完整学习/成本](training_report/CPU_7291472/findings.md) · [验证曲线](training_report/CPU_7291472/validation_losses.png) · [故障、最小复现与恢复](recovery_render_7292023/README.md)。

## 2026-11-24T20:04:04.310213+00:00 两组完整5k训练/恢复/独立审核完成，首批开发评测已提交

原7287300/7287301真实COMPLETED0:0，分别两次allocation4132+4821秒、4120+4110秒；最终CPU7287407/7287408 COMPLETED71/57秒。各5000个保留动作更新、4834次有效video FM、308训练episodes/4880不同RGB窗、每任务500次、0验证episodes进入训练。两组所有6份16/2500/5000状态仍保留完整FP32参数及AdamW/RNG，冷12501和实际物理动作恢复通过；不是只出现5000行日志。

终点对照动作FM/归一化六维MAE/验证KV KL=0.003073196/0.0120620907/2.39288604；对齐组=0.00313136034/0.0122019262/2.36386061。对齐组KL低1.2130%，MAE高1.1593%、FM高1.8926%。辅助目标仍有验证进展，不能称已平台或由loss推断控制收益。CPU7291472实际COMPLETED9秒，全部10000原始行、10验证点及5个实际GPU allocations独立核实；本轮资格+两组主训练18091GPU秒=5.025278GPUh，包含加载/验证/保存/丢弃探针，不含旧复用组、此前reference primitive、新开发评测或旧head codec资格。未按曲线改终点或选checkpoint。

开发调度7287410/7287411运行，首片clean20 GPU7291500/7291543已提交，当前尚无新增有效rollout或成功率。每组仍固定20 clean+120已暴露LIBERO10/Long Plus视觉开发案例，主报告7287569及共同起点上下文7290312原依赖保持。未运行结果保持unavailable，不混入v3正式表格，不重跑旧真实失败。两组共同从已有clean腕部定位监督的v18410k开始，不叫原始发布C0或新action head从头训练。

独立旧完整头codec资格：CPU7290758 COMPLETED124秒，GPU7290775在合格H10001218实际COMPLETED630秒。170728200个FP32可训练参数的旧v6完整状态，1,730,066,740B字节平面gzip在全新runtime冷恢复后，全部参数/AdamW/RNG的实际5001更新及更新前后8×7物理动作逐值相同。两次探针均恢复丢弃，0保留更新/新模型/rollout/Shared资产，原2.049GB文件SHA不变。仅证明这份旧完整头的格式和一个窗口；未采用新格式于当前实验，未新增完整头正式训练。内测GPU allocated峰约8.71GB只属此单窗口，不能直接与其他Slurm采样峰比较。

只读CPU7290934 COMPLETED723秒，新增4KiB–1MiB范围169691 inode/39.247GB完整SHA、0错误，2402个字节相同组的未核权限/写者上界888180224B；0合并/回收，不当容量信用。先前实际释放1.0216GB仍有效；最新dispatch实际容量见快照，保持400GB硬上限。另CPU7291376 COMPLETED12秒，真实当前关系loss对合成每视角均值/正尺度/通道旋转不敏感，而普通attention可改变。是损失可辨识范围的数值证明，不是实际策略干预或OOD根因，动作/reference及共享参数仍能间接约束这些方向。当前训练源码103/组与主报告锁保持不变。

入口：training_report/LATEST.json、evaluations/*/development/dispatch.json、loss_invariance/LATEST.json。目标OOD接近clean尚未达成。

## 2026-11-24T19:03:52.541687+00:00 实际释放1.0216GB、379原路径校验通过；两组5k继续运行

原GPU7287300/7287301均仍RUNNING，最新持久新更新3700/5000与3450/5000。两组冷恢复12501已通过；本轮新增有效rollout0，成功率unavailable。第二段更新中位1.432/1.396秒，已读取前缀所有loss/gradient norm有限；不是5000完成。固定主审计→各140开发案例→主报告的原依赖不变，未扩步或修改教师/头/损失。

新增CPU7290311实际COMPLETED2秒，完整140例checkpoint SHA、protocol、任务/扰动字段核对：共同v18410k为clean20/20、Plus72/120；旧无辅助15k为20/20、66/120；旧KV.01为19/20、65/120。共同10k仅作不同续训预算的描述参照；主因果比较仍是新同样带参考的两组。独立上下文报告7290312已依赖原主报告7287569，预先锁定全部案例和来源，不改主报告源码，不额外跑rollout。不能将恢复续训丢失的分数当作新的encoder alignment收益。

CPU7290446实际COMPLETED379秒，独立审核7290528 COMPLETED8秒：9组历史冻结源码/metadata的379个路径SHA、size/UID/GID/mode/ACL/xattrs全部保留，370个重复inode原子合并，原元数据及回滚日志保留。Shared实际398690150400→397668582400B，实测净降与释放重复inode blocks均1021568000B；0唯一内容删除、0 checkpoint/主评测改变。合并后的快照共享inode及canonical mtime，原身份和mtime在manifest中保留，后续独立编辑须先复制。两组各103训练来源及主报告锁全部不变。此前0秒CPU7290434因准备阶段网络不可达、计划未生成而在任何Shared修改前失败；修正后同源重交，旧日志未删。

入口：initialization_context/HISTORICAL.json、asset_catalog/PRESERVATION_AUDITED.json。目标OOD接近clean尚未达成。

## 2026-11-24T18:42:37.361200+00:00 两组中点保存与真实跨节点冷恢复通过，5000步仍运行

原作业7287300/7287301均在第二个H100 allocation实际RUNNING；当前已持久记录的新更新分别2850/5000和2550/5000（含资格16步）。两组12500完整FP32/AdamW/RNG已保存，跨节点恢复后实际12501与保存前探测的完整状态、loss逐值相同。首次allocation耗时4132/4120秒均保留计费记录；未因观察超时重启，其他项目作业未改。

固定2500步CPU7290220实际COMPLETED10秒，读取全部5000条真实更新和8个验证点，独立SHA/来源核对通过，图已查看。对照动作FM/MAE/KV KL=0.00307049072/0.0120542511/2.39258821；对齐组=0.00311324193/0.0121718598/2.37579638。相对对照KL−0.7018%，动作MAE+0.9757%、FM+1.3923%；当前仅表示目标学习，不能说明控制收益、平台或收敛。保留固定5000终点，训练源码两组各103项及主报告锁均未变。

两组最终审计7287407/7287408→开发调度7287410/7287411→主报告7287569的afterok依赖完整。新增有效rollout仍0，成功率unavailable；每组预锁20 clean+120已暴露Long/10 Plus视觉开发子集，不能叫完整或未见正式测试。共同v18410k包含既有clean腕部定位监督，现有784-token动作专家保留，并非发布原始C0或从头训练动作头；对照衡量新增阶段的增量。未据中点改权重/步数/案例。

[中点报告](alignment/policy_reference_alignment/learning_midpoint/CPU_7290220/findings.md) · [验证曲线](alignment/policy_reference_alignment/learning_midpoint/CPU_7290220/validation_losses.png) · [实际状态快照](alignment/policy_reference_alignment/progress_readback/20261124T184237Z/summary.json)。

# 当前执行状态（新配对实验）

真实 GPU 验收7287194已COMPLETED0:0/908秒，独立CPU审计7287295已COMPLETED0:0/39秒。不是只准备脚本。

已完成：原生与零参考权重17次更新后的全部参数、AdamW、RNG、loss逐值相同；固定10个clean训练窗口的参考loss对video LoRA/bridge梯度非零、reference无梯度；两组独立16次保留更新、完整FP32参数及AdamW/RNG保存/冷恢复、下一实际更新和物理动作一致；移除参考不改变推理。两个checkpoint分别90,749,115B与90,745,743B，全部336张量/8,160,256参数FP32，完整优化器保留。

reference_control与reference_and_KV共同从v184 global10000权重/完整AdamW起步，固定C0参考系数均1，当前V-JEPA2 K/V对齐系数分别0和0.01。保留原生784 tokens、现有动作DiT/8 readers、原动作和视频损失、学习率、5000窗口/噪声顺序。不加视觉增强、Plus训练或动作创新量权重。不是完整action head从头训练。发布C0曾见过libero_all。

下一阶段已提交且依赖已释放：7287300和7287301，两组各5000个保留更新（包含资格16步），在授权COE/coe-ice排队；当前还未完成主训练。保留12500完整状态，跨allocation冷恢复并核对12501实际更新，然后固定15000终点。没有新OOD成功率。

各自完整训练后CPU审计7287407/7287408，再由7287410/7287411执行预锁20 clean+120旧LIBERO10/Long Plus视觉开发案例，每组140，共280条。光照/背景纹理/传感器噪声各40。相同案例/初始化/RNG规则，真实step-limit失败不为改善分数重跑。GPU执行不带教师和reference。两个评测资产预算各128MB，共256MB。报告7287569依赖两组全部开发结果完成；将生成真实原始loss/验证曲线、配对案例表以及复用旧匹配native和旧KV端点的2×2比较。未使用v3 final选择参数或checkpoint，旧正式结果不覆盖、不混入新表。

CPU7287189完成387秒的源码/容量准入。Shared起点398327228928B，本轮总资产预留1GB及其他512MB后399839228928B<400GB。每次保存仍持全局锁实测du核验，旧资产不删除。队列观察器7287529在COE用户50作业上限自然空出到49时，将仅本轮两主作业原ID迁移成功，已完成123秒；其他项目未变更。mix-经核实是MIXED+PLANNED，不是drain。

入口：CONFIG_LOCK.json、qualification_readback.json、qualification_verified.json、development_contract.json、execution_submissions.json、evaluation_submissions.json。状态以Slurm和持久完成记录为准，排队和运行不算完成。

## 主训练已获得实际资源

7287300于11:42:20 EST在H1000128/COE启动；7287301随后于约11:46在H10001123/COE启动，两者均为原作业，未因观察超时重启或更改科学配置。当前在恢复/初始固定验证阶段，尚无5000步完成或新rollout成绩。7287300的C0暂存实测141.67秒，属于实际I/O准备成本；正常前进，不作为GPU故障。COE曾报告MaxGRESRunMinsPerUser，实查coe-ice/coc-ice均1920 GPU分钟上限；资源自然释放后作业正常获得分配。一次准备将原等待作业换队列的操作先检查到它已RUNNING，因此没有发生任何变更。

补充CPU检查：7287919 COMPLETED11秒，对共同/原生16步/新两组16步的全部336个FP32参数读取确认，参考约束与K/V对齐均影响实际注册video LoRA、bridge、action Q/V LoRA。7288043 COMPLETED5秒进一步确认旧原生16步与本轮原生回归16步的参数/AdamW/RNG完整摘要完全相同，支持该早期比较。原始参数轨迹差不是BF16表示、采样动作或OOD收益；不据此改固定配置、步数或案例。报告在pilot_effect/CPU_7287919/findings.md。

## 实际保留更新（2026-11-24 16:53:54 UTC）

两组均已进入真正的主训练更新：reference_control达到global10112，即112/5000个新保留更新；reference_and_KV达到global10070，即70/5000（均含资格16）。当前主训练实际更新均约1.40秒/步，尚未到12500保存边界或15000终点。两个初始10000的完整142窗口JSON均与上一轮相同C0结果逐项完全一致；10016的完整142窗口验证也已保存。没有新闭环或OOD成绩，不能据此声称鲁棒性改善。实际逐更新记录、来源及吞吐见progress_readback/20261124T165354Z/summary.json。

## 第1000步实际离线结果

CPU7288544实际COMPLETED466秒（含等候验证），独立核实全部2000条原始更新和六个验证点，图表已查看。两组各1000个不同窗口、全部308个训练episodes，early/middle/late=337/329/334，0验证episodes用于训练；视频FM均实际更新971次，其余29个尾部窗口按原future_valid规则跳过，两组完全相同。

匹配参考对照：动作FM0.00306552156、连续动作MAE0.0120388301、当前KV KL2.39358051；参考+KV：0.00308927119/0.0120720281/2.38426539。KV相对下降0.3892%，动作MAE高0.2758%、FM高0.7747%；动作差的71-episode描述区间包含0。K/V在10-episode持出目标上有学习信号，不能据此声称控制收益、平台化或收敛。训练继续到固定5000，没有新闭环/OOD成绩。原始点、CSV与图在learning_prefix/CPU_7288544/，主报告learning_prefix/CPU_7288544/findings.md。

共同起点来源已补清：v18410k本来包含clean腕部物体定位辅助训练，实查旧5000更新日志中1250个辅助槽，179训练episodes、六任务，readout只监督、不进入执行策略。四格比较都继承该历史，本轮对照标成继续训练对照；只检验新增KV/参考的增量，不将此前收益归给本轮。baseline_lineage/findings.md保存来源副本/SHA，旧结果未改。

## 后续计量状态

推理仍沿用原同步neural chunk延迟policy_timing.json。新增inference_metrics.py将在已排定评测分片评分前，以相同clean fixture两次前向实测动作/counter/RNG不变，再按trial记录policy进程PyTorch allocated/reserved峰值；没有增加评分案例。代码与状态在INFERENCE_METRICS_LOCK.json，目前尚未GPU验收，不算测量已完成。训练worker及其103源SHA全部保持；已经运行的训练没有新增峰值探针，训练peak保持unavailable。独立EGL renderer与非PyTorch分配不包含在该推理峰值中。

## 实际资源计量补充

Slurm当前JobAcctGather/cgroup每30秒采样，sstat已实际报告两个batch step的gres/gpumem最大值均为23062M。原始TRES单位与完整输出保留在resource_readback/20261124T174750Z，范围包括加载、验证、训练整个allocation；不能替代未测得的PyTorch训练瞬时峰或称为仅训练steady-state峰。无需插入/修改训练进程。新asset_catalog CPU7289184仅做本项目旧资产metadata索引，当前实验目录排除，未合并/删除文件，也没有任何可用容量信用。
