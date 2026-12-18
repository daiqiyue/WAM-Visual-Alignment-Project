# Cosmos visual alignment v3 — executed evidence

更新时间：2026-10-27T22:51:24.944740+00:00。本报告区分正确性、表示学习和闭环效果；运行中结果不会计为完成。旧v1/v2报告、checkpoint和失败日志保留。

## A. 原接口与实现正确性

current-only 是“仅当前RGB条件”，原接口本来就有未来位置。latent 为[1,16,2,28,56]，patch后784tokens=392当前+392未来，外部/手腕左右拼接；未来位置从独立高斯噪声开始。动作DiT读取zero-based post-block17全部tokens，无额外memory mask。proprio保持sin/cos8→16，动作8步、7实际/8填充维、原min/max与gripper阈值、8步replan均保留。

v2确有归一化/timestep精度偏离：先BF16再像素归一化，以及提前BF16时间值。v3恢复native float32顺序；三个seed17/81/319同H200比较hidden/action的max/RMS误差全部为0，未放宽容差或strict加载。发布C0见过libero_all；本轮训练只用LIBERO-10。共同接口变化不会归因于alignment。证据：representation_path_audit.md、alignment/v3/outputs/interface_audit。

S-VAM同初始噪声的一步隐藏特征/完整20步视频严格匹配；完整采样另修正native外层CUDA autocast范围，初始有偏差的全部30案例/目标一并归档并统一重生成。当前DINOv2/DA3参考在线运行；冻结视频与decoder，训练融合和动作LoRA。decoder是已声明的Cosmos改编（非官方架构逐层复刻），新增无仿射输入LayerNorm同时用于蒸馏和同结构无蒸馏对照。

Robust-WAM八个queries按未来时间/相机排序，对应RGB2/4/6/8及动作PE1/1/3/3/5/5/7/7；原动作PE未移动。真实未来DINOv3 CLS仅入loss，执行保留queries、去掉教师/head。同queries无对齐对照用于区分结构效应。AGRA在动作实际读取的同一前向post-block8对齐，post-block17供动作读取；RGB0/2是各压缩组首帧，未来组是有意的预测监督。两视角、448教师输入/32→14网格与token栅格顺序有独立坐标测试。小视频LoRA接收action/video/alignment梯度，projector不是唯一更新模块。

所有七设置完成4窗口128次动作更新、无未来输入、非零相关梯度/实际参数变化、精确动作及下一更新恢复；S-VAM另做动作语义/几何分支消融。补充分模块梯度初次诊断误用了eval模式而失败，日志保留，已按真实训练模式重跑。clean/Plus共8条接口smoke逐trial和chunk核验counter/cache/RNG，均4/4；该小smoke不代替开发/最终评测。

AGRA初始weighted alignment/video-action梯度比约0.185（lambda0.1），降低到0.01为0.0185，方向cos约-0.041。四窗口两权重验证差仅5e-8，均过拟合，保留原0.1；训练中继续记录500/2500梯度，不假定强度一直不变。详细映射：METHOD_MAPPING_v3.md。

## B. 表示学习与数据覆盖

全部379条合格episodes、1137个文件、101469帧已核验；308训练/71验证沿用旧完整episode划分，旧验证未混入训练。七个完整5000步pilot均实际覆盖308episodes/4861不同窗口，每任务500更新；表中为已保存的真实覆盖。每条episode解码时核验两视频与动作长度，尾部action/future监督有mask。

| 设置 | 实际动作更新 | 实际episodes | 实际窗口 | 状态 |
| --- | --- | --- | --- | --- |
| continued_baseline | 5000 | 308 | 4861 | completed |
| frozen_video_baseline | 5000 | 308 | 4861 | completed |
| svam_cosmos | 5000 | 308 | 4861 | completed |
| svam_structure_control | 5000 | 308 | 4861 | completed |
| robustwam_cosmos | 5000 | 308 | 4861 | completed |
| agra_cosmos | 5000 | 308 | 4861 | completed |
| robustwam_query_control | 5000 | 308 | 4861 | completed |

独立动作validation为71episodes×2固定窗口=142；每任务/episode/window覆盖及更新成本另见coverage_per_task_v3.csv、training_costs_v3.csv。每窗口native4次噪声重复不会被当成4个独立示范。中间stage只表示1000/2500累计更新，5000之前不算全pilot完成。

S-VAM目标：预先锁定30个10任务×早中晚诊断，随后扩到300训练片段/271训练episodes及30验证片段/10旧验证episodes。330条均保留，一层一步的冻结C0特征有完整条件/噪声/预处理hash；未缓存全数据多层或变化主干。18/300训练片段出现有限近黑帧，验证0/30，未据此挑选/剔除；接触/手腕细节仍有不确定性。无动作条件的生成偏离唯一示范不自动等于物理错误；原生5帧offset0/2/4/6/8仅是短窗口。

锁定8000步decoder在独立生成验证上的未来语义/几何MSE为0.24148/0.43979，重复当前教师为0.34576/0.70103；cos为0.8262/0.9022。置零未来视频tokens误差0.29863/0.52352，打乱视频案例0.32969/0.53043，去当前参考0.48643/0.70104。支持学习目标和输入依赖，不能替代闭环收益。完整曲线、锁定hash和干预见outputs/distillation/seed0与evidence/decoupler_heldout_interventions.json。

Robust-WAM/AGRA阶段教师指标保留在各validation_*.json；应与重复当前教师比较，不能只看相似度比随机初始化高。S-VAM动作融合、视频LoRA/queries的训练后消融与生成质量将按实际完成状态保存在outputs/post_training。

## C. 闭环开发与最终测试

旧正式Plus30例已转exposed development；本轮锁定每候选10clean+10Plus，至多两个非零checkpoint（独立action验证最优及5000）。选择规则在任何训练后闭环成绩前锁定。新的final协议在训练前锁定89未用Plus配置、50新clean初始化和10旧配对参考；最终成绩仅在22个模型/参考均完成全部149例后汇总，未运行成绩不填补。这是Long对应的固定子集，不是完整LIBERO-Plus。

| 设置/运行 | checkpoint | clean | Plus | 评测状态 |
| --- | --- | --- | --- | --- |
| agra_cosmos/step500 | 500 | 10/10 | 5/10 | completed |
| agra_cosmos/step5000 | 5000 | 10/10 | 7/10 | completed |
| continued_baseline/C0 |  | 0/0 | 0/0 | infrastructure_incomplete_cancelled |
| continued_baseline/step5000 | 5000 | 9/10 | 5/10 | completed |
| frozen_video_baseline/C0_reference | 0 | 10/10 | 5/10 | completed |
| frozen_video_baseline/C0_v2_interface_smoke |  | 2/2 | 2/2 | completed |
| frozen_video_baseline/C0_v3_reset_smoke |  | 2/2 | 2/2 | completed |
| frozen_video_baseline/frozen500 | 500 | 10/10 | 6/10 | completed |
| frozen_video_baseline/frozen5000 | 5000 | 10/10 | 7/10 | completed |
| robustwam_cosmos/step5000 | 5000 | 10/10 | 5/10 | completed |
| robustwam_query_control/step5000 | 5000 | 10/10 | 5/10 | completed |
| svam_cosmos/step500 |  | 0/0 | 0/0 | infrastructure_incomplete_cancelled |
| svam_cosmos/step5000 | 5000 | 10/10 | 6/10 | completed |
| svam_cosmos/step500_retry_throughput | 500 | 9/10 | 5/10 | completed |
| svam_structure_control/step500 | 500 | 10/10 | 5/10 | completed |
| svam_structure_control/step5000 | 5000 | 10/10 | 6/10 | completed |

未完成的候选不能当完整评测，基础设施错误不计作策略失败，真实step-limit保留为失败。一次带零视频LoRA的C0参考在H200异常慢，0完整episode时停止并保留记录；另H100同卡三次证实移除零视频LoRA包装的物理动作差0，0.244对0.217秒/块。替代参考是冻结C0。原异常硬件/库原因未知，没有据其结果选择策略。

已完成的单seed选择均为5000步：继续基线9/10 clean、5/10 Plus；冻结基线10/10、7/10；S-VAM与同结构对照各10/10、6/10，逐案例成功/失败也相同；Robust与同query对照各10/10、5/10，逐案例也相同；AGRA10/10、7/10。AGRA比继续基线多两个OOD成功，但与冻结基线持平；不能归因于未来对齐的单一机制。单seed、小暴露开发子集尚不能宣称可信OOD收益。配对task条件bootstrap区间见development_paired_differences_v3.csv；零discordance的退化bootstrap区间留空，不把0–0当等效性证明。语义失败审阅固定同案例0/4/8，未人工审阅标pending；自动timeout与wrong-object/grasp等语义标签分开。

Robust执行采样后的辅助预测头未来CLS cosine0.69293，重复当前教师0.90780；预测头跨相机cosine0.97477，对应真实教师0.31339，打乱未来时间标签仅变为0.69287。此处衡量辅助预测头，原始query状态的全部信息未由该指标覆盖。新增两臂诊断固定同四个训练窗口、20独立验证窗口及冻结C0特征，仅将queries/head学习率1e-5→1e-4。高学习率在noisy-GT-action训练输入上拟合到cosine0.99634、两相机cosine0.31117（教师0.29760），说明索引、梯度与容量可拟合目标；验证及真实执行预测变差（执行验证0.44389 vs低学习率0.49325），不支持改正式配置或宣称收益。原始七个完整pilot不被该诊断替换。

## 资源、可运行入口与未完成项

当前记录Slurm分配GPU小时合计74.475，包括启动、失败、诊断、验证和运行中已用时间；不包含旧v2成本。目标生成/蒸馏/在线当前教师成本分开记录，不把系统差异归因于一个loss。H100/H200实际型号在每作业日志；同卡native比较精确0，跨型号小差异如实保留。

用户取消旧120GB/20GB项目gate；实际硬配额300GiB仍检查。只在Slurm计算节点使用GPU，账户ece/分区coe-gpu/QOS coe-ice；共享QOS预约限制用原checkpoint累计1000→2500→5000链解决，未改其他binding作业、未删除旧结果或公开上传。

全部21个正式模型均已完成5000更新和精确恢复检查；最终评测使用冻结配置及checkpoint。全部22个策略/参考的149例评测已完成。

可复现入口与恢复命令见alignment/v3/README.md。5000/10000不是收敛保证。正式训练与149例/模型的最终评测按实测成本另列预算，不能把运行/排队作业算完成。

图：alignment/v3/figures/heldout_action_loss.png、svam_distillation.png。真实生成/示范对照：alignment/v3/outputs/gallery/C0_three_predeclared_cases.mp4（固定0/10/20案例，含近黑中间帧失败）。训练前后比较在alignment/v3/outputs/motion_comparison/，按GT运动指标预定的全部10任务案例均保留；四组视频权重在原30例中的相同两个近黑失败仍存在，未发现足以据此宣称视频质量提高的证据。

## 正式评测实际结果

| 设置 | clean新初始化 %（mean±SD） | Plus micro %（mean±SD） | Plus task/category macro %（mean±SD） |
| --- | --- | --- | --- |
| continued_baseline | 98.0 ± 2.0 | 49.8 ± 1.3 | 50.4 ± 1.3 |
| frozen_video_baseline | 94.7 ± 1.2 | 52.1 ± 2.3 | 52.6 ± 2.3 |
| svam_cosmos | 99.3 ± 1.2 | 51.3 ± 2.3 | 51.9 ± 2.3 |
| svam_structure_control | 98.7 ± 1.2 | 49.4 ± 1.1 | 50.0 ± 1.1 |
| robustwam_cosmos | 98.0 ± 2.0 | 49.1 ± 2.3 | 49.6 ± 2.3 |
| agra_cosmos | 100.0 ± 0.0 | 53.9 ± 1.9 | 54.4 ± 1.9 |
| robustwam_query_control | 98.0 ± 2.0 | 51.3 ± 1.3 | 51.9 ± 1.3 |

全部3278条为有效完整模拟episode。每方法三个训练seed；C0参考只评测一次。新clean50与暴露paired-clean10分开；Plus89为固定Long视觉子集。类别、任务、逐案例、配对任务cluster区间、自动终止原因、推理时延与Torch分配峰值分别保存在formal_*_v3表中；人工语义失败标签仍pending。不得把同case不同seed当新独立任务。

## 相对对照的OOD收益：预先锁定的配对分析

下表使用30个任务×扰动类别单元的等权宏平均，差值单位为百分点。区间是预定10000次、10个任务cluster的条件bootstrap，保留各任务内全部三个seed和变体；仅条件于这些seed/变体，不是所有任务、所有扰动或训练随机性的总体保证。六组比较的原始95%区间未做多重比较校正。

| 方法 | 对照 | OOD宏平均差 pp | 条件95%区间 pp |
| --- | --- | --- | --- |
| svam_cosmos | svam_structure_control | +1.85 | [-1.48, +5.19] |
| svam_cosmos | frozen_video_baseline | -0.74 | [-3.33, +1.48] |
| robustwam_cosmos | robustwam_query_control | -2.22 | [-6.67, +2.59] |
| robustwam_cosmos | continued_baseline | -0.74 | [-4.44, +3.70] |
| agra_cosmos | continued_baseline | +4.07 | [+1.11, +7.41] |
| agra_cosmos | frozen_video_baseline | +1.85 | [-0.37, +4.07] |

S-VAM：相对同结构无蒸馏对照+1.85pp，区间跨0；相对冻结视频基线-0.74pp，区间也跨0。decoder在独立生成验证上学到目标、蒸馏表示实际影响动作的证据成立，但本次未显示可信的额外OOD控制收益。

Robust-WAM：相对同query无监督对照-2.22pp，三个seed分别-3.33/-2.22/-1.11pp；条件区间跨0，不能声称可靠收益，也不据此断言所有任务上必然有害。类别均值差为光照0、背景+4.44pp、噪声-11.11pp；执行时辅助预测头未来语义泛化较弱，与结果相容，但未证明它是唯一原因。

AGRA：相对主要匹配对照continued_baseline+4.07pp，条件区间[+1.11,+7.41]pp；三个seed分别+2.22/+5.56/+4.44pp。10个任务平均差为5正、5零、0负，光照/背景/噪声均值差分别+5.56/+2.22/+4.44pp。它是本轮最有希望的有限正向信号。与冻结基线仅+1.85pp，区间[-0.37,+4.07]pp，尚不能认定稳定优于该对照。

不得将clean高成功率、teacher loss下降、特征相似度或动作变化直接视为OOD收益；不将本次Cosmos改编的有限预算结果推及原论文或完整LIBERO-Plus。发布C0已见libero_all，这里评估的是固定Long任务的视觉变体。

完整六组配对区间图：alignment/v3/figures/formal_paired_ood.png及同名PDF；灰色叉表示真实各训练seed的差值，蓝线为预定条件区间，不表示已做多重比较校正。

### 明确标注的事后敏感性检查（不替换预定分析）

为避免把小样本条件bootstrap区间排0直接写成确定性统计结论，在看过结果后，另对全部六组比较一致增加任务级双侧精确sign-flip检验及Holm校正。每个任务的三个seed/全部类别保持成组，枚举1024种符号；假设零假设下任务效应可符号交换。AGRA对继续基线p=0.0625，六组Holm校正p=0.3750。该额外检验未给出强统计支持，因此结论保持为值得独立复核的有限正向信号，而不是已经确认普遍稳健收益。条件bootstrap与零假设sign-flip回答的问题及假设不同；小样本下两者不一致必须保留。全部六组及逐任务差见formal_credibility_checks_v3.csv、formal_task_differences_v3.csv，新增分析时点及假设有记录。

## OOD类别、运行成本与实际失败

| 设置 | 光照 % | 背景 % | 传感器噪声 % |
| --- | --- | --- | --- |
| continued_baseline | 75.9 | 17.8 | 56.7 |
| frozen_video_baseline | 77.0 | 20.0 | 60.0 |
| svam_cosmos | 80.5 | 17.8 | 56.7 |
| svam_structure_control | 73.6 | 18.9 | 56.7 |
| robustwam_cosmos | 77.0 | 20.0 | 51.1 |
| agra_cosmos | 81.6 | 20.0 | 61.1 |
| robustwam_query_control | 77.0 | 15.6 | 62.2 |

背景纹理最难，各训练设置均值仅15.6%–20.0%；不将尚未人工审阅的失败自动标为抓取/对象识别等语义类型。3278例中最终失败均记录为520步上限：OOD961例、新clean22例、配对clean8例，原资源/renderer错误不计策略失败。

H100当前部署计时按每8动作的神经网络调用统计：S-VAM三个seed中位数约0.285–0.300秒，含在线当前DINOv2/DA3参考；同结构对照约0.290–0.300秒，冻结基线约0.216–0.218秒。AGRA约0.243–0.245秒，继续基线约0.244–0.250秒。排除渲染/IPC/初始化，恢复作业只统计最后执行段，不能当作端到端延迟。Torch分配峰值S-VAM约22.98GiB、继续/AGRA约20.47–20.48GiB，完整字段及计时范围在formal_by_seed_v3.csv。

总GPU分配小时约74.48：pilot/审计/开发12.91、新正式训练17.81、正式评测43.75；包含加载、失败和恢复，不是纯优化器计算时间。复用四个seed0 pilot的计算已在前项计入，S-VAM离线目标生成与蒸馏也有独立日志，不能把系统级成本差异说成单一loss差异。

正式结果独立完整性复核：3278条episode、136405次动作chunk的重置/种子/元数据/实际动作数组检查通过；21模型与C0的checkpoint SHA及源码契约匹配，1320条修复前clean记录保持逐文件字节一致。证据：alignment/v3/evidence/formal_final_integrity.json。

## OOD评测进度与渲染退出恢复

恢复时快照 UTC 2026-10-27T20:30:07.832290+00:00：18/22模型/参考已完整完成149例；全部有效episode为2926/3278（89.3%），其中clean1320/1320，Plus1606/1958（82.0%）。余下继续训练基线、Robust-WAM、AGRA及同query对照的seed2各缺88例，共352例。

4个renderer进程退出均在同一节点compute-node、SLURM物理GPU4；错误为pipe EOF后清理BrokenPipe，Slurm未报OOM。根因仍未知，相关性不等于硬件故障已证实。已保留61条/作业的有效结果及完整错误，原评测源码和协议不变，仅经sbatch参数排除此节点，在其他H100上显式resume。作业及CPU完成链见alignment/v3/evidence/renderer_recovery.json；最新实际进度见alignment/v3/evidence/formal_results_progress.json。

完整正式汇总已生成，恢复记录为历史快照。
