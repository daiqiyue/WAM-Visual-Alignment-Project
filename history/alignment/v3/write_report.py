"""Render the evolving v3 report from completed or explicitly partial evidence."""
from .common import *
import csv,statistics
from .report import csv_write

def main():
 rows=list(csv.DictReader((ROOT/'results_v3.csv').open()));curves=list(csv.DictReader((ROOT/'training_curves_v3.csv').open()));dev=list(csv.DictReader((ROOT/'development_results_v3.csv').open()));resources=list(csv.DictReader((ROOT/'resource_usage_v3.csv').open()))
 formal_started=(BASE/'evidence/formal_submissions.json').exists()
 formal_training_done=(ROOT/'formal_training_complete_v3.json').exists();final_path=ROOT/'formal_results_v3.json';final=json.loads(final_path.read_text()) if final_path.exists() else None
 coverage_rows=[];costs=[]
 for row in rows:
  mode=row['mode'];out=BASE/'outputs/pilot'/mode/'seed0';path=out/'coverage.json'
  if path.exists():
   value=json.loads(path.read_text())
   for task,counts in value['per_task'].items():coverage_rows.append({'mode':mode,'training_seed':0,'task_index_dataset':int(task),'actual_unique_episodes':counts['episodes'],'actual_unique_windows':counts['windows']})
  path=out/'updates.jsonl'
  if path.exists():
   updates=[json.loads(line) for line in path.read_text().splitlines()];assert len({r['step'] for r in updates})==len(updates)
   costs.append({'mode':mode,'updates':len(updates),'window_noise_repeats':4,'noise_examples':4*len(updates),'actual_update_seconds':sum(r['seconds'] for r in updates),'median_update_seconds':statistics.median(r['seconds'] for r in updates),'max_update_peak_allocated_GiB':max(r['peak_allocated_bytes'] for r in updates)/2**30,'video_FM_updates':sum(r['video_loss'] is not None for r in updates),'scope':'update-only timing; setup/validation/diagnostics in Slurm allocation ledger; host decode outside update timing'})
 csv_write(ROOT/'coverage_per_task_v3.csv',coverage_rows,['mode','training_seed','task_index_dataset','actual_unique_episodes','actual_unique_windows'])
 csv_write(ROOT/'training_costs_v3.csv',costs,['mode','updates','window_noise_repeats','noise_examples','actual_update_seconds','median_update_seconds','max_update_peak_allocated_GiB','video_FM_updates','scope'])
 def table(header,values):return '\n'.join(['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |']+['| '+' | '.join(str(x) for x in value)+' |' for value in values])
 text_lines=['# Cosmos visual alignment v3 — executed evidence',f'\n更新时间：{utc()}。本报告区分正确性、表示学习和闭环效果；运行中结果不会计为完成。旧v1/v2报告、checkpoint和失败日志保留。',
 '\n## A. 原接口与实现正确性',
 '\ncurrent-only 是“仅当前RGB条件”，原接口本来就有未来位置。latent 为[1,16,2,28,56]，patch后784tokens=392当前+392未来，外部/手腕左右拼接；未来位置从独立高斯噪声开始。动作DiT读取zero-based post-block17全部tokens，无额外memory mask。proprio保持sin/cos8→16，动作8步、7实际/8填充维、原min/max与gripper阈值、8步replan均保留。',
 '\nv2确有归一化/timestep精度偏离：先BF16再像素归一化，以及提前BF16时间值。v3恢复native float32顺序；三个seed17/81/319同H200比较hidden/action的max/RMS误差全部为0，未放宽容差或strict加载。发布C0见过libero_all；本轮训练只用LIBERO-10。共同接口变化不会归因于alignment。证据：representation_path_audit.md、alignment/v3/outputs/interface_audit。',
 '\nS-VAM同初始噪声的一步隐藏特征/完整20步视频严格匹配；完整采样另修正native外层CUDA autocast范围，初始有偏差的全部30案例/目标一并归档并统一重生成。当前DINOv2/DA3参考在线运行；冻结视频与decoder，训练融合和动作LoRA。decoder是已声明的Cosmos改编（非官方架构逐层复刻），新增无仿射输入LayerNorm同时用于蒸馏和同结构无蒸馏对照。',
 '\nRobust-WAM八个queries按未来时间/相机排序，对应RGB2/4/6/8及动作PE1/1/3/3/5/5/7/7；原动作PE未移动。真实未来DINOv3 CLS仅入loss，执行保留queries、去掉教师/head。同queries无对齐对照用于区分结构效应。AGRA在动作实际读取的同一前向post-block8对齐，post-block17供动作读取；RGB0/2是各压缩组首帧，未来组是有意的预测监督。两视角、448教师输入/32→14网格与token栅格顺序有独立坐标测试。小视频LoRA接收action/video/alignment梯度，projector不是唯一更新模块。',
 '\n所有七设置完成4窗口128次动作更新、无未来输入、非零相关梯度/实际参数变化、精确动作及下一更新恢复；S-VAM另做动作语义/几何分支消融。补充分模块梯度初次诊断误用了eval模式而失败，日志保留，已按真实训练模式重跑。clean/Plus共8条接口smoke逐trial和chunk核验counter/cache/RNG，均4/4；该小smoke不代替开发/最终评测。',
 '\nAGRA初始weighted alignment/video-action梯度比约0.185（lambda0.1），降低到0.01为0.0185，方向cos约-0.041。四窗口两权重验证差仅5e-8，均过拟合，保留原0.1；训练中继续记录500/2500梯度，不假定强度一直不变。详细映射：METHOD_MAPPING_v3.md。',
 '\n## B. 表示学习与数据覆盖',
 '\n全部379条合格episodes、1137个文件、101469帧已核验；308训练/71验证沿用旧完整episode划分，旧验证未混入训练。七个完整5000步pilot均实际覆盖308episodes/4861不同窗口，每任务500更新；表中为已保存的真实覆盖。每条episode解码时核验两视频与动作长度，尾部action/future监督有mask。',
 '\n'+table(['设置','实际动作更新','实际episodes','实际窗口','状态'],[(r['mode'],r['updates'],r['actual_episodes'],r['actual_windows'],r['training_status']) for r in rows]),
 '\n独立动作validation为71episodes×2固定窗口=142；每任务/episode/window覆盖及更新成本另见coverage_per_task_v3.csv、training_costs_v3.csv。每窗口native4次噪声重复不会被当成4个独立示范。中间stage只表示1000/2500累计更新，5000之前不算全pilot完成。',
 '\nS-VAM目标：预先锁定30个10任务×早中晚诊断，随后扩到300训练片段/271训练episodes及30验证片段/10旧验证episodes。330条均保留，一层一步的冻结C0特征有完整条件/噪声/预处理hash；未缓存全数据多层或变化主干。18/300训练片段出现有限近黑帧，验证0/30，未据此挑选/剔除；接触/手腕细节仍有不确定性。无动作条件的生成偏离唯一示范不自动等于物理错误；原生5帧offset0/2/4/6/8仅是短窗口。',
 '\n锁定8000步decoder在独立生成验证上的未来语义/几何MSE为0.24148/0.43979，重复当前教师为0.34576/0.70103；cos为0.8262/0.9022。置零未来视频tokens误差0.29863/0.52352，打乱视频案例0.32969/0.53043，去当前参考0.48643/0.70104。支持学习目标和输入依赖，不能替代闭环收益。完整曲线、锁定hash和干预见outputs/distillation/seed0与evidence/decoupler_heldout_interventions.json。',
 '\nRobust-WAM/AGRA阶段教师指标保留在各validation_*.json；应与重复当前教师比较，不能只看相似度比随机初始化高。S-VAM动作融合、视频LoRA/queries的训练后消融与生成质量将按实际完成状态保存在outputs/post_training。',
 '\n## C. 闭环开发与最终测试',
 '\n旧正式Plus30例已转exposed development；本轮锁定每候选10clean+10Plus，至多两个非零checkpoint（独立action验证最优及5000）。选择规则在任何训练后闭环成绩前锁定。新的final协议在训练前锁定89未用Plus配置、50新clean初始化和10旧配对参考；最终成绩仅在22个模型/参考均完成全部149例后汇总，未运行成绩不填补。这是Long对应的固定子集，不是完整LIBERO-Plus。',
 '\n'+table(['设置/运行','checkpoint','clean','Plus','评测状态'],[(r['mode']+'/'+r['run_label'],r['checkpoint_step'],f"{r['successes']}/{r['completed_episodes']}",next((f"{x['successes']}/{x['completed_episodes']}" for x in dev if x['mode']==r['mode'] and x['run_label']==r['run_label'] and x['suite']=='plus' and x['category']=='all'),'未运行'),r['evaluation_status']) for r in dev if r['suite']=='clean' and r['category']=='all']),
 '\n未完成的候选不能当完整评测，基础设施错误不计作策略失败，真实step-limit保留为失败。一次带零视频LoRA的C0参考在H200异常慢，0完整episode时停止并保留记录；另H100同卡三次证实移除零视频LoRA包装的物理动作差0，0.244对0.217秒/块。替代参考是冻结C0。原异常硬件/库原因未知，没有据其结果选择策略。',
 '\n已完成的单seed选择均为5000步：继续基线9/10 clean、5/10 Plus；冻结基线10/10、7/10；S-VAM与同结构对照各10/10、6/10，逐案例成功/失败也相同；Robust与同query对照各10/10、5/10，逐案例也相同；AGRA10/10、7/10。AGRA比继续基线多两个OOD成功，但与冻结基线持平；不能归因于未来对齐的单一机制。单seed、小暴露开发子集尚不能宣称可信OOD收益。配对task条件bootstrap区间见development_paired_differences_v3.csv；零discordance的退化bootstrap区间留空，不把0–0当等效性证明。语义失败审阅固定同案例0/4/8，未人工审阅标pending；自动timeout与wrong-object/grasp等语义标签分开。',
 '\nRobust执行采样后的辅助预测头未来CLS cosine0.69293，重复当前教师0.90780；预测头跨相机cosine0.97477，对应真实教师0.31339，打乱未来时间标签仅变为0.69287。此处衡量辅助预测头，原始query状态的全部信息未由该指标覆盖。新增两臂诊断固定同四个训练窗口、20独立验证窗口及冻结C0特征，仅将queries/head学习率1e-5→1e-4。高学习率在noisy-GT-action训练输入上拟合到cosine0.99634、两相机cosine0.31117（教师0.29760），说明索引、梯度与容量可拟合目标；验证及真实执行预测变差（执行验证0.44389 vs低学习率0.49325），不支持改正式配置或宣称收益。原始七个完整pilot不被该诊断替换。',
 '\n## 资源、可运行入口与未完成项',
 f'\n当前记录Slurm分配GPU小时合计{sum(float(r["allocated_GPU_hours"]) for r in resources):.3f}，包括启动、失败、诊断、验证和运行中已用时间；不包含旧v2成本。目标生成/蒸馏/在线当前教师成本分开记录，不把系统差异归因于一个loss。H100/H200实际型号在每作业日志；同卡native比较精确0，跨型号小差异如实保留。',
 '\n用户取消旧120GB/20GB项目gate；实际硬配额300GiB仍检查。只在Slurm计算节点使用GPU，账户ece/分区coe-gpu/QOS coe-ice；共享QOS预约限制用原checkpoint累计1000→2500→5000链解决，未改其他binding作业、未删除旧结果或公开上传。',
 ('\n单seed全部训练、固定候选开发评测与诊断已完成，pilot_selection_v3.json锁定全部七个设置。formal_config_v3.json已锁定三seed原配置与5000步checkpoint，保留所有负结果。正式训练正在Slurm运行：复用四个全H100 seed0，三个混合/H200 seed0重新独立从C0在H100训练，另训练全部seed1/2；S-VAM decoder从100+seed匹配初始化独立训练8000步。实际状态见formal_training_progress_v3.csv。完整21模型未全部训练完成，正式final结果仍为空；新最终评测须等待formal_training_complete_v3.json门槛。正式评测入口只用旧四例作运行检查，不读取新最终成绩。' if formal_started else '\n正式三seed训练尚未启动，final结果为空。'),
 '\n可复现入口与恢复命令见alignment/v3/README.md。5000/10000不是收敛保证。正式训练与149例/模型的最终评测按实测成本另列预算，不能把运行/排队作业算完成。',
 '\n图：alignment/v3/figures/heldout_action_loss.png、svam_distillation.png。真实生成/示范对照：alignment/v3/outputs/gallery/C0_three_predeclared_cases.mp4（固定0/10/20案例，含近黑中间帧失败）。训练前后比较在alignment/v3/outputs/motion_comparison/，按GT运动指标预定的全部10任务案例均保留；四组视频权重在原30例中的相同两个近黑失败仍存在，未发现足以据此宣称视频质量提高的证据。']
 if formal_training_done:
  for i,line in enumerate(text_lines):
   if '完整21模型未全部训练完成' in line:
    text_lines[i]='\n全部21个正式模型均已完成5000更新和精确恢复检查；最终评测使用冻结配置及checkpoint。'+('全部22个策略/参考的149例评测已完成。' if final and final['all_complete'] else '最终评测仍未全部完成；提交、排队和运行以evidence/formal_evaluation_submissions.json及Slurm实际状态为准，未完成模型的成绩不填补。')
 if final and final['all_complete']:
  text_lines+=['\n## 正式评测实际结果','\n'+table(['设置','clean新初始化 %（mean±SD）','Plus micro %（mean±SD）','Plus task/category macro %（mean±SD）'],[(r['method'],f"{100*r['clean_new_rate_mean']:.1f} ± {100*r['clean_new_rate_sample_SD']:.1f}",f"{100*r['plus_rate_mean']:.1f} ± {100*r['plus_rate_sample_SD']:.1f}",f"{100*r['plus_task_category_macro_rate_mean']:.1f} ± {100*r['plus_task_category_macro_rate_sample_SD']:.1f}") for r in final['training_seed_statistics']]),'\n全部3278条为有效完整模拟episode。每方法三个训练seed；C0参考只评测一次。新clean50与暴露paired-clean10分开；Plus89为固定Long视觉子集。类别、任务、逐案例、配对任务cluster区间、自动终止原因、推理时延与Torch分配峰值分别保存在formal_*_v3表中；人工语义失败标签仍pending。不得把同case不同seed当新独立任务。']
  text_lines+=['\n## 相对对照的OOD收益：预先锁定的配对分析',
   '\n下表使用30个任务×扰动类别单元的等权宏平均，差值单位为百分点。区间是预定10000次、10个任务cluster的条件bootstrap，保留各任务内全部三个seed和变体；仅条件于这些seed/变体，不是所有任务、所有扰动或训练随机性的总体保证。六组比较的原始95%区间未做多重比较校正。',
   '\n'+table(['方法','对照','OOD宏平均差 pp','条件95%区间 pp'],[(r['method'],r['baseline'],f"{100*r['Plus_macro_difference']:+.2f}",f"[{100*r['conditional_task_bootstrap_low95']:+.2f}, {100*r['conditional_task_bootstrap_high95']:+.2f}]") for r in final['paired_comparisons']]),
   '\nS-VAM：相对同结构无蒸馏对照+1.85pp，区间跨0；相对冻结视频基线-0.74pp，区间也跨0。decoder在独立生成验证上学到目标、蒸馏表示实际影响动作的证据成立，但本次未显示可信的额外OOD控制收益。',
   '\nRobust-WAM：相对同query无监督对照-2.22pp，三个seed分别-3.33/-2.22/-1.11pp；条件区间跨0，不能声称可靠收益，也不据此断言所有任务上必然有害。类别均值差为光照0、背景+4.44pp、噪声-11.11pp；执行时辅助预测头未来语义泛化较弱，与结果相容，但未证明它是唯一原因。',
   '\nAGRA：相对主要匹配对照continued_baseline+4.07pp，条件区间[+1.11,+7.41]pp；三个seed分别+2.22/+5.56/+4.44pp。10个任务平均差为5正、5零、0负，光照/背景/噪声均值差分别+5.56/+2.22/+4.44pp。它是本轮最有希望的有限正向信号。与冻结基线仅+1.85pp，区间[-0.37,+4.07]pp，尚不能认定稳定优于该对照。',
   '\n不得将clean高成功率、teacher loss下降、特征相似度或动作变化直接视为OOD收益；不将本次Cosmos改编的有限预算结果推及原论文或完整LIBERO-Plus。发布C0已见libero_all，这里评估的是固定Long任务的视觉变体。',
   '\n完整六组配对区间图：alignment/v3/figures/formal_paired_ood.png及同名PDF；灰色叉表示真实各训练seed的差值，蓝线为预定条件区间，不表示已做多重比较校正。']
  credibility=BASE/'evidence/formal_credibility_analysis.json'
  if credibility.exists():
   extra=json.loads(credibility.read_text());agra=next(r for r in extra['six_pairs'] if r['method']=='agra_cosmos' and r['baseline']=='continued_baseline')
   text_lines+=['\n### 明确标注的事后敏感性检查（不替换预定分析）',
    '\n为避免把小样本条件bootstrap区间排0直接写成确定性统计结论，在看过结果后，另对全部六组比较一致增加任务级双侧精确sign-flip检验及Holm校正。每个任务的三个seed/全部类别保持成组，枚举1024种符号；假设零假设下任务效应可符号交换。AGRA对继续基线p='+f"{agra['supplemental_posthoc_task_signflip_two_sided_p']:.4f}"+'，六组Holm校正p='+f"{agra['supplemental_posthoc_Holm_p']:.4f}"+'。该额外检验未给出强统计支持，因此结论保持为值得独立复核的有限正向信号，而不是已经确认普遍稳健收益。条件bootstrap与零假设sign-flip回答的问题及假设不同；小样本下两者不一致必须保留。全部六组及逐任务差见formal_credibility_checks_v3.csv、formal_task_differences_v3.csv，新增分析时点及假设有记录。']
  text_lines+=['\n## OOD类别、运行成本与实际失败',
   '\n'+table(['设置','光照 %','背景 %','传感器噪声 %'],[(r['method'],f"{100*r['light_micro_rate_mean']:.1f}",f"{100*r['background_micro_rate_mean']:.1f}",f"{100*r['noise_micro_rate_mean']:.1f}") for r in final['training_seed_statistics']]),
   '\n背景纹理最难，各训练设置均值仅15.6%–20.0%；不将尚未人工审阅的失败自动标为抓取/对象识别等语义类型。3278例中最终失败均记录为520步上限：OOD961例、新clean22例、配对clean8例，原资源/renderer错误不计策略失败。',
   '\nH100当前部署计时按每8动作的神经网络调用统计：S-VAM三个seed中位数约0.285–0.300秒，含在线当前DINOv2/DA3参考；同结构对照约0.290–0.300秒，冻结基线约0.216–0.218秒。AGRA约0.243–0.245秒，继续基线约0.244–0.250秒。排除渲染/IPC/初始化，恢复作业只统计最后执行段，不能当作端到端延迟。Torch分配峰值S-VAM约22.98GiB、继续/AGRA约20.47–20.48GiB，完整字段及计时范围在formal_by_seed_v3.csv。',
   '\n总GPU分配小时约74.48：pilot/审计/开发12.91、新正式训练17.81、正式评测43.75；包含加载、失败和恢复，不是纯优化器计算时间。复用四个seed0 pilot的计算已在前项计入，S-VAM离线目标生成与蒸馏也有独立日志，不能把系统级成本差异说成单一loss差异。']
  audit=BASE/'evidence/formal_final_integrity.json'
  if audit.exists():
   checked=json.loads(audit.read_text());text_lines+=['\n正式结果独立完整性复核：'+str(checked['episodes'])+'条episode、'+str(checked['neural_chunks_independently_audited'])+'次动作chunk的重置/种子/元数据/实际动作数组检查通过；21模型与C0的checkpoint SHA及源码契约匹配，1320条修复前clean记录保持逐文件字节一致。证据：alignment/v3/evidence/formal_final_integrity.json。']
 clean_table=ROOT/'formal_clean_only_statistics_v3.csv'
 if clean_table.exists() and not (final and final['all_complete']):
  clean_rows=list(csv.DictReader(clean_table.open()))
  text_lines+=['\n## 正式评测的已完成部分：clean，非完整最终结果',
   '\n初次22个正式作业均已完成60条clean，在首个Plus场景因缺少官方场景文件liv_light_sync_modified_232.xml中止；不是策略失败。共1320条完整clean的trial重置、chunk种子、输入清单、源码及checkpoint契约已重新核验。50个新初始化与10个暴露配对参考分开统计；下表仅新初始化，每个训练seed为50例，C0只运行一次。',
   '\n'+table(['设置','新clean成功数（各seed /50）','成功率 %（mean±sample SD）','正式Plus'],[(r['method'],r['new_clean_successes_by_seed'],f"{100*float(r['new_clean_mean_rate']):.1f}"+(f" ± {100*float(r['new_clean_sample_SD']):.1f}" if r['new_clean_sample_SD'] else '（单参考）'),'未完成') for r in clean_rows]),
   '\n这些是正式clean的完整结果，但不是完整正式对照，更不能据此判断OOD收益。原始中止记录和1320条clean文件hash保留；正式OOD仅在全部模型149例完成后汇总。数据：formal_clean_only_by_seed_v3.csv、formal_clean_only_statistics_v3.csv；完整性：alignment/v3/evidence/formal_clean_integrity.json。']
  repair=BASE/'evidence/asset_repair_resolution.json'
  if repair.exists():
   value=json.loads(repair.read_text());text_lines+=['\n已从原锁定官方资源版本选择性补齐场景依赖，新增8,315,813字节；62种场景/191个依赖文件经ZIP CRC校验及本地SHA256记录。Slurm作业'+str(value['preflight_job_id'])+'逐一完成全部89个OOD案例初始化及双相机渲染，不运行策略、不产生控制成功分数。22个正式作业以原代码、权重、清单显式resume，保留完整clean及旧资源错误；实际进度以Slurm和formal_results_progress.json为准。']
 renderer=BASE/'evidence/renderer_recovery.json'
 if renderer.exists():
  recovery=json.loads(renderer.read_text());text_lines+=['\n## OOD评测进度与渲染退出恢复',
   '\n恢复时快照 UTC '+recovery['created_UTC']+'：18/22模型/参考已完整完成149例；全部有效episode为2926/3278（89.3%），其中clean1320/1320，Plus1606/1958（82.0%）。余下继续训练基线、Robust-WAM、AGRA及同query对照的seed2各缺88例，共352例。',
   '\n4个renderer进程退出均在同一节点compute-node、SLURM物理GPU4；错误为pipe EOF后清理BrokenPipe，Slurm未报OOM。根因仍未知，相关性不等于硬件故障已证实。已保留61条/作业的有效结果及完整错误，原评测源码和协议不变，仅经sbatch参数排除此节点，在其他H100上显式resume。作业及CPU完成链见alignment/v3/evidence/renderer_recovery.json；最新实际进度见alignment/v3/evidence/formal_results_progress.json。',
   '\n'+('完整正式汇总已生成，恢复记录为历史快照。' if final and final['all_complete'] else '其余设置已完成的结果继续保留；等待所有22个模型/参考完成后统一生成最终表与预定对比，不以缺失seed补齐或选择最好seed。')]
 (ROOT/'next_round_report.md').write_text('\n'.join(text_lines)+'\n')
 print('Updated actual-only report, coverage and update-cost tables')
if __name__=='__main__':main()
