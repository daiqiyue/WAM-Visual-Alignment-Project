# v23 当前实际执行入口

当前目标仍active：寻找可信的、接近clean的LIBERO-Plus对应OOD控制收益。用户已取消GPU小时软预算；继续遵守真实Slurm账户／分区／QOS／GPU与文件系统硬限制。不能把排队、loss下降或单seed开发波动当作目标完成。

已实际完成：

- v22独立C0 5,000训练、40新rollout＋80只读参考、142窗口／71验证episode补测、全40三模型固定抽帧AI审阅。clean10/10、OOD20/30；匹配均匀Memory23/30，无对齐背景增强24/30。无加权独有成功，001/002/018新增失败。原始证据、checkpoint和协议保留；该配置不扩seed或续训。
- v23 CPU6928262实际COMPLETED213秒：按两个latent时间分别归一化的数学、有限差分、停止梯度、零梯度回退、RNG测试。
- GPU6928266实际COMPLETED407秒，只计一次：global16与v22加权16的全部336参数、optimizer、loss、权重、native动作精确相同；独立C0 balanced16通过梯度、原动作位置／future噪声、native四步采样、RNG和完整下一更新恢复。CPU6928267实际COMPLETED15秒终审。actual smoke review已完成，无人类审阅。
- 新full的前16条真实更新与balanced smoke所有公共loss／输入记录／权重逐项一致；实际55更新时已保存CPU证据monitoring/actual_full16_prefix_parity.json。它不是额外恢复的16步full checkpoint。
- 新闭环接口CPU6928504实际COMPLETED39秒：80个v21参考及40个v22诊断参考全部真实审计，factory初始化字段精确，canonical guard错误／正常委托测试通过。
- 142窗口接口CPU6928505实际COMPLETED32秒；CPU分析协议6928515实际COMPLETED12秒。未导出新模型结果图或声称已查看。

当前真实主句柄是GPU **6928491**，独立fresh C0固定5,000，1H100／8CPU／96G、ece／coe-ice／coe-gpu，实际已运行并写出更新；CPU **6928492**等待真实终态接纳。不要重新提交或从smoke续训，先查原作业。最终5000保存恢复尚未完成，成功率为空。

下一项只有归一化范围global784→两个latent时间各392，其余教师、lambda0.1、LR1e-5、native head／LoRA／readers、原数据顺序不改。future latent聚合RGB2/4/6/8；current对应RGB0。名义质量50/50不是loss／梯度分摊。真实future RGB仅原视频FM，动作仅监督；执行无梯度权重或新教师。

已提交的真实条件链，无需再次提交：

1. CPU6928513等待CPU6928492＋已完成的6928504，再提交4个10案例GPU闭环及严格CPU报告、额外v22对照CPU诊断。此刻4个新GPU job ID尚未生成，应读取evaluation/jobs.json，而非自行补跑。
2. CPU6928514等待CPU6928492＋已完成的6928505，再提交1个新142窗口GPU与CPU接纳；旧endpoint只读。必须原20窗口全部scalar精确相同。
3. CPU6928516等待CPU6928513＋已完成的分析准备6928515，再把控制图、全40三模型视频抽帧CPU作业挂在真实严格报告后。
4. CPU6928517对142结果做同样的条件CPU图表调度。已在源码冻结前用图外legend避免旧版遮挡，不改任何数值。
5. CPU6928518等待CPU6928492，导出新5,000的原20窗口学习曲线及原始点。训练原始点保留，平滑仅辅助，不将142endpoint拼接进20窗口曲线。

以上全是pending条件作业，不能称闭环、验证、图表已完成。每个trial仍重置counter／cache／RNG，第一步动作之前两相机RGB／proprio／指令／物理起点严格canonical检查。保留真实520策略失败；基础设施失败独立记录，不按成功率重跑。

权威协议hash：

- T: a583586e9c53f01a4d316b837d4577c63a13c8143bfbf5c515e067a6f6f59696
- full scope: 320d1c1378a78f5642732c2d8177517b9db1ad447f69e2fe43e46802d23bd630
- E: 05be53d729480135a49d4791e76e8ff426addd273c6eaa7670b35f1669db61b5
- V142: 4445666b7ef4d787ef7afc2326bd5785ed248942cb896e86a91b67532139867b
- analysis: 6db578dba38b51494d79b2c2f38254ddaabba347abb1e505686f6132ec990306

源码已锁定。不要改root训练或evaluation／validation71／analysis已捕获的py／sbatch；有真实错误须保存复现、另立修订，不覆盖旧协议。monitoring工具与小型状态文档位于冻结清单之外，可如实更新。

安全读进度命令（login:false；此环境普通shell读取若被日志服务卡住，使用已授权exec escalation）：

```bash
env PYTHONPATH=alignment python3 -m v23.monitoring.refresh
sacct -n -P -j 6928491,6928492,6928513,6928514,6928516,6928517,6928518 --format=JobID,State,ElapsedRaw,ExitCode
```

不要重启已结束的v22 CPU observer23066或旧GPU训练；当前没有v23长期observer。observer是否存在／退出与Slurm训练终态是不同概念。已完成Slurm记录会从controller清除，须用sacct实际终态；不要对已清除ID新建dependency。

当前诊断有小型提交前Slurm文本解析错误，已修正并记录full/pre_submission_parse_failure.json，发生在提交前、无GPU或模型结果受影响。不要把它叫训练失败或省略真实失败记录。

训练完成后必须实际查看所有图和全40视频抽帧再填AI审阅，不能复制v22的观察或捏造人类审阅。比较v21 Aug／uniform是真正匹配对照，v22弱模型只用于归一化诊断。两项固定优先规则需分别净增至少2个OOD成功、至少2个净正任务且clean不退步；通过也只安排复核，不是显著性或整体目标完成。

v3 final已暴露，本轮未使用；锁定140预留仍未使用。只在已暴露开发40调试，不称完整LIBERO-Plus。C0见过libero_all，后训练仅LIBERO-10。所有checkpoint／asset在共享课程盘，代码、小日志和报告personal，不删旧结果、不改其他项目作业、不公开上传。

500步里程碑实际完成：前500更新覆盖全部308训练episode、500不同窗口，与71验证episode零交集，逐样本／增强／video可用性与两个对照精确匹配。前500的每份memory按两个时间分别均值1，名义质量50/50已实际核实；不是实际loss／梯度贡献。500锁定checkpoint存在，未单独恢复补测；最终5000恢复仍待原作业终态。

CPU6928972实际完成7秒，529训练点与0/500验证点的三图已实际AI查看。500步相对均匀Memory：clean动作FM+0.9893%、光学+0.8273%、背景+0.1221%；尚无早期离线优势，不据此改参、挑checkpoint或声称控制收益。详见learning_progress.md。

只读历史CPU6928862实际完成13秒，全40×9图已AI查看：360条起点全相同，019/022/027/028是九个已有模型共同OOD失败。029在两个v18 Theia版本成功，不能把最新三模型的task9全败泛化为历史所有方法全败。该结果不支持单独扩大Theia训练。详见diagnostics/history_matrix/report.md。

新实际进展：1,000步验证／锁定checkpoint已写出；前1,000更新308episode、999窗口／964videoFM，71val无交叉。milestone01000.json与CPU6929491的三图已经实际AI查看，现学习进展入口learning_progress.md。

独立只读gradient_contract已CPU6929464接纳212秒，Tdiag d2181758865322be61788ee851b74ae9658fe14ebead7598d44dd15be44667e9。GPU6929477运行旧4模型×20固定train窗口，CPU6929478终审；GPU6929479等原full CPU6928492后只读v23，CPU6929480终审。CPU图6929772等历史终审、6929773等两阶段终审。所有无训练、无新rollout；成本与主模型cohort分列。脚本已冻结，不能改原diag代码。当前C0首native损失／权重回归实际通过，已完成模型的全336参数／全部version／RNG／modes／hooks不变。实际全phase终态以Slurm和admission为准。

历史只读梯度现已真正完成：GPU6929477 COMPLETED0 551s，CPU6929478 COMPLETED0 10s，CPU6929772 COMPLETED0 16s，两图实际AI查看。4模型×20窗口、2400参数梯度行、9600memory梯度行、240aggregate行；所有参数／versions／modes／hooks／RNG不变。actual均匀Memory：BG video LoRA aux/task15.62%、reader0.200%；optical3.613%／0.0787%；shared cos0.00086／−0.0449，非普遍强烈冲突。per-time反事实同时减小梯度范数，不能只用名义future50%解释未来成绩。原始CSV、全部三公式／五组图和完整解读在gradient_contract/historical_findings.md。551秒为额外诊断成本，不能漏计或混称零GPU。未来v23只读GPU6929479／CPU6929480、combined图CPU6929773仍pending原full CPU6928492；不要补跑旧4模型或改其源码。

2,000实际里程碑：milestone02000.json，全部308训练episode／1987合格窗口已覆盖，71val无交叉，1940videoFM；原2klocked存在、单独恢复未测，最终5k恢复仍待。相对均匀cleanFM−0.404%、光学−0.2461%、背景+1.9822%；不再沿用1k“全动作loss较差”的历史叙述。CPU6930198 COMPLETED0 8s，三图实际AI查看，原始0/500/1000/2000点、2107训练点保留，learning_progress.md已更新，旧快照不删。

对已存梯度的后验CPU memory_energy：plan1f24637e13f90cda91bd624f7151ab99d4cbada17e3aab8e8641e41659d35b0e，CPU6930098 COMPLETED0 14s，图实际AI查看。先每窗口拼接八memory梯度，按区域合并平方范数，240window-form派生行／1200区域行，原9600memory行不改。均匀已训练模型：临时global公式future名义22.6%／21.4%对应aux energy0.768%／0.587%；time公式名义50%对应7.44%／4.80%。这是memory输入平方梯度，不是参数更新、sharedF17、未来信息或因果控制贡献，也不是已训练v23数据。真实v22自己的global公式约0.819%／0.626%。后验性质明示，不当原预注册指标。全模型／公式保留；新v23组合派生CPU6930099仍pending6929480。无新增GPU／模型前向／rollout。报告memory_energy/historical_findings.md。

2,500实际里程碑已完成：monitoring/milestone02500.json，全部308训练episode／1,987窗口、2,429videoFM，71val无交叉；前2,500实际sample／augmentation／video可用性与两个控制逐项一致，20,000个memory时间组对均值1。相对均匀：clean FM−0.6596%、optical+0.6605%、background+2.1891%，没有一致离线优势。原2,500锁定checkpoint存在、未单独补测恢复，最终5,000恢复仍待原CPU6928492。未提交新GPU或rollout，当前已AI查看曲线仍只含最高2,000验证点；最终曲线6928518已排队。原主GPU6928491继续，不改参数、不提交重复训练。

3,500实际里程碑已核查：monitoring/milestone03500.json，308训练episode／1987窗口、3403videoFM，71val无交叉；前3500 sample／augmentation／video可用性均精确匹配控制。28,000个时间组对mean1。相对均匀clean+0.1453%、optical+0.7922%、BG+0.8632%，当前没有离线优势，不扩大成控制结论。CPU6930915 COMPLETED0 20s，3541训练raw点、六个实测验证点的三图实际AI查看，报告learning_progress.md；旧2500快照已独立保留。3.5k checkpoint存在、单独恢复未测，最终5k恢复及闭环仍pending原句柄。没有新GPU或rollout，不改参数，不自动扩预算。

最终5,000训练实际完成并恢复终审：GPU6928491／7930秒、CPU6928492／97秒。机制未变，完整前缀／权重检查通过；七验证点与5000raw点三图已AI查看。当前没有离线优势，不能把新闭环排队／运行当收益。已自动提交4组40开发闭环及142验证，无新策略续训；最终checkpoint d5a4d4f24d83f5f9a30a7990cdba8259c754177372b921fbe0cc4609cfc383c9固定。

新v23最终checkpoint的只读诊断已实际终审：GPU6929479／317秒、CPU6929480／16秒，20固定train窗口，零更新／零rollout。参数图CPU6929773／16秒、后验memory能量CPU6930099／12秒，三图全部实际AI查看。背景shared aux/main norm10.55%、光学3.56%，方向近正交／轻度负相关；不支持严重梯度冲突为既定主因。future名义50%对应memory辅助平方梯度约6.67%／5.01%，不是未来信息或控制贡献。所有公式／模型保留，未据此修改参数。完整解释：[combined_findings](/path/to/Conv_AI/alignment/v23/diagnostics/gradient_contract/combined_findings.md)。历史及新只读诊断合计868 GPU秒，与策略训练／闭环成本分列。

v23全证据已完成：40新／80复用有效开发trial，clean9/10、OOD18/30；相对均匀10/10／23/30没有OOD新增成功、5新增失败，clean006另失败。两项预先priority均失败，当前配置不续训／扩seed。142验证313旧scalar精确复现、完整梯度与全部40稀疏抽帧均实际AI查看。GPU总11803秒／3.2786h，旧参考不重计。闭环／验证／诊断／抽帧与修图的真实完成见completed_findings.md；无新方法收益结论。整体目标active，下一步仅先检查clean-aug动作输出一致性接口；尚未新训。
