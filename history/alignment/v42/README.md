UTC 2026-11-16T13:01:14.607244+00:00：两组50k与全部80开发rollout已终审完成。Clean均8/10；OOD无对齐8/30、Theia4/30（0新增成功/4新增失败）。本配置没有对齐收益，不自动扩seed或100k；旧失败/原协议保留。[完整结果](completed_evaluation_findings.md)。

# v42：延长现有随机完整动作头的训练

本轮只检查训练充分性，保留原视频模型、八层raw memory、完整原生action DiT、LoRA、教师、学习率、损失和数据顺序。它不是新的对齐方法。对比对象为原v37无对齐和原v38 Theia，各自恢复自己的20k；计划固定到50k，不能把不同预算当alignment效应。

无对齐20k已经完成和独立核验：308 episodes、17788不同窗口、142验证窗FM0.087657。15k为0.102877，降14.79%，62/71 episodes改善。保留全部六个后期验证点，18k确有反弹；没有平台或控制收益声明。此决定只读clean验证，未读取新Plus成绩。

无对齐50k已通过agent审阅。Theia先完成原20k，再独立CPU7085666审阅及agent准入，目前50k未放行。两组未来都到50k后才作匹配结论。

## 新入口的真实故障与修复

GPU7085565状态FAILED1:0、581分配秒。原训练core已完成16次资格更新、两次恢复探针及原生动作采样，参数/optimizer/RNG精确；错误发生在最后os.link归档：入口用scratch_baseline目录，core实际使用multilayer_baseline目录。初版把训练日志与验证元数据分放到两个目录。这个错误是本轮新增入口的问题，不影响原20k模型或其他在训实验，不是方法收益。

原源码、两个目录、checkpoint和日志全部保留。独立execution_v2适配器统一使用实际mode并选择attempt1，不改模型算法。CPU7085902已COMPLETED0:0/12秒：截获实际core.run的模型构造入口，在无GPU条件下核对两个模型×三个端点的六个真实输出路径。它是路径回归测试，不冒称模型测试。

CPU7085903首次收集因终点验证在另一个目录而FAILED1:0/94秒，记录保留。独立补续CPU7086079已COMPLETED0:0/53秒：合并两个实际位置的只读证据、复用原inode，严格核对525张量/optimizer/RNG/下一步/覆盖/验证与采样。没有重做GPU更新；原GPU仍记录FAILED。修复后的主30k作业7085904已RUNNING，从原20k独立恢复，并须精确复现资格16步，而非继承20016。原错误依赖链中尚未运行的自有作业已取消、旧注册表留存。修复后30k/40k/50k及逐段CPU核验已提交，排队不是完成。

## 评测及存储

两组50k均核验后，固定2×40=80条：10个任务各clean、光照、背景、传感器一个案例。沿用已暴露开发清单，非完整/未见LIBERO-Plus。先各10条核验基础设施，再完成其余各30条，无论成功率。真实step-limit失败保留，起点物理/RGB及RNG规则逐案配对，执行后状态自然分歧。

发布C0见过libero_all；本轮后训练只用clean LIBERO-10的308训练episodes，71验证episodes/142窗口独立保留，不加入Plus图像或扰动算子。原RGB+2代表压缩未来组[2,4,6,8]的限制不变。标签teacher仅loss使用，推理teacher与loss-only projector移除，八层raw-memory路径保留；这不同于v39必须保留动作输入P的实验。

共享目录上限400,000,000,000bytes。最近完整测量301.74GB；长训练及并行任务预留增长估计85GB，保守预计约386.74GB，仍以每次实际测量为准。旧结果不删除；checkpoint/教师cache/视频/图表在共享，代码和小日志在个人scratch。GPU小时没有累计人为上限，实际时长按sacct单列，包括失败。

[20k真实审阅](scratch_baseline_review20k.md) · [准入决定](scratch_baseline_admission.json) · [冻结训练方案](training_plan.json) · [独立修复方案](execution_v2_plan.json) · [原失败和最小复现](failures/arm_mode_path_7085565/failure.json) · [实际路径回归](execution_v2_preflight.json) · [作业](jobs.json) · [执行器状态](controller_status.json)

## 不隐藏的验证波动

资格20016点的142窗FM为0.099797，高于原固定20k的0.087657。它不是主预算端点，不用于选模型，但保留为实际测量；不能声称后期单调改善或已收敛。固定50k预算不因这个点或Plus成绩更改。

[完整CPU恢复审计](qualification_recovery_completed.json) · [16步原始验证与全状态证明](scratch_baseline_20016_verified.json) · [CPU收集失败](failures/cpu_collection_7085903/failure.json)
