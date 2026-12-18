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

# 当前执行入口

见 [current_result.md](current_result.md)。CPU7287189容量与源码准入已完成；GPU7287194已实际RUNNING/H10001228，执行原生17步/零权重17步等价性与两组16步冷恢复资格。两个5000步及固定开发评测依赖链已提交，尚无本轮新成功率。后处理报告7287569仅在两个开发调度全部成功后运行。以下保留先前配置锁定时的历史说明。

# 用共同初始化行为约束的视觉K/V对齐

状态：配置已锁；CPU masked-loss检查7286933实际COMPLETED0:0/109秒。真实固定参考已在此前GPU7286476的80项NoGrad/eval检查通过；**新方法的真实训练、训练模式梯度/17步回归、16更新保存恢复和闭环均未运行**，目前没有新成功率。

两组独立从共同v18410k参数及完整AdamW开始，同一5000次clean LIBERO10样本/噪声顺序：reference_control只加C0动作速度参考，reference_and_KV再保留原V-JEPA2当前K/V辅助。参考系数固定1；视觉系数分别0/0.01，未做新权重搜索。另复用已完成的无参考两组作为2×2对照，须严格匹配protocol/model/cases。两组共同固定C0取初始化，不是事后挑选最高OOD教师。

原动作DiT/784位置/视频LoRA/bridge/action QV LoRA、主动作和视频目标、teacher/layers/LR均保持。8160256可训练参数/336FP32张量，不是完整新action head。发布C0见过libero_all，后训练仍只308clean训练episodes，71验证episodes保持独立。无视觉或latent增强、无动作创新量加权、不恢复历史hold或新正式测试。

训练动作[4,8,8]保留原4次diffusion draws与8维padding；环境执行7维。参考loss只在原action_mask选出的有效维度/时刻计算，先索引再算差，teacher停止梯度。CPU实际检查padding/无效未来时刻的NaN不会泄漏、有效梯度正确、无效梯度0、teacher无梯度，空/错误mask及有效坐标NaN拒绝。这是损失函数检查，不能替代真实Cosmos训练梯度。

参考只在训练loss，推理不增加模型/教师；先真实资格确认，再准入各5000更新，不能把loss下降、参数变化或参考保持当作OOD收益。若仅reference_control恢复原C0表现，不能把恢复归给视觉对齐。

全Shared硬上限400GB。计划1GB新总资产+512MB其他预留；六份完整状态各硬限100MB、共享256MB视频预算、原子保存100MB，合计上限956MB。依据是原同scope完整FP32+AdamW未压缩约98.53MB、gzip约91MB；不降精度、不丢optimizer、不冻结额外参数。准入与每次保存仍须真实持锁du，当前未做新GPU/资产准入。

[锁定配置](CONFIG_LOCK.json) · [CPU真实结果](CPU_7286933/summary.json) · [独立核验](CPU_verified.json) · [此前真实参考资格与报告边界](../c0_reference_primitive/gpu_check/findings.md)。
