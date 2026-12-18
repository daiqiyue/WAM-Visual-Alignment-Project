# 三组首2500全部核验完成；梯度诊断完成（UTC 2026-11-18T11:45:51.426166+00:00）

| 分支 | 2500步固定142窗动作FM | 自身辅助loss | 辅助相对起点 |
|---|---:|---:|---:|
| none | 0.00430658 | 0.00000000 | — |
| current | 0.00431337 | 0.59135205 | -0.0215% |
| future | 0.00431921 | 0.49515780 | -0.0249% |

三组动作验证基本持平；辅助目标不同不能跨分支按绝对值排名，当前没有明显目标拟合进展，不能声明收敛。全部308训练episodes/2477不同窗口；336个FP32张量、optimizer/RNG/下一更新恢复精确，teacher/readout移除后的物理动作一致，GPU及独立CPU均通过。三方法独立C0，后续各自恢复自己的2500状态，不串接彼此。

v74实际H200 GPU7156952 completed0:0/576秒，CPU7156993 completed0:0，固定4个clean训练窗口、3状态12次梯度测量。加权对齐/(动作+视频)共享梯度范数中位数：C0约5.64%、current1000约5.40%、future1000约5.43%；video/align cosine约−0.02。梯度存在，未支持严重梯度对抗解释；原始范数不等于AdamW实际参数步长，不能据4窗口认定loss平坦根因或OOD收益。[完整梯度证据](../v74_gradient_balance/findings.md)。

原预算下一阶段5000作业none7157287/current7157236/future7157180已实际提交；未来组已RUNNING，其余状态见first2500_completed.json。依首段最长5075秒，待跑两组预留按1.25×实测+600秒=6943.75秒调整到2h；已运行future保留3h。没有减少2500续段/总20k更新、重启GPU或修改原科学source；其他阶段保持较宽3h预留待实测。[具体操作](resource_5000_observed_walltime_v6.json)。

获准coc-ice/coc-gpu的L40S额外池仅用于独立只读v75 GPU7157446。固定C0及三组2500，4个旧clean训练窗口；记录真实BF16加法与FP32参考、各时间/相机/reader变化及同权重base_only动作敏感性。base_only保留原生当前与future-noise位置，不能称无未来；不改融合gain/归一化/精度，不缓存全数据hidden states，不产生训练更新或闭环。它是新GPU推理兼容/局部精度检查，非H100控制结果。[预锁方案](../v75_memory_precision/plan.json)。

新clean/OOD计分仍0，均unavailable；固定420已暴露开发案例仅在三组20k严格核验后运行。全局OOD接近clean目标未达到。C0见过libero_all；后训练仅clean LIBERO10，旧v3/v4/3278正式结果不改。以下保留历史。

---

# 三组1000步完整验证完成；梯度诊断已提交（UTC 2026-11-18T10:33:32.995291+00:00）

| 分支 | 同142窗1000步动作FM | 自身辅助loss：起点→1000步 | 辅助变化 |
|---|---:|---:|---:|
| none | 0.00435435 | 无对齐目标 | — |
| current | 0.00435195 | 0.59147943→0.59144016 | -0.0066% |
| future | 0.00434507 | 0.49528131→0.49523767 | -0.0088% |

三组动作验证基本持平。current/future目标不同，不能按辅助loss绝对值直接排名；辅助为SmoothL1+1−cosine、8reader均值，不是MSE。1000步尚无明显验证拟合进展，也不足以判断平台/训练充分，更不是OOD成功率。保留全部原始曲线，粗线仅辅助平滑。[动作/视频曲线](/path/to/shared/assets/cosmos_visual_alignment/v73_native_evaluation/progress/20261118T102100674773Z/main_losses.png) · [辅助曲线](/path/to/shared/assets/cosmos_visual_alignment/v73_native_evaluation/progress/20261118T102100674773Z/alignment_losses.png)。

目前实际主更新none/current/future=2500/2000/1823；已锁20k/组三独立C0、λ/LR/冻结范围/动作接口不改，不续训32token。新计分rollout仍0，成功率为空。

将两个1000步状态原样锁定到Shared，CPU确认336个FP32张量和optimizer step1000。只读梯度诊断GPU7156952当前RUNNING：C0future/current1000/future1000，原4个clean训练校准窗口[0,31,63,95]，分别报告action/video/weightedalignment范数与夹角，以及videoLoRA/bridge/actorLoRA子组。3状态×4窗口是12次梯度测量，不是12个独立示范。没有optimizer构造/更新或闭环，不以平坦loss预认定video主导，也不根据诊断自动改在跑三组。[锁定协议](../v74_gradient_balance/plan.json)。

首次CPU等待提交因完整读1.7GB历史source超1GB内存而OOM，旧源码/回执/日志保留；仅将等待器改为分块完整校验，实际1GB限制下峰值35MB，恢复CPU7156943完成0:0/24秒、30MB，唯一GPU回执7156952。没有GPU重启或其他项目作业修改。Shared最近实测383.683GB/400GB。C0先前见过libero_all，后训练仅clean LIBERO10、308训练/71独立validation episodes。

以下保留历史。

---

# 三组共同C0和主训练首16步已核验（UTC 2026-11-18T09:45:19.963761+00:00）

none2500已GPU/CPU完成，current/future主训练分别已有164/130个真实更新。三组独立C0的native memory/归一化动作一致性通过，完整142窗初始actionFM均0.0043386125830116905；首16个真实更新的样本、action/representation/video loss、gradnorm、λ均精确复现各自资格。全部8个实际action memory有动作梯度，对齐组辅助loss对全部8路和videoLoRA的梯度非零；GTfuture不进condition，teacher不改变RNG。[CPU核验入口](main_starts_verified.json)。

当前/未来初始辅助loss分别0.591479/0.495281，因目标不同，不能横向按loss高低排方法。初始共同真时间教师读出指标逐项一致=True。只是准入和早期训练，不说明训练充分或OOD提升。

两组原GPU7155018/7155065继续运行，首段2500、完整20k、无32-token续训。时间预留3h只改资源，不改模型/数据/权重；科学源码保持原SHA。0新增计分rollout，新clean/OOD成功率为空。以下保留历史。

---

# 当前实验入口：原生接口V-JEPA2对齐（UTC 2026-11-18T09:42:29.862898+00:00）

none主基线2500更新已完成GPU/CPU核验，验证动作FM0.00430658（起点0.00433861），暂未计分闭环。current7155018与future7155065均已分配H200，实际C0动作/784-token接口一致性通过，正在142窗初始验证，更新数独立记录。[实时进度](progress_latest.json) · [本轮报告](findings.md)。

三个同结构分支均独立从C0开始，保留原生784 memory和8层残差读取，视频/动作LoRA后训练；不是完整从头训练action head。V-JEPA2与固定语义readout只用于loss，真实未来不入动作输入。后训练仅clean LIBERO10：308训练episodes，71独立validation episodes。发布C0见过libero_all。

总计划20k/组、固定端点后420条已暴露开发rollout，clean/OOD新成功率尚为空。失败32-token分支不续训；已证实的同权重输入恢复clean5/20→20/20是接口诊断，不是对齐收益。[回归证据](../v69_native_regression/findings.md)。

GPU账户/分区按实际权限；仅按完整基线耗时和文本缓存证据减少两个原pending作业时间预留5h→3h，2500/20k步数、科学源码不变。[资源依据](resource_prompt_cache_walltime_v4.json)。共享storage cap400GB、旧结果保留；OOD接近clean的总目标仍未达到。以下是历史快照。

---

# 主基线已真实训练；其余两组仍排队（UTC 2026-11-18T08:47:56.913406+00:00）

running：none GPU7155016 已执行1575更新，覆盖308训练episodes/1569不同窗口；主模型独立C0，首16更新逐项复现资格。1000步独立142窗/71episode验证动作FM0.00435435，对应起点0.00433861，基本持平，不作为控制收益。当前首段目标2500，全预算20k，尚未完成段末恢复核验。

queued：current7155018、future7155065，受PACE实际GPU运行分钟配额约束；未修改其他项目。根据基线897真实更新、含数据读取1.13秒/步的实测，只减少本项目基线未使用时间预留5h→3h，不减少2500/20k步数，不改模型或训练设置。见resource_observed_walltime_v3.json。

评测入口发现H200内部物理double状态与旧参考有至多5.3e-14差异；RGB/proprio/指令相同。H100/8462Y+执行资源复测后，10个起点及三模型strict恢复/IPC/reset全部GPU和CPU通过，未放松检查。[实际评测预检](../v73_native_evaluation/findings.md)。

只有三组20k均独立核验后，评测接续器才会冻结实际模型SHA、逐模型20k部署并运行420开发rollout。当前新成功率为空；部署检查不算rollout，已暴露子集不称完整或未见Plus。以下保留历史。

---

# completed资格；主训练已提交（UTC 2026-11-18T07:16:11.531188+00:00）

completed：H200 GPU7154487、独立CPU全部通过，三组各16保留更新+各2恢复核验。所有336训练张量FP32、原生8路初始动作一致、真实表示/LoRA梯度、teacher/readout移除与恢复通过。λ仅按4个固定clean训练窗锁定0.016274772851950413。

queued：none7155016、current7155018、future7155065，首段目标2500；这三组主训练尚未记作完成。CPU接续器实际活跃，完整预算20k/组，分8段，逐段CPU验证及退化检查后才继续。0新增32-token续训，0新增主实验rollout。

旧native基线未通过新16步精确复用条件，故三组从共同C0独立训练。没有通过降低精确门槛硬复用旧结果。[本轮报告](findings.md)。

---

# 原生视觉接口上的固定教师读出对齐

当前阶段：独立C0的16更新资格验证；主训练尚未准入，不续训失败32-token模型。

保留旧动作DiT、784-token密集memory和零初始化8路多层残差reader。冻结V-JEPA2只提供clean真实RGB教师目标。复用已用512训练窗拟合、142独立验证窗检查的readout，但将它固定：辅助loss不能只靠projector自己拟合，必须改变动作实际使用的视频/reader表示。

三组独立从同C0开始：none无对齐；current对两latent时间槽均用当前教师；future对T0用当前、T1用[2,4,6,8]对应未来教师。相同有效mask、所有8路相同loss、相同优化器/数据/动作与视频目标。future-noise槽始终保留；真实未来只在loss，执行移除teacher和读出头。动作头主体冻结仅LoRA，不称从头训练完整head。无OOD训练、无数据增强、无动作创新量加权。

先在4个预锁clean训练窗按共享表示梯度校准单一权重，再锁给全部分支；不用OOD或验证结果选权重。资格通过并审阅后才从C0独立主训练，先20k，是否延长到50k依据固定validation和clean检查，而非默认堆步数。已有精确同契约对照优先复用；不能只因名称相同就认定可复用。

[锁定方案](experiment_plan.json) · [执行状态](STATUS.md)。本设计是本项目新适配，不称完整ARPS或AGRA复现；未来读出尚未一致优于重复当前，不预设鲁棒性会改善。
