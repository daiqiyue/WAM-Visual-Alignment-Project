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

# 两组原作业均已获GPU（UTC 2026-11-18T09:36:30.615488+00:00）

current7155018、future7155065均RUNNING，正在C0/环境加载；真实动作更新分别0/0，加载不记作完成训练。两个原jobID保持，没有重启或重复提交。时间预留仅5h→3h，训练2500/20k目标、所有科学源码与共同初始化不变；见[实测缓存/时间预留依据](resource_prompt_cache_walltime_v4.json)。none2500已GPU/CPU核验，新计分rollout仍0。以下保留历史。

---

# current已获H200；future仍排队（UTC 2026-11-18T09:33:30.325794+00:00）

current原作业7155018已RUNNING，正在C0 staging/loading，尚无优化器更新；future原7155065仍PENDING。已依据真实none2500耗时、资格重复任务1.2秒/步、主验证缓存全部10指令的源码与数据证据，仅将两待跑作业预留5h→3h，保守预计current约2.23h、future约2.61h。没有更改训练目标2500/总20k、源码、数据、精度或权重，也未重启/重复GPU任务或修改其他项目。预测有小样本局限，实际耗时单列，不把预估算作结果。[操作与预测依据](resource_prompt_cache_walltime_v4.json)。

none2500已GPU/CPU核验；新clean/OOD计分仍0。补充整理了已有验证的576条reader/时间/视角读出指标：无对齐基线的未来读出基本不变，不能据此声称对齐收益或训练充分。[原始参照](../v73_native_evaluation/progress_reports/readout_reference_latest.json)。以下保留历史。

---

# 原生接口基线首段完成；两组对齐仍排队（UTC 2026-11-18T09:18:34.713897+00:00）

completed GPU：none独立C0的2500更新，Slurm7155016实际COMPLETED0:0，4105秒；覆盖308训练episodes/2477不同窗口。GPU内336个FP32训练张量/optimizer/RNG/下一步恢复精确，移除teacher/readout后的执行动作一致。独立CPU核验已完成。current7155018、future7155065仍PENDING MaxGRESRunMinsPerUser，主训练0更新，资格16更新单列。

固定142验证窗/71episodes的动作FM：0步0.00433861，1000步0.00435435，2000步0.00434535，2500步0.00430658；相对起点-0.738%，基本持平，不能证明收敛或控制收益。原始点、100-update窗口训练均值、缺失video loss均保留，不插值或填零。[真实曲线](/path/to/shared/assets/cosmos_visual_alignment/v73_native_evaluation/progress/20261118T091358175107Z/main_losses.png)。

原两个exec元数据接续进程确实exit143、host PID消失且locks释放，具体终止原因未知。只将相同接续代码迁入独立CPU7156263；没有重启/重复GPU作业或修改科学源码、训练设置。三组仍按已锁20k端点、分段核验；不向失败32-token增加步数。未来420评测尚未运行，新clean/OOD成功率保持为空。

在任何新策略计分rollout前已锁定补充配对分析：current−none、future−none、future−current，所有正负及无变化案例保留，10任务聚类区间仅描述单seed开发样本；不能只超过退化current就宣称未来收益。[协议](../v73_native_evaluation/paired_analysis/protocol.json)。Shared最近实际测量383.289GB/400GB，保存旧结果；C0见过libero_all，后训练仅clean LIBERO10。

以下保留历史。

---

# 原生接口教师锚定：资格完成，主训练已排队

核对UTC 2026-11-18T07:16:11.531188+00:00。不是32-token续训；三个新主实验均独立从发布C0开始，不继承16步资格权重。

真实H200资格GPU7154487已COMPLETED0:0，1201秒（0.3336 GPU小时）。三组各保留16个优化器更新，另各执行2次下一步恢复核验后恢复到16步。CPU独立检查336个FP32训练张量、optimizer/RNG/下一步一致、全8路native C0 memory/action一致、移除teacher/readout执行动作一致均通过。新三组初始化、起始动作loss/视频loss/验证actionloss完全相同。

| 分支 | 资格前20窗动作FM | 资格后20窗动作FM | retained更新 |
|---|---:|---:|---:|
| none | 0.00172580 | 0.00174661 | 16 |
| current | 0.00172580 | 0.00175831 | 16 |
| future | 0.00172580 | 0.00174838 | 16 |

这里只检查数值/接口/恢复正确性；20窗资格验证不是全142窗，更不是闭环成功率或收敛证明。主训练使用71独立验证episodes的142窗，记录真实current/future、外部/腕部、全8 reader的MSE/cosine及重复当前教师/预测当前、零变化参照。

固定权重λ=0.016274772851950413，由4个预锁clean训练窗的共享表示梯度比率中位数校准一次；没有用验证或OOD选择λ。动作FM、原视频FM和AdamW学习率1e-5保持，真实未来只进loss。teacher及固定语义readout执行时删除。原动作主体冻结、LoRA微调；不称完整重训action head。

旧无对齐20k控制的初始化、参数键、数据覆盖、RNG和源代码契约匹配，但新的16步参数/optimizer/更新数值没有逐位匹配；按事先精确复用规则不准入。不能将该差异直接归因GPU或代码单一原因；旧H100结果仅作历史参考。本轮H200三组全部独立C0重训以建立共同对照，保留旧checkpoint/结果。

主预算每组20k；2500步是资源调度分段，不是只跑2500的pilot。全状态核验后续自己的上段；20k端点预先固定。验证对齐组动作FM超过同阶段none的2倍时停止自动续段以待排查，不用新OOD成绩挑参数/端点。20k后是否扩展到50k仍需验证和clean审阅，本轮接续器不会自动越过20k。

全部420开发rollout尚未运行，没有新成功率。预锁案例是已暴露LIBERO10/Long的20clean+120三视觉扰动/模型，不称完整Plus或未见final。源案例中variant_previously_exposed字段来自原v65选择时的历史快照；本轮一律按已暴露开发案例处理。

整个Shared最近真实成功扫描383.090GB/400GB；新主执行预留5GB，条件总量约388.090GB，不是实测峰值保证。checkpoint/资产/后续录像全部Shared，代码和小记录personal；保存前继续全目录核对，不删旧结果。C0发布前见过libero_all，后训练仅clean LIBERO10的308episodes；71episode validation不加入训练。

[GPU资格](qualification_completed.json) · [独立CPU准入](qualification_verified.json) · [控制复用审计](control_reuse_audit.json) · [主科学协议](main_execution_plan.json) · [实际作业](jobs.json) · [接续器状态](main_driver.json)。
