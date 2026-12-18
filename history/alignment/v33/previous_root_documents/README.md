# 当前方向更新 · 2026-11-11

按用户要求，针对评测扰动设计的训练路线已撤下。相关 215 个独立 checkpoint 及其硬链接、快捷链接已实际删除，去重分配空间约 50.05 GiB。受影响的当前训练实现和提交脚本已删除。历史结果、录像及已有冻结源码快照保留。

当前主线为干净 LIBERO-10 上的视觉编码器对齐，复用 Cosmos／DiT4DiT、原动作专家、多层读取器及冻结 Theia／DINO 教师。纯 Theia-H8/H17 与无对齐对照、原 v3 正式模型均保留。Theia-H17 已完成 2,000 步，clean 10/10、OOD 16/30，对照为 10/10、15/30，额外控制收益证据有限。

本次清理已完成，新训练与新 rollout 均为 0。研究目标沿用此前的暂停状态。下文旧运行状态和下一步计划作为历史记录阅读。

[当前视觉对齐入口](/path/to/Conv_AI/alignment/VISUAL_ENCODER_ALIGNMENT.md) · [删除记录与逐文件哈希](/path/to/Conv_AI/alignment/cleanup_20261111/README.md)

---

UTC 2026-11-11T18:08:30.485157+00:00：v32原GPU6961324仍RUNNING，实际日志2691/5000；2500验证/三个对照全前缀完成（CPU6962887/16秒），308episode/1987窗口，三张新增图实际AI查看。目标MSE从2000下降0.7–21.8%，光学本段近乎不变，不能据此称收敛；公共FM相对增强有得有失，背景比Memory高11.26%，尚无一致优势或新控制成绩。原CPU2500观察正常完成752秒；下一3500观察CPU6962956确认RUNNING。固定5000/40/142/全40视频不变，不改参/重启/选早期点，旧正式3278/140预留不动，目标active未达。入口：[2500实测](/path/to/Conv_AI/alignment/v32/milestone2500_findings.md)。以下保留历史快照。

UTC 2026-11-11T17:51:57.397219+00:00：v32原GPU6961324仍RUNNING，实际日志2154/5000；2000验证/三个对照全前缀完成（CPU6962632/30秒），全部308episode/1987合格窗口已访问，三张新增图实际AI查看。目标MSE从1000继续下降12.3–24.5%，共同FM相对增强有得有失、背景比Memory高11.98%，没有一致优势或新控制结果。原CPU2000观察正常完成1565秒；下一2500观察CPU6962665确认RUNNING。固定5000/40/142/全40视频不变，不改参/重启/选早期点，旧正式3278/140预留不动，目标active未达。入口：[2000实测](/path/to/Conv_AI/alignment/v32/milestone2000_findings.md)。以下保留历史快照。

UTC 2026-11-11T17:24:04.428978+00:00：v32原GPU6961324仍RUNNING，实际日志1243/5000；1000验证与三个对照相同前缀CPU6962077/18秒完成，308episode/999窗口，三张新增图实际AI查看。目标MSE从500继续下降11.2–17.6%，公共FM相对增强略高0.2–0.7%、相对Memory有得有失，暂无新成功率。工具观察进程退出143已留档，GPU未受影响；现用Slurm CPU6962167监测实际2000，确认RUNNING。固定5000/40/142/全40视频不变，不改参/重启/选早期点，旧正式3278/140预留不动，目标active未达。入口：[1000实测](/path/to/Conv_AI/alignment/v32/milestone1000_findings.md)。以下保留历史快照。

UTC 2026-11-11T17:04:47.900592+00:00：v32原GPU6961324仍RUNNING，实际日志609/5000；500验证/三个对照相同前缀已完成（CPU6961732/17秒），308episode/500窗口，三张图实际AI查看。目标验证MSE相对C0各域下降7.5–36.7%，但共同动作FM仍弱于Memory、相对增强差异很小，暂无额外OOD证据。固定5000/40/142与全40视频不变；1000观察PID1457213/session90838确认存活，不改参/重启/选早期点，新rollout0，目标active未达，旧正式3278/140预留不动。入口：[500步实测](/path/to/Conv_AI/alignment/v32/milestone500_findings.md)。以下保留历史快照。

UTC 2026-11-11T16:47:59.616745+00:00：v32独立零16/正16与全部336/optimizer/RNG/下一更新恢复实际通过（421 GPU秒，CPU6961064/10秒）；原生更新后前向逐位一致。独立C0固定5000 GPU6961324已实际记录79步，前16训练字段/初始验证精确复现正16。40开发/142验证及全曲线CPU合同已实际通过，但待5000终审；新rollout0/成功率为空，不把排队算完成。保留v30负结果10/10、22/30；旧正式3278/140预留不动，目标active未达。入口：[资格与主训练实测](/path/to/Conv_AI/alignment/v32/qualification_completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T16:22:35.666189+00:00：v31两个端点×20训练窗只读梯度诊断全部终审通过，400组比较、1张图实际AI查看，0新训练/rollout，732 GPU秒。终点共享视觉参数辅助/动作+视频范数背景12.11%、光学3.97%，cosine+0.410/+0.226；仅动作参照约14.29%/11.88%，不支持普遍消失或严重冲突。不盲目放大全局λ/PCGrad。下一项仅做示范动作终点目标的资格原型，尚未训练；旧正式3278/140预留不动，目标active未达。入口：[v31完成报告](/path/to/Conv_AI/alignment/v31/completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T16:01:16.004713+00:00：v30固定5000／40新增开发／142验证及全部40案例四模型稀疏抽帧AI审阅完成；clean10/10、OOD22/30，弱于增强24/30和Memory23/30，主比较1获益3损失。0人类审阅／完整播放，全部8批逐案例回执与哈希保留；不扩展v30。累计13472 GPU秒。下一项只补当前采样动作目标的训练窗梯度强度／方向诊断，未开始新训练。旧正式3278／140预留不动，目标active未达。入口：[v30完成报告](/path/to/Conv_AI/alignment/v30/completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T15:48:48.677282+00:00：v30全部40新增开发rollout CPU6959605/48秒终审完成，clean10/10、OOD22/30（光照9/10、背景6/10、传感器7/10），弱于匹配增强24/30和Memory23/30；相对v29仅025获益1例。主比较1获益3损失净−2，净正任务0，扩展筛选未通过。全部40起点/四分片336恢复通过，8策略失败保留，基础设施错误0；CPU6959617状态COMPLETED、全部录像AI审阅未完，不续训/多seed/改参。累计13472 GPU秒含142验证；报告格式失败最小复现保留并修正，无模型/结果影响。旧正式3278/140预留不动，目标active未达。入口：[闭环结果](/path/to/Conv_AI/alignment/v30/control_completed_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:39:01.041435+00:00：v30独立142窗口/71episode验证GPU6959611完成594秒、CPU6959612完成34秒终审，原20共同313标量精确一致，0新增训练/rollout。BG动作FM比增强低3.00%，比Memory高2.36%；clean比Memory高2.55%，没有一致离线优势；新增16项采样聚合在142明确未测。闭环未终审进度39/40、分片[10, 10, 10, 9]，新成功率为空。固定CPU6959605与录像6959617继续，不改参/重跑，目标active未达。入口：[142完成报告](/path/to/Conv_AI/alignment/v30/validation142_completed_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T15:30:04.272384+00:00：v30实际5000更新完成，原GPU6957373/9235秒与CPU6957374/19秒终审通过，336参数/optimizer/RNG/下一步精确恢复，训练后native采样前向逐位一致。全5000数据与三个对照精确匹配308episodes/1987窗口，R1 CPU6957479/51秒完成3图实际AI查看；终点BG/光学FM比增强低4.46%/0.60%，比Memory高0.26%/3.42%，仍无一致优势。固定40 GPU6959601–04和142 GPU6959611实际RUNNING，新成功率为空；全部40视频CPU6959617等终审。没有重启/续训/改参，目标active未达，正式3278不重跑/预留140未运行。入口：[训练完成与曲线](/path/to/Conv_AI/alignment/v30/training_completed_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:42:59.670355+00:00：v30原GPU6957373仍RUNNING，实际日志3636/5000。3500验证/四设置相同前缀CPU6958878完成23秒，308episode/1987窗口，两图实际AI查看。相对增强BG/光学FM低3.55%/0.97%，clean/video高0.20%/0.19%；相对Memory BG/光学高1.70%/1.82%，没有一致离线优势或新控制成功率。2500→3500辅助photo小幅升0.90%，BG/光学下降，目标随策略变化。原3500观察自然退出0，不是训练结束；无需新监控或重启。固定5000→40开发/142验证继续，配置不改，目标active未达，历史3278不重跑/预留140未运行。入口：[3500实测](/path/to/Conv_AI/alignment/v30/milestone3500_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:31:24.216547+00:00：v30原GPU6957373仍RUNNING，实际3258/5000更新，未改训练。已CPU核实并复用v23/v25已完成梯度终审：旧Memory背景近正交/光学轻度负相关，不支持普遍严重冲突；DANN后期辅助比例增大，不能因早期小盲目加权。新采样目标方向仍未测，不把旧数值外推；暂不重复GPU审计或新开候选。旧只读观察PID3034332退出143、原因未知；GPU正常，已确认新只读PID3218680/session45725观察3500，无重复GPU训练。实际科学验证仍到2500，新闭环成绩为空；固定5000→40开发/142验证继续，正式3278已完成不重跑，预留140未运行，目标active未达。入口：[已有梯度证据复用](/path/to/Conv_AI/alignment/v30/existing_gradient_evidence_review.md)、[当前状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T14:12:42.318794+00:00：v30原GPU6957373仍RUNNING，实际日志2621/5000。2500验证/四设置相同前缀完成（CPU6958410/9秒），308episode/1987窗口，两图实际AI查看。相对增强背景/光学FM低1.55%/0.22%，clean/video高0.18%/0.24%；相对Memory背景高10.15%，仍无一致离线优势或新控制成绩。原2500观察自然完成，下一3500观察PID3034332/session53435经ps确认运行。固定5000/40开发/142验证不变，目标active未达，旧正式/140预留不动。入口：[2500实测](/path/to/Conv_AI/alignment/v30/milestone2500_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T13:58:26.284673+00:00：v30原GPU6957373仍RUNNING，实际日志2157/5000。2000验证/四设置前缀与全部308episode/1987合格窗口核对完成（CPU6958215/26秒），两图实际AI查看。相对增强背景/光学FM低0.65%/0.62%，clean/video高0.20%/0.26%；相对Memory背景高10.81%，仍无一致离线优势或新控制成绩。原2000观察自然完成，下一2500观察PID2840852/session44862已确认运行。固定5000/40开发/142验证不变；目标active未达，旧正式/140预留不动。入口：[2000实测](/path/to/Conv_AI/alignment/v30/milestone2000_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T13:27:56.040976+00:00：v30原GPU6957373仍RUNNING，实际日志1149/5000。1000验证/四设置前缀核对完成（CPU6957821/6秒），308episode/999窗口，两图实际AI查看。相对增强clean/videoFM高0.12%/0.66%，背景/光学仅低0.27%/0.14%；相对Memory背景高5.17%，仍无一致离线优势或新控制成功率。全40案例四模型录像CPU协议6957802/15秒完成，后续只复用旧录像/原计划40新录像，当前未抽帧。固定5000/40开发/142验证不变，目标active未达，旧正式/140预留不动。入口：[1000实测](/path/to/Conv_AI/alignment/v30/milestone1000_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T13:12:39.643686+00:00：v30原GPU6957373持续RUNNING，实际日志639/5000。500验证、四设置相同输入前缀与308episode/500窗口核对完成（CPU6957683/16秒），两图实际AI查看。相对增强clean/背景/光学FM低0.17%/0.45%/1.25%，但相对Uniform三项均高约0.7%，暂无一致优势或新闭环成功率。固定5000及40开发/142验证不变，不调参/换checkpoint。目标active未达，旧正式3278/140预留不动。入口：[500步实测](/path/to/Conv_AI/alignment/v30/milestone500_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T12:55:42.735099+00:00：v30实际20窗口机制、独立零16/正16及全部336参数/optimizer/RNG恢复均CPU通过（325+357 GPU秒）；原采样前向逐位一致。独立C0全5000 GPU6957373 RUNNING，实际日志92/5000，前16训练字段精确复现正16。固定40开发/142验证CPU协议已通过，等待5000终审，新成功率为空。CPU绘图漏导入失败8秒保留，独立R1协议23秒完成，未绘图。v29完成负结果10/10、21/30不扩展；目标active未达，旧正式/140预留不动。入口：[资格完成实测](/path/to/Conv_AI/alignment/v30/qualification_completed_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)、[v29完成报告](/path/to/Conv_AI/alignment/v29/completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T12:40:37.234146+00:00：v30只改变辅助梯度路由，主动作FM仍训练原action LoRA，336训练参数/教师/层/LR/λ/采样不变。CPU6957312实际通过；GPU6957335正在20窗口0更新检查。独立零16/正16与5000及40开发/142验证仅条件依赖已连接，尚未训练/评测，新成功率为空。v29已完成负结果10/10、21/30不扩展；目标active未达，旧正式/140预留保持不动。入口：[v30计划](alignment/v30/README.md)、[真实状态](alignment/v30/current_state.json)、[v29完成报告](/path/to/Conv_AI/alignment/v29/completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T12:32:33.697463+00:00：v29已完成5,000更新、40新增开发rollout与142独立验证，CPU终审通过，全部40案例图实际AI查看。clean10/10、OOD21/30，弱于匹配增强24/30与Memory23/30；相对增强OOD无获益、3损失，扩展筛选失败，不延长v29。新增GPU共13,615秒。下一项只验证辅助梯度路由，教师/头/LR/λ/数据不变，尚未训练。目标active未达，旧正式/140预留不动。入口：[完成报告](/path/to/Conv_AI/alignment/v29/completed_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v29/current_state.json)。以下保留历史快照。

UTC 2026-11-11T12:09:59.028396+00:00：v29固定5000真实完成，GPU6954382/9483秒与CPU6954383终审通过，全部336参数/optimizer/RNG恢复及更新后native采样逐位一致；checkpoint eea3b46f8be0。四GPU40开发6956814–17及142验证6956819实际运行，尚无完整终审成功率。原CPU绘图samples结构错误保留，独立R1 6956882/66秒完成三图实际AI查看。保持固定方法/旧正式/140预留，目标active未达。入口：[训练完成实测](/path/to/Conv_AI/alignment/v29/training_completed_findings.md)、[当前状态](/path/to/Conv_AI/alignment/v29/current_state.json)。以下保留历史快照。

UTC 2026-11-11T11:16:58.496246+00:00：v29原GPU6954382 RUNNING，实际日志3628/5000；3500验证、同数据前缀与两张CPU图实际AI查看完成（6956223/22秒）。相对增强BG动作FM低4.73%，相对Uniform BG/光学高0.45%/1.81%，仍无新闭环成功率。保持固定5000→40开发/142验证及全部录像；无重启/额外候选，旧正式/140预留不动，目标active未达。入口：[3500实测](/path/to/Conv_AI/alignment/v29/milestone3500_findings.md)、[当前状态](/path/to/Conv_AI/alignment/v29/current_state.json)。以下保留历史快照。

UTC 2026-11-11T10:47:29.236413+00:00：v29原GPU6954382 RUNNING，实际日志2650/5000；2500验证/同数据前缀与两张CPU图实际AI查看完成（6955831/11秒）。相对增强BG动作FM低3.06%，相对Uniform BG/光学高8.46%/1.06%，结果混合，尚无新闭环成功率。前2500实际覆盖308episode/1987窗口。固定5000→40开发/142验证及全部录像继续，无重启/新候选；旧正式/140预留不动，目标active未达。入口：[2500实测](/path/to/Conv_AI/alignment/v29/milestone2500_findings.md)、[当前状态](/path/to/Conv_AI/alignment/v29/current_state.json)。以下保留历史快照。

UTC 2026-11-11T10:31:51.080477+00:00：v29原GPU6954382实际RUNNING，日志2143/5000；2000验证、全部前缀输入核对和两张CPU图实际AI查看完成（CPU6955568/28秒）。相对增强clean/BG/optical动作FM低0.91%/1.72%/1.10%，相对Uniform背景高9.61%，没有一致离线优势或新闭环成绩。继续固定5000→40开发/142公共验证及全录像，不增加新候选或选早期checkpoint。旧正式/140预留不动，目标active未达。入口：[2000实测](/path/to/Conv_AI/alignment/v29/milestone2000_findings.md)、[当前状态](/path/to/Conv_AI/alignment/v29/current_state.json)。以下保留历史快照。

UTC 2026-11-11T10:01:45.237531+00:00：v29原GPU6954382仍RUNNING，实际日志1151/5000，1000验证与两张CPU图已实际AI查看。相对增强三域动作FM仅低约0.36–0.45%，相对Uniform背景高4.98%，暂无新闭环成绩或可信收益。已完成20旧窗口梯度分组只读计算；首块实际动作分析CPU6954951通过、6954979依赖连接，不新增rollout。固定5000和后续40开发/142验证继续，目标active未达，旧正式/140预留不动。入口：[本轮实测](/path/to/Conv_AI/alignment/v29/milestone1000_findings.md)、[当前状态](/path/to/Conv_AI/alignment/v29/current_state.json)。以下保留历史快照。

UTC 2026-11-11T09:44:35.767640+00:00：v29机制与零16/正16/恢复已实际CPU终审（316+523 GPU秒）；独立C0固定5000 GPU6954382实际RUNNING，日志586/5000，验证点[0, 500]。固定40开发、142离线与CPU曲线/全部录像均已资格通过并接好依赖，但新增rollout0、成功率为空。训练336范围/原生动作协议不改，采样输出目标直接影响action LoRA且增加训练成本，不能称纯视觉因果或原论文复现。GPU软上限取消，遵守Slurm与硬配额；旧正式/140预留不动，目标active未达。入口：[实际资格与链路](/path/to/Conv_AI/alignment/v29/qualification_completed_findings.md)、[当前状态](/path/to/Conv_AI/alignment/v29/current_state.json)。以下保留历史快照。

UTC 2026-11-11T09:09:43.090835+00:00：v29采样动作一致性机制已实际通过：GPU6953872/CPU6953873，316GPU秒、0更新，原4步前向/位置/完整后处理精确一致，20/20训练窗三组辅助梯度非零。训练专用标定λ0.33791；资格GPU6954138/CPU6954139正在执行独立零16与正16，5000及rollout未运行。保留原336训练范围、教师模型/动作头/层/LR/执行协议；目标改变及额外训练计算单独报告，尚无OOD收益。入口：[当前状态](/path/to/Conv_AI/alignment/v29/current_state.json)、[方法](/path/to/Conv_AI/alignment/v29/method_fidelity.md)。以下保留历史快照。

UTC 2026-11-11T08:25:13.322050+00:00：v28独立CPU诊断已完成24条已有命令回放，1,563参考状态逐步精确，24初态/终点一致，3张目标时间图实际AI查看，0新GPU/训练/策略评测。三个背景失败并非同一阶段：任务7/9未建立目标物双指接触，任务6有杯子放置与巧克力目标分歧；不是已证明的感知或未来表示因果。缺库失败168CPU秒及修订保留；总790CPU秒。下一步仅实现原4步采样动作一致性的资格原型，教师/头/层/LR不变，未提交新训练，目标active未达。入口：[完成报告](/path/to/Conv_AI/alignment/v28/completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T08:09:53.954109+00:00：v28首次CPU6953102因CPU缺少MagickWand搜索路径，在0物理步时失败（168CPU秒、0GPU）；失败源码/计划/日志保留。独立revision1复用既有库路径，资格6953193/终审6953194已提交未完成，24案例/指标/严格状态要求不变，0新策略采样。入口：[当前状态](/path/to/Conv_AI/alignment/v28/current_state.json)、[修订说明](/path/to/Conv_AI/alignment/v28/revision1/README.md)。以下保留历史快照。

UTC 2026-11-11T08:05:00.791850+00:00：v28独立CPU阶段诊断已锁定24条已有动作序列，资格6953102实际RUNNING、终审6953103等待；主阶段尚未运行，0新GPU/训练/策略采样。先逐步核对历史物理状态，再分析接近/接触/放置；不将回放重复计分。上一轮v27完整负结果保留，目标active未达，正式/140预留不动。入口：[当前状态](/path/to/Conv_AI/alignment/v28/current_state.json)、[计划](/path/to/Conv_AI/alignment/v28/README.md)。以下保留历史快照。

UTC 2026-11-11T07:48:27.581649+00:00：v27已全部完成：两组5,000更新、80新增开发rollout、两组142验证通过CPU终审，40固定视频图实际AI查看。Full Aug clean9/10、OOD20/30；Full Memory clean10/10、OOD19/30，弱于旧Aug24/30和旧Memory23/30。主配对2获益3损失，预定扩展筛选不通过；全部负结果/失败/曲线保留。CPU首块执行动作更稳定仍未改善闭环，不据此改训练。目标active未达，旧正式/140预留不动，不提交新训练；下一步用已有轨迹排查后期阶段。入口：[完成报告](/path/to/Conv_AI/alignment/v27/completed_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v27/current_state.json)。以下保留历史快照。

UTC 2026-11-11T07:09:31.258391+00:00：v27两组独立C0训练各5,000实际更新已完成（GPU各7907秒），CPU6949441终审与精确恢复通过；CPU6949541全5,000输入核对308episodes/1987窗口，四张终点图已实际AI查看。80开发rollout和两组142验证已提交，新的成功率仍为空。Memory自身clean一致性改善不等于控制收益；固定端点，不追加训练，旧正式/140预留不动，目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v27/current_state.json)、[训练完成报告](/path/to/Conv_AI/alignment/v27/training_completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T06:27:21.797667+00:00：v27两组主训练继续RUNNING（日志3638/3631步）。3,500点动作/视频与对齐/读出CPU6950961/6950962完成21/20秒，四图已实际AI查看。两组clean从2,500回落，不能把之前回升定成持续退化；新Memory相对完整增强背景FM低13.30%、光学低0.51%、clean高3.36%，仍不是OOD收益。全部原始点、相同308episodes/1987窗口保留，仍固定5,000->80开发/142验证；新成功率为空，原正式/140预留不动，目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v27/current_state.json)、[3500实测](/path/to/Conv_AI/alignment/v27/monitoring1/evidence/milestone03500/midpoint_findings_zh.md)、[曲线](/path/to/Conv_AI/alignment/v27/monitoring1/evidence/milestone03500/validation_common.png)。以下保留历史快照。

UTC 2026-11-11T06:14:17.804215+00:00：v27两组主训练RUNNING（实际日志3137/3130步）。新增纯CPU6950723完成25秒、两图实际AI查看：2,500点Memory相对完整增强的三域memory差异低41–50%，动作attention读出差异低9–16%，但clean/光学动作FM仍更差，尚无新闭环收益。这是自身moving-clean目标的域一致性诊断，不是S-VAM蒸馏/固定教师准确率；current/future、视角、逐层/cosine拆分unavailable且未补造。没有新增GPU测量/训练/rollout，保持固定5,000及后续80开发/142验证，旧正式/140预留不动，目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v27/current_state.json)、[对齐/读出曲线](/path/to/Conv_AI/alignment/v27/alignment_metrics1/evidence/milestone02500/alignment_and_readout.png)、[解释](/path/to/Conv_AI/alignment/v27/alignment_metrics1/evidence/milestone02500/learning_progress.md)。以下保留历史快照。

UTC 2026-11-11T06:04:12.984542+00:00：v27两组主训练仍RUNNING（实际日志2740/2733步）。2,500步CPU6950556完成25秒、两图已实际AI查看；Memory相对完整增强cleanFM高8.42%、光学高7.52%、背景低1.82%，clean自1,000持续回升。2,000步全部20窗口的CPU分解确认两组各5/10数据任务回升，其余下降，不能说普遍恶化。所有原始点/案例保留，继续固定5,000与80开发/142验证，不自动续10k或调教师/clip/LR；新成功率为空。旧正式/140预留不动，目标active未达。入口：[真实状态](/path/to/Conv_AI/alignment/v27/current_state.json)、[2500实测](/path/to/Conv_AI/alignment/v27/monitoring1/evidence/milestone02500/midpoint_findings_zh.md)、[曲线](/path/to/Conv_AI/alignment/v27/monitoring1/evidence/milestone02500/validation_common.png)。以下保留历史快照。

UTC 2026-11-11T05:53:52.375178+00:00：v27两组5,000主训练继续RUNNING（实际日志2346/2338步）。2,000固定验证/输入前缀CPU6950340已完成52秒，两图已实际AI查看；全部308训练episodes与1,987独立窗口已覆盖。新完整动作范围内Memory相对增强cleanFM高5.77%、光学高11.50%、背景低1.23%；两组clean由1,000步回升，不能延用早期全面改善描述。保留全部原始点，仍跑预先固定5,000与80开发/142验证；新成功率为空，不以早期点替换端点或自动续10k/调clip、LR、教师。目标active未达，旧正式/140预留不动。入口：[真实状态](/path/to/Conv_AI/alignment/v27/current_state.json)、[2000步实测](/path/to/Conv_AI/alignment/v27/monitoring1/evidence/milestone02000/midpoint_findings_zh.md)、[曲线](/path/to/Conv_AI/alignment/v27/monitoring1/evidence/milestone02000/validation_common.png)。以下为历史快照。

UTC 2026-11-11T05:32:05.300859+00:00：v27完整动作增强/Memory两组仍RUNNING（日志1497/1490步）。实际500和1000步CPU曲线、4张图AI审阅完成：1000步新组内Memory背景FM较增强低5.44%，光学高1.73%，clean几乎相同，尚非OOD收益。额外C0只读梯度GPU6949664/CPU6949665完成498GPU秒、0更新/rollout：40配对前向loss与共同336梯度精确一致，新基础参数贡献平方梯度约99.9%，解释global clip变化但非学习率/错误结论。图已实际AI查看，不改主训练或clip。80开发/142验证链路仍等待5,000终审，新成功率为空；v3正式/140预留不动，目标active未达。入口：[当前状态](/path/to/Conv_AI/alignment/v27/current_state.json)、[1000步实测](/path/to/Conv_AI/alignment/v27/monitoring1/evidence/milestone01000/midpoint_findings_zh.md)、[只读诊断](/path/to/Conv_AI/alignment/v27/gradient_probe1/completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T04:58:36.026111+00:00：v27修订1的CPU/GPU资格全部实际通过，原336参数/优化器/RNG/采样精确回归，完整动作583张量及247份FP32主权重恢复通过。两个独立C0的5,000训练6949439/6949440正在RUNNING（当前日志203/203步），80开发/142验证/图表抽帧依赖已接好，新成功率为空。动作架构和BF16协议未改；原163,073,544个基础参数解冻，配同范围无对齐对照。首次错误参数量断言导致3作业各200秒、0更新，源码/失败保留。v26完整负结果10/10 clean、21/30 OOD不扩展。目标active未达，旧正式/140预留不动。入口：[真实状态](/path/to/Conv_AI/alignment/v27/current_state.json)、[已完成资格](/path/to/Conv_AI/alignment/v27/smoke_completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T04:39:15.459357+00:00：v26已完整完成5,000训练、40开发、142验证、九设置汇总和全40固定抽帧AI审阅。Cov clean10/10、OOD21/30，弱于Aug9/10、24/30和Uniform10/10、23/30，不扩展该负结果。v27动作专家冻结范围实验CPU6949116已提交；完整BF16基础参数训练配无对齐增强/Uniform对照，GPU训练与新成功率尚无。目标active未达，旧正式和140预留不动。入口：[v26完整结果](/path/to/Conv_AI/alignment/v26/completed_findings.md)、[v27计划](/path/to/Conv_AI/alignment/v27/README.md)。以下保留历史快照。

UTC 2026-11-11T04:17:12.972994+00:00：v26协方差固定5000已实际完成并通过CPU6945764终审（7770GPU秒），336参数/optimizer/RNG恢复与native动作重复通过；全部5000输入CPU6948525匹配三对照，三张终点图已实际AI查看。40开发GPU6948533–6948536与142窗口GPU6948538正RUNNING，暂无新成功率；全40抽帧与九设置汇总等待严格结果。8个已完成设置320条只读核对/图查看已完成，均未超过Aug的24/30。旧正式/预留不动，整体目标active未达。 [真实5000训练](/path/to/Conv_AI/alignment/v26/training5000_findings.md)。以下保留历史记录。

UTC 2026-11-11T03:46:38.274804+00:00：v26协方差6945763确认RUNNING（4121/5000）；3500步CPU6947842与两图AI查看完成，clean能量已先降后回升至初始附近。新增固定7端点只读补查GPU6947801/CPU6947802完整终审（714GPU秒、零训练/rollout）：2500协方差能量高于Uniform5.83%，不支持以早期能量下降为由新增“防坍缩”训练。原计划5000→40开发/142验证保持，暂无Cov新成功率。v25三个DANN设置均负，旧结果与预留不动，整体目标active未达。 [匹配诊断结果](/path/to/Conv_AI/alignment/v26/energy_audit1/completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T03:22:20.759990+00:00：v25逆衰减完整完成5000训练、恢复、40开发、142验证、图表与全40固定抽帧AI查看，得到负结果：clean9/10、OOD23/30，匹配Aug9/10、24/30，Uniform10/10、23/30。相对固定DANN仅OOD+1但clean−1，不扩seed/续训该分支；11710 GPU秒含完整验证，旧参考不重计。独立v26协方差6945763仍RUNNING（3154/5000步），其新闭环尚未运行。整体目标active未达，旧正式与140预留不动。 [完整负结果](/path/to/Conv_AI/alignment/v25/decay1x/completed_findings.md)。以下保留历史状态。

UTC 2026-11-11T02:58:32.889477+00:00：v25逆衰减已实际完成5000及CPU6944190恢复终审（7785GPU秒）；全部5000输入匹配三对照的CPU6947030通过，三张完整loss图已AI查看。固定40开发GPU6946962–6946965与142窗口GPU6946975正RUNNING，成功率尚未产生。v26协方差6945763仍RUNNING（2209/5000步）；2000步CPU6947070与两图AI查看完成，背景FM较Aug低10.45%、较Uniform低0.121%，不是控制收益。整体目标未达，旧正式／140预留不动。

当前UTC 2026-11-11T02:27:51.384204+00:00：两项独立C0训练均RUNNING，v25衰减6944189实际4173/5000步，v26协方差6945763实际989/5000步。协方差完整142窗口／71episode验证已完成CPU6946239资格检查，图表／全40录像契约CPU6946286也已通过；实际GPU补测、闭环与图表仍待固定5000训练终审后执行，不能算完成。后续依赖已接入。暂无两方法新成功率，既有固定DANN22/30仍低于增强24/30和Uniform23/30，整体目标未达，旧正式／140预留不动。 [当前证据](/path/to/Conv_AI/alignment/v26/evidence/current_state.json)、[完整链路记录](/path/to/Conv_AI/alignment/v26/pipeline_connected_findings.md)。以下保留历史快照。

当前UTC 2026-11-11T02:13:50.079521+00:00：两种独立C0实验正在并行，v25衰减6944189实际3599/5000步；新v26协方差6945763实际429/5000步。新方法真实zero16/positive16及336参数恢复终审已完成（454 GPU秒），native40预检修订2通过并已接入full终审后调度；142验证／本方法图表仍未接入，不算完成。暂无这两种方法新成功率。旧固定DANN仍22/30低于匹配增强24/30，目标未达，原正式／140预留不动。[实际新方法报告](/path/to/Conv_AI/alignment/v26/smoke_completed_findings.md)、[当前状态](/path/to/Conv_AI/alignment/v26/evidence/current_state.json)。以下保留历史快照。

v25两种固定对齐强度均已完整完成5000步、40开发rollout及142窗口验证：clean均10/10、OOD均22/30，低于匹配增强24/30和Uniform23/30，无可信净收益。全部40案例四模型抽帧已实际AI审阅，成败交换不改变负结论。新衰减方案已通过资格测试，独立C0的GPU6944189正RUNNING（793步）；恢复→40开发→142验证→曲线／录像已连接，尚无其新成功率。GPU小时软上限取消，仍遵守Slurm与硬配额。旧正式／140预留不动。入口：[已完成结果](/path/to/Conv_AI/alignment/v25/fixed_coefficient_findings.md)、[当前状态](/path/to/Conv_AI/alignment/v25/STATUS.md)。以下保留历史快照。

v25原权重40条新开发评测已全部终审：clean10/10、OOD22/30，低于增强24/30和Uniform23/30，未过扩seed门槛。全部71验证episode/142窗口也通过，背景FM比Uniform高17.82%。3倍权重仍独立训练；下一项仅权重逆衰减，CPU已通过、GPU16+16正确性测试已提交，full5000尚未运行。旧正式／140预留不动。[当前状态](/path/to/Conv_AI/alignment/v25/STATUS.md)；[真实闭环结果](/path/to/Conv_AI/alignment/v25/evaluation/evidence/report.md)。以下保留历史快照。

v25原权重已实际完成5000并通过CPU6940026终审，342参数／双optimizer／RNG恢复及分类器移除后的动作一致性通过（7715 GPU秒）。40条开发评测6942786–6942789运行／排队，3倍权重仍独立训练；暂无新成功率。原权重终点背景验证FM比Uniform高26.80%，不选更早checkpoint或盲目续训。71episode扩展验证和预定只读梯度补测已提交。旧正式结果／140预留不动，整体目标仍active。[当前状态](/path/to/Conv_AI/alignment/v25/STATUS.md)；[真实训练曲线与报告](/path/to/Conv_AI/alignment/v25/training5000_findings.md)。以下保留历史快照。

v25最新实测：两组独立C0训练仍RUNNING（4030／2132步，固定目标各5000）。原权重3500、3倍2000验证快照及四图AI查看已完成；后者BG/光学FM较同2000步Uniform低11.42%/13.73%，clean高4.87%，不能当成功率。71episode/142window终点补测已CPU资格通过，80条新开发rollout仍待各自训练终审。旧结果、v3final及140预留不动。[当前状态](/path/to/Conv_AI/alignment/v25/STATUS.md)。以下保留历史快照。

v25当前两组C0独立5,000步训练仍由Slurm确认RUNNING（已记录3127／1276步）。已完成原权重2500／3倍1000验证快照、5张实际AI审阅图及同1000步逐窗口比较：3倍背景FM较原权重低6.59%（13/20窗口、7/10episode均值），video略高0.52%。这是离线损失，不是OOD成功率；80新开发rollout仍待训练后执行。原结果／v3final／140预留不动，目标仍active。[最新实际状态](/path/to/Conv_AI/alignment/v25/evidence/current_state.json)、[同预算比较](/path/to/Conv_AI/alignment/v25/monitoring/evidence/coefficient_pair01000_revision1/report.md)。以下保留历史快照。

当前 v25：原／3倍权重两个域对抗模型均在H100从共同C0独立训练5,000步；已实测2724／906步。直接联合计算图的零系数回归和正3倍16步smoke均终审通过（452GPU秒），原／强分支计划各40固定开发rollout，尚无新成功率。原权重2,000点已覆盖全部308episode／1,987windows；背景／光学验证FM较增强基线低12.1%／7.0%，不能当控制收益。目标仍active，v3final／140预留不使用。入口：[当前证据](/path/to/Conv_AI/alignment/v25/evidence/current_state.json)、[曲线](/path/to/Conv_AI/alignment/v25/monitoring/evidence/milestone02000/learning_progress.md)、[单因素对照](/path/to/Conv_AI/alignment/v25/strength3x/README.md)。以下保留历史快照。

v25 域对抗对齐已完成真实 H100 的零系数精确基线回归和正系数双16步 smoke，342参数／双优化器／RNG恢复、分类器移除后的原生动作一致性均通过（831 GPU秒）。独立C0的5,000步作业6940025已实际记录77步，首16步与smoke精确一致；完成终审后自动进行固定40开发评测。暂无新成功率，目标仍active。此前修正后的条件式观察诊断已完成；旧结果和预留测试不动。入口：[v25当前状态](/path/to/Conv_AI/alignment/v25/evidence/current_state.json)、[真实smoke](/path/to/Conv_AI/alignment/v25/smoke_completed_findings.md)。以下保留历史快照。

当前补充诊断已完整完成：语义可见性错误经独立重放验证并修复，20条轨迹审计后仅补跑4条受影响分支，全部终审及AI抽帧查看。条件式干净背景输入下，Uniform为7/10→8/10，Velocity为6/10→8/10；这是有特权的模拟器观察诊断，不是新方法收益。旧结果保留。v25域对抗对齐目前仅CPU数学验证通过，真实Cosmos smoke与训练尚未运行；整体目标仍active。[修正诊断](/path/to/Conv_AI/alignment/v24/semantic_visibility_fix3/completed_findings.md)。以下保留历史快照。

当前v24的40条同状态闭环诊断已实际完成、全部固定抽帧已AI查看，但发现新canonical渲染遗漏灶台亮起的视觉site状态。原策略、原正式结果和native动作复现不受影响；暂缓纯背景因果解释，正在独立版本修正并核实影响范围。[问题及证据](/path/to/Conv_AI/alignment/v24/visited_state_intervention1/evidence/semantic_visual_validity_notice.json)；[当前STATUS](/path/to/Conv_AI/STATUS.md)。以下保留历史快照，旧运行状态不是当前进度。

v24访问状态诊断的单案例资格已启动：GPU6937917、CPU终审6937918；固定task0/plus001两次重放原304步动作，对比完整305状态与同状态clean渲染。CPU微型接触复制已通过，机器人资格尚未确认；无新策略或训练。[运行入口](/path/to/Conv_AI/alignment/v24/replay_clean_qualification1/README.md)。以下保留历史快照。

v24两阶段native动作补测已实际完成：三模型240预测、输出/RNG等价及参数不变检查全部通过；三张图已AI查看，新增408 GPU秒，无训练/rollout。背景前期/后期误差较Uniform低19.6%/14.2%，但旧闭环仍21/30对23/30；目标尚未达到。下一项核实保存动作重放与同状态clean观察。[完整诊断](/path/to/Conv_AI/alignment/v24/native_stage_quality1/evidence/findings.md)。以下保留历史快照。

v24不同任务阶段的只读诊断：CPU6937432已实际通过，固定20窗口／10验证episode、四类当前输入约18MB；H100作业6937472运行中，CPU评分6937473等待。三模型共240预测，尚无补测指标；无新策略训练或闭环。原v24负结果保持。[诊断状态](/path/to/Conv_AI/alignment/v24/native_stage_quality1/evidence/current_state.json)。以下保留历史快照。

v24后续只读诊断已锁定并提交CPU资格作业6937432：三套最终模型、10独立验证episode的25%／75%窗口、四类当前输入，共240动作预测。GPU补测尚未提交，新策略训练／闭环为0；原v24负结果完整保留。[补测入口](/path/to/Conv_AI/alignment/v24/native_stage_quality1/README.md)。以下保留历史快照。

v24已完整完成并得到负结果：新方法clean10/10、OOD21/30；匹配Uniform10/10、23/30，增强9/10、24/30。相对Uniform 1新增成功／3新增失败，未通过扩seed门槛。40新增＋80参考、全40固定视频抽帧和所有曲线／控制图已终审或AI查看。整体目标仍active；下一步先核查实际native动作采样的一致性，不将离线loss改善当控制收益。[完整结果](/path/to/Conv_AI/alignment/v24/completed_findings.md)。以下保留历史快照。

v24固定5,000训练与严格恢复终审已完成（GPU6935672／CPU6935673）；全部5000输入与两个控制匹配。背景／光学验证动作FM较均匀Memory低约12.35%／4.19%，clean基本持平，video略高；尚不能推断闭环收益。40条原固定开发评测和完整曲线进入后续队列。[5,000实测](/path/to/Conv_AI/alignment/v24/recovery1/evidence/milestone5000_learning_progress.md)。以下保留历史快照。

v24恢复后已实际完成3,500步验证与不可变checkpoint；前3,500输入与两控制逐项一致，208条旧日志精确重算通过。相对均匀Memory，背景／光学action FM约低12.7%／4.6%，clean／video略高；仍无新闭环成绩。主训练继续固定5,000。[3,500实测](/path/to/Conv_AI/alignment/v24/recovery1/evidence/milestone3500_learning_progress.md)；[真实状态](/path/to/Conv_AI/alignment/v24/STATUS.md)。以下保留历史快照。

v24实际硬配额故障已恢复：原GPU6933988于约2,958步因personal300GiB硬配额失败（5100 GPU秒），旧数据完整保留。新GPU6935672从2,750完整参数／optimizer／RNG／coverage恢复，正在精确重放旧日志并继续固定5,000。活动结果与日志转共享盘；方法和40案例不变，新闭环仍0。[恢复证据](/path/to/Conv_AI/alignment/v24/recovery1/README.md)；[真实状态](/path/to/Conv_AI/alignment/v24/STATUS.md)。以下保留历史快照。

v24已实际完成2,500步中期验证与共享checkpoint：相对均匀Memory，背景／光学action FM低约11.0%／3.8%，clean基本持平，video略高。五个raw验证点保留，前2,500输入与两控制精确一致；无新闭环成绩。继续固定5,000。[中期实测](/path/to/Conv_AI/alignment/v24/monitoring/milestone2500_learning_progress.md)；[实时状态](/path/to/Conv_AI/alignment/v24/STATUS.md)。以下保留历史快照。

v24已完成2,000步原始验证与共享checkpoint；实际训练sample集合已覆盖全部1,987合格窗口／308episode，且前2,000输入与两控制精确一致。背景／光学action FM比均匀对照低约10.4%／5.2%，clean接近、video FM略高；尚无新闭环成绩。主训练继续固定5,000。[2,000步实测](/path/to/Conv_AI/alignment/v24/monitoring/milestone2000_learning_progress.md)；[真实状态](/path/to/Conv_AI/alignment/v24/STATUS.md)。以下保留历史快照。

v24已实际取得1,000步验证与checkpoint，中期图保留全部1,050个训练raw点及0/500/1000验证点并已AI查看。相对均匀对齐，clean／背景／光学动作FM略低，video FM略高；不能据此宣称OOD收益。主训练6933988继续固定5,000，新闭环仍0。[中期实测与图表](/path/to/Conv_AI/alignment/v24/monitoring/milestone1000_learning_progress.md)；[实时状态](/path/to/Conv_AI/alignment/v24/STATUS.md)。以下保留历史快照。

v24首500步已核验：训练输入／增强／video可用性与两控制完全一致，已覆盖308训练episode和500个窗口；实际500验证与共享checkpoint均已保存。背景／光学动作FM略低、clean略高，不等于OOD收益。主训练6933988继续固定5,000，当前真实进度见[STATUS](/path/to/Conv_AI/alignment/v24/STATUS.md)；新闭环仍为0。[首500步实测](/path/to/Conv_AI/alignment/v24/monitoring/first500_learning_progress.md)。全40案例的绘图／抽帧规则已在新结果前锁定并CPU资格通过。以下保留历史快照。

当前v24：CPU与真实H100双16步smoke及恢复终审均通过；独立C0的5,000更新主训练6933988运行中，终审6933989等待。40条固定开发评测的CPU资格6934000已提交、dispatch6934001等待训练终审；尚无新成功率。smoke实际517 GPU秒，只计一次。入口：[当前状态](/path/to/Conv_AI/alignment/v24/STATUS.md)、[实际smoke](/path/to/Conv_AI/alignment/v24/smoke_completed_findings.md)、[方法](/path/to/Conv_AI/alignment/v24/README.md)。GPU小时软上限取消；遵守实际Slurm，旧结果保留，整体目标仍active。以下为历史快照。

当前v24已开始：CPU正确性通过，真实H100 smoke作业6933595运行中（零新增项基线精确回归→独立C0新增动作速度一致性16步），CPU终审6933596等待；5,000主训练和新增闭环尚未运行。GPU小时软上限已取消，仍遵守实际Slurm。入口：[v24状态](/path/to/Conv_AI/alignment/v24/STATUS.md)、[方法与计划](/path/to/Conv_AI/alignment/v24/README.md)。v23完整负结果保留，整体目标仍active。以下为保留历史记录。

当前v23已完整完成：clean9/10、OOD18/30，弱于均匀Memory10/10、23/30及无对齐增强9/10、24/30。40新增rollout、142验证、只读梯度和全部40抽帧AI审阅均终审，当前配置不延长或扩seed。项目目标仍active；下一步检查动作输出一致性接口。入口：[完整负结果](/path/to/Conv_AI/alignment/v23/completed_findings.md)、[STATUS](/path/to/Conv_AI/STATUS.md)。以下保留历史快照，旧pending／running不是当前状态。

当前执行v23：只检查动作梯度权重按当前／未来两个latent时间分别归一化。smoke链已提交，5,000训练和新成功率尚无。入口：[v23 README](/path/to/Conv_AI/alignment/v23/README.md)、[真实状态](/path/to/Conv_AI/alignment/v23/current_state.json)。已完成v22结果负向，证据只读保留。

v22实际完成：独立C0 5,000更新、40新闭环+80只读参考、142窗口验证、全40三模型抽帧AI审阅均完成。Clean10/10，OOD20/30；均匀Memory为10/10、23/30，无对齐增强为9/10、24/30。无额外OOD收益，当前配置不续训或扩seed。

当前结果和证据：[completed_findings.md](/path/to/Conv_AI/alignment/v22/completed_findings.md)。下一项仅检查两个latent时间分别归一化权重，尚未运行，不能填成功率。整体目标仍未实现；v3final与预留140未使用。

当前v22实际状态（2026-11-10T11:27:12.103311+00:00）：development40_completed_strict_CPU_audit_passed。训练CPU资格通过=True；smoke整体终审完成=True；新独立C0训练实际5000/5000，终审完成=True；评测接口CPU资格=True；新闭环实际40/40，正式汇总终审=True。

[当前入口](/path/to/Conv_AI/alignment/v22/current_state.json)；[已完成v21结果](/path/to/Conv_AI/alignment/v21/completed_findings.md)。以下为保留历史快照。

当前v22实际状态（2026-11-10T11:03:45.092596+00:00）：development40_running_or_queued。训练CPU资格通过=True；smoke整体终审完成=True；新独立C0训练实际5000/5000，终审完成=True；评测接口CPU资格=True；新闭环实际0/40，正式汇总终审=False。

[当前入口](/path/to/Conv_AI/alignment/v22/current_state.json)；[已完成v21结果](/path/to/Conv_AI/alignment/v21/completed_findings.md)。以下为保留历史快照。

当前v22实际状态（2026-11-10T10:38:14.842208+00:00）：full5000_running。训练CPU资格通过=True；smoke整体终审完成=True；新独立C0训练实际4249/5000，终审完成=False；评测接口CPU资格=True；新闭环实际0/40，正式汇总终审=False。

[当前入口](/path/to/Conv_AI/alignment/v22/current_state.json)；[已完成v21结果](/path/to/Conv_AI/alignment/v21/completed_findings.md)。以下为保留历史快照。

当前v22实际状态（2026-11-10T10:23:11.078806+00:00）：full5000_running。训练CPU资格通过=True；smoke整体终审完成=True；新独立C0训练实际3641/5000，终审完成=False；评测接口CPU资格=True；新闭环实际0/40，正式汇总终审=False。

[当前入口](/path/to/Conv_AI/alignment/v22/current_state.json)；[已完成v21结果](/path/to/Conv_AI/alignment/v21/completed_findings.md)。以下为保留历史快照。

当前v22实际状态（2026-11-10T09:56:50.868667+00:00）：full5000_running。训练CPU资格通过=True；smoke整体终审完成=True；新独立C0训练实际2588/5000，终审完成=False；评测接口CPU资格=True；新闭环实际0/40，正式汇总终审=False。

[当前入口](/path/to/Conv_AI/alignment/v22/current_state.json)；[已完成v21结果](/path/to/Conv_AI/alignment/v21/completed_findings.md)。以下为保留历史快照。

当前v22实际状态（2026-11-10T09:51:22.705016+00:00）：full5000_running。训练CPU资格通过=True；smoke整体终审完成=True；新独立C0训练实际2382/5000，终审完成=False；评测接口CPU资格=True；新闭环实际0/40，正式汇总终审=False。

[当前入口](/path/to/Conv_AI/alignment/v22/current_state.json)；[已完成v21结果](/path/to/Conv_AI/alignment/v21/completed_findings.md)。以下为保留历史快照。

当前v22实际状态（2026-11-10T09:42:34.095968+00:00）：full5000_running。训练CPU资格通过=True；smoke整体终审完成=True；新独立C0训练实际2034/5000，终审完成=False；评测接口CPU资格=True；新闭环实际0/40，正式汇总终审=False。

[当前入口](/path/to/Conv_AI/alignment/v22/current_state.json)；[已完成v21结果](/path/to/Conv_AI/alignment/v21/completed_findings.md)。以下为保留历史快照。

当前v22实际状态（2026-11-10T09:32:33.575098+00:00）：full5000_running。训练CPU资格通过=True；smoke整体终审完成=True；新独立C0训练实际1651/5000，终审完成=False；评测接口CPU资格=True；新闭环实际0/40，正式汇总终审=False。

[当前入口](/path/to/Conv_AI/alignment/v22/current_state.json)；[已完成v21结果](/path/to/Conv_AI/alignment/v21/completed_findings.md)。以下为保留历史快照。

当前v22实际状态（2026-11-10T09:17:09.844601+00:00）：full5000_running。训练CPU资格通过=True；smoke整体终审完成=True；新独立C0训练实际1039/5000，终审完成=False；评测接口CPU资格=True；新闭环实际0/40，正式汇总终审=False。

[当前入口](/path/to/Conv_AI/alignment/v22/current_state.json)；[已完成v21结果](/path/to/Conv_AI/alignment/v21/completed_findings.md)。以下为保留历史快照。

当前v22实际状态（2026-11-10T09:10:04.574714+00:00）：full5000_running。训练CPU资格通过=True；smoke整体终审完成=True；新独立C0训练实际766/5000，终审完成=False；评测接口CPU资格=True；新闭环实际0/40，正式汇总终审=False。

[当前入口](/path/to/Conv_AI/alignment/v22/current_state.json)；[已完成v21结果](/path/to/Conv_AI/alignment/v21/completed_findings.md)。以下为保留历史快照。

当前v22实际状态（2026-11-10T08:50:02.702660+00:00）：full5000_running。CPU资格通过=True；smoke整体终审完成=True；新独立C0训练实际0/5000，终审完成=False；新方法闭环未运行。

[当前入口](/path/to/Conv_AI/alignment/v22/current_state.json)；[已完成v21结果](/path/to/Conv_AI/alignment/v21/completed_findings.md)。以下为保留历史快照。

当前v22实际状态（2026-11-10T08:34:08.319798+00:00）：smoke_running。CPU资格通过=True；smoke整体终审完成=False；新5000训练和闭环均未运行。

[当前入口](/path/to/Conv_AI/alignment/v22/current_state.json)；[已完成v21结果](/path/to/Conv_AI/alignment/v21/completed_findings.md)。以下为保留历史快照。

v21最新实际进度（2026-11-10T08:04:39.009308+00:00）：native_official_aug：5000/5,000、native_official_memory：5000/5,000。完整训练完成终审2/2；新增已终审闭环80条，未完成成绩保持空。

[权威状态](/path/to/Conv_AI/alignment/v21/continuation.json)；[真实smoke](/path/to/Conv_AI/alignment/v21/smoke_completed_findings.md)；[固定闭环协议](/path/to/Conv_AI/alignment/v21/evaluation/README.md)；[142端点协议](/path/to/Conv_AI/alignment/v21/validation71/README.md)。

以下为保留历史快照；旧running/pending以当前continuation为准。

v21最新实际进度（2026-11-10T07:55:07.746595+00:00）：native_official_aug：5000/5,000、native_official_memory：5000/5,000。完整训练完成终审2/2；新增已终审闭环0条，未完成成绩保持空。

[权威状态](/path/to/Conv_AI/alignment/v21/continuation.json)；[真实smoke](/path/to/Conv_AI/alignment/v21/smoke_completed_findings.md)；[固定闭环协议](/path/to/Conv_AI/alignment/v21/evaluation/README.md)；[142端点协议](/path/to/Conv_AI/alignment/v21/validation71/README.md)。

以下为保留历史快照；旧running/pending以当前continuation为准。

v21最新实际进度（2026-11-10T07:52:59.184476+00:00）：native_official_aug：5000/5,000、native_official_memory：5000/5,000。完整训练完成终审2/2；新增已终审闭环0条，未完成成绩保持空。

[权威状态](/path/to/Conv_AI/alignment/v21/continuation.json)；[真实smoke](/path/to/Conv_AI/alignment/v21/smoke_completed_findings.md)；[固定闭环协议](/path/to/Conv_AI/alignment/v21/evaluation/README.md)；[142端点协议](/path/to/Conv_AI/alignment/v21/validation71/README.md)。

以下为保留历史快照；旧running/pending以当前continuation为准。

v21最新实际进度（2026-11-10T07:28:46.894286+00:00）：native_official_aug：5000/5,000、native_official_memory：5000/5,000。完整训练完成终审2/2；新增已终审闭环0条，未完成成绩保持空。

[权威状态](/path/to/Conv_AI/alignment/v21/continuation.json)；[真实smoke](/path/to/Conv_AI/alignment/v21/smoke_completed_findings.md)；[固定闭环协议](/path/to/Conv_AI/alignment/v21/evaluation/README.md)；[142端点协议](/path/to/Conv_AI/alignment/v21/validation71/README.md)。

以下为保留历史快照；旧running/pending以当前continuation为准。

v21最新实际进度（2026-11-10T07:25:36.174237+00:00）：native_official_aug：5000/5,000、native_official_memory：5000/5,000。完整训练完成终审2/2；新增已终审闭环0条，未完成成绩保持空。

[权威状态](/path/to/Conv_AI/alignment/v21/continuation.json)；[真实smoke](/path/to/Conv_AI/alignment/v21/smoke_completed_findings.md)；[固定闭环协议](/path/to/Conv_AI/alignment/v21/evaluation/README.md)；[142端点协议](/path/to/Conv_AI/alignment/v21/validation71/README.md)。

以下为保留历史快照；旧running/pending以当前continuation为准。

v21最新实际进度（2026-11-10T07:00:01.102466+00:00）：native_official_aug：5000/5,000、native_official_memory：5000/5,000。完整训练完成终审2/2；新增已终审闭环0条，未完成成绩保持空。

[权威状态](/path/to/Conv_AI/alignment/v21/continuation.json)；[真实smoke](/path/to/Conv_AI/alignment/v21/smoke_completed_findings.md)；[固定闭环协议](/path/to/Conv_AI/alignment/v21/evaluation/README.md)；[142端点协议](/path/to/Conv_AI/alignment/v21/validation71/README.md)。

以下为保留历史快照；旧running/pending以当前continuation为准。

v21最新实际进度（2026-11-10T06:53:34.072778+00:00）：native_official_aug：5000/5,000、native_official_memory：5000/5,000。完整训练完成终审2/2；新增已终审闭环0条，未完成成绩保持空。

[权威状态](/path/to/Conv_AI/alignment/v21/continuation.json)；[真实smoke](/path/to/Conv_AI/alignment/v21/smoke_completed_findings.md)；[固定闭环协议](/path/to/Conv_AI/alignment/v21/evaluation/README.md)；[142端点协议](/path/to/Conv_AI/alignment/v21/validation71/README.md)。

以下为保留历史快照；旧running/pending以当前continuation为准。

v21最新实际进度（2026-11-10T06:14:23.781159+00:00）：native_official_aug：3831/5,000、native_official_memory：3755/5,000。完整训练完成终审0/2；新增已终审闭环0条，未完成成绩保持空。

[权威状态](/path/to/Conv_AI/alignment/v21/continuation.json)；[真实smoke](/path/to/Conv_AI/alignment/v21/smoke_completed_findings.md)；[固定闭环协议](/path/to/Conv_AI/alignment/v21/evaluation/README.md)；[142端点协议](/path/to/Conv_AI/alignment/v21/validation71/README.md)。

以下为保留历史快照；旧running/pending以当前continuation为准。

v21最新实际进度（2026-11-10T05:48:26.925679+00:00）：native_official_aug：2786/5,000、native_official_memory：2716/5,000。完整训练完成终审0/2；新增已终审闭环0条，未完成成绩保持空。

[权威状态](/path/to/Conv_AI/alignment/v21/continuation.json)；[真实smoke](/path/to/Conv_AI/alignment/v21/smoke_completed_findings.md)；[固定闭环协议](/path/to/Conv_AI/alignment/v21/evaluation/README.md)；[142端点协议](/path/to/Conv_AI/alignment/v21/validation71/README.md)。

以下为保留历史快照；旧running/pending以当前continuation为准。

v21最新实际进度（2026-11-10T05:34:42.136325+00:00）：native_official_aug：2244/5,000、native_official_memory：2170/5,000。完整训练完成终审0/2；新增已终审闭环0条，未完成成绩保持空。

[权威状态](/path/to/Conv_AI/alignment/v21/continuation.json)；[真实smoke](/path/to/Conv_AI/alignment/v21/smoke_completed_findings.md)；[固定闭环协议](/path/to/Conv_AI/alignment/v21/evaluation/README.md)；[142端点协议](/path/to/Conv_AI/alignment/v21/validation71/README.md)。

以下为保留历史快照；旧running/pending以当前continuation为准。

v21最新实际进度（2026-11-10T05:16:28.574487+00:00）：native_official_aug：1519/5,000、native_official_memory：1445/5,000。完整训练完成终审0/2；新增已终审闭环0条，未完成成绩保持空。

[权威状态](/path/to/Conv_AI/alignment/v21/continuation.json)；[真实smoke](/path/to/Conv_AI/alignment/v21/smoke_completed_findings.md)；[固定闭环协议](/path/to/Conv_AI/alignment/v21/evaluation/README.md)；[142端点协议](/path/to/Conv_AI/alignment/v21/validation71/README.md)。

以下为保留历史快照；旧running/pending以当前continuation为准。

v21最新实际进度（2026-11-10T05:11:54.935270+00:00）：native_official_aug：1333/5,000、native_official_memory：1260/5,000。完整训练终审{'native_official_aug': False, 'native_official_memory': False}；新增已终审闭环0条，未完成成绩保持空。

[权威状态](/path/to/Conv_AI/alignment/v21/continuation.json)；[真实smoke](/path/to/Conv_AI/alignment/v21/smoke_completed_findings.md)；[固定闭环协议](/path/to/Conv_AI/alignment/v21/evaluation/README.md)；[142端点协议](/path/to/Conv_AI/alignment/v21/validation71/README.md)。

以下为保留历史快照；旧running/pending以当前continuation为准。

v21最新状态（2026-11-10T04:49:32.559100+00:00）：smoke6916206/776 GPU秒与CPU6916207/50秒实际完成并终审；两组独立C0的5,000训练6916208/6916210正在更新（已读450/375步）。旧Aug16精确复现和新两组恢复/梯度通过；尚无新成功率。当前入口[v21](/path/to/Conv_AI/alignment/v21/README.md)、[smoke报告](/path/to/Conv_AI/alignment/v21/smoke_completed_findings.md)、[权威状态](/path/to/Conv_AI/alignment/v21/continuation.json)。以下为保留历史快照。

当前活动分支为[v21](/path/to/Conv_AI/alignment/v21/README.md)，CPU全部训练访问已资格通过，H100 smoke运行；v20负结果与全部40审阅已保存。当前状态见[STATUS.md](/path/to/Conv_AI/STATUS.md)。以下旧阶段快照保留。

当前状态（2026-11-10T03:53:51.453266+00:00）：v20已全部完成并终审，40新＋40旧有效开发rollout、0基础设施错误。**固定C0目标：clean10/10、OOD18/30（光照9、背景4、传感器5）；匹配Memory：9/10、21/30（9、6、6）。** OOD一增四损、净−3，不满足预先seed复核门槛，不扩这条分支。

两端点142窗口/71episode验证也实际完成，原20基线313/新模型398项标量全部精确复现。新目标clean表示更近C0，但背景距离更远；这与本次结果相符，不是单一表示机制的因果证明。

最新证据：[v20完整负结果](/path/to/Conv_AI/alignment/v20/retry1/completed_findings.md)；[当前状态](/path/to/Conv_AI/STATUS.md)。下方为保留历史，旧running状态不是当前进度。

当前状态（2026-11-10T03:38:22.204429+00:00）：v20 **5,000步训练已实际完成并恢复终审通过**，GPU6911229/10,120秒、CPU6911230/90秒；336可训练张量、完整optimizer/RNG、loss/增广、原生动作重复检查通过。完整曲线CPU6911393/22秒完成，2图实际AI查看、人类0。

目前**五个H100 GPU作业实际RUNNING**：四组固定40闭环开发案例6914966/67/68/69，以及新模型142窗口验证6914975。原40旧Memory案例复用。新结果尚未整体验证，成功率保持空；CPU主报告6914970、全部40配对录像6914974与预先priority6914973仍等待。

最新证据：[5,000完整训练报告](/path/to/Conv_AI/alignment/v20/retry1/training5000_findings.md)；[当前状态](/path/to/Conv_AI/STATUS.md)。下方历史记录中的旧running状态以当前入口为准。

当前状态（2026-11-10T03:16:36.051881+00:00）：v20 同一训练GPU6911229实际RUNNING，已读到 **4539/5,000** 次更新。旧Moving-Memory固定5,000端点的扩展验证已实际完成：**GPU6914248/541秒、CPU6914249/26秒**，71episode/142窗口，原20窗口313项标量精确复现，336可训练张量及RNG/模式/hook检查通过。

原20与扩展142的clean动作loss分别为0.02452222/0.05014764，光学为0.04359698/0.08378509；背景/视频均值反而较低，说明样本集合不同，不能称作模型时间退化。原20曲线与142端点统计分开。新Fixed-C0端点尚未验证：CPU6914298等待实际5,000恢复CPU6911230后提交；142配对CPU汇总由6914481继续调度。原40新闭环案例尚未运行，新成功率保持空。

最新证据：[基线142补测](/path/to/Conv_AI/alignment/v20/retry1/diagnostics/validation71/baseline142_completed_findings.md)；[当前状态](/path/to/Conv_AI/STATUS.md)。以下为保留历史记录，旧状态以当前为准。

当前状态（2026-11-10T03:06:22.252772+00:00）：v20 同一训练作业6911229仍在运行，实际读到 **4158/5,000** 次更新；3,500步验证已保存并检查RNG/模式/C0稳定性。相对匹配Memory基线，clean动作loss−0.408%、光学−0.076%、背景+1.566%、视频−0.127%，方向混合。固定C0目标误差0.08147228，比自身初始低16.06%，不等于控制收益。

71个保留验证episode/142窗口的输入已通过；**旧基线5,000端点只读GPU补测6914248正在运行**，CPU6914249待其终审。必须先逐项精确复现原20窗口损失，再接纳142统计。新模型端点GPU尚未提交；CPU6914298只在旧端点142验证和新模型5,000恢复两项实际终审通过后调度。原40闭环评测队列不改，目前新增有效rollout为0，新成功率保持空。

最新证据：[3,500步验证](/path/to/Conv_AI/alignment/v20/retry1/training3500_findings.md)；[权威状态](/path/to/Conv_AI/STATUS.md)。以下为保留的历史入口，旧状态以当前状态为准。

最新实际进度：v20真实2500曲线已完成并实际AI查看，差异小且混合；71episode/142窗口原生+光学输入通过，扩展模型验证not run。原完整5000 GPU6911229继续，无新闭环成绩。入口：[training2500_findings.md](alignment/v20/retry1/training2500_findings.md)、[扩展输入通过](alignment/v20/retry1/diagnostics/validation71/loader_optical_completed_findings.md)、[当前状态](STATUS.md)。

最新实际进度：v20真实2000验证完成、差异小且混合；全部71验证episode/142窗口原生缓存完成，扩展模型验证not run。完整5000训练6911229继续，无新成功率。入口：[training2000_findings.md](alignment/v20/retry1/training2000_findings.md)、[缓存完成报告](alignment/v20/retry1/diagnostics/validation71/cache_completed_findings.md)、[STATUS.md](STATUS.md)。

最新实际进度：v20真实1000验证/曲线已完成并实际AI查看，与匹配基线近乎重叠；独立5000训练6911229继续，无新闭环成绩。入口：[training1000_findings.md](alignment/v20/retry1/training1000_findings.md)、[STATUS.md](STATUS.md)。旧状态全文已归档，旧结果不改。

最新实际进度：v20固定C0分支真实500验证已完成、差异小且混合；独立5000训练继续，无新成功率。报告：[training500_findings.md](alignment/v20/retry1/training500_findings.md)，权威状态：[continuation.json](alignment/v20/continuation.json)。以下历史入口保留。

v20固定C0目标已完成真实smoke并终审（GPU6911227/940秒、CPU6911228/26秒）：原Memory16步336参数/完整optimizer/动作精确等值；新目标16步恢复、C0稳定性、原生采样与4窗口32次诊断后恢复均通过。完整5000 GPU6911229已独立C0实际RUNNING，未继承smoke；40开发未运行，新成功率空。首CUDA失败326秒保留，已完成GPU共1266秒，训练成本未定。入口[smoke报告](alignment/v20/retry1/smoke_completed_findings.md)、[当前状态](alignment/v20/continuation.json)。旧Theia17/30无收益、v3final不重跑、140预留不运行、目标未达；下方旧进度历史。

以下为保留的历史阶段记录。

v19已全部完成并审计：新低权重Theia clean10/10、OOD17/30，对Memory9/10、21/30，净OOD−4且0新增成功；旧高权重10/10、20/30。40新＋80旧有效、0基础设施错误，13新真实520失败保留；10896模型cohort＋405探针＝11301GPU秒。CPU6910196/108秒完成，2结果图AI已查看、人类0。按预先规则不扩Theia seed/不继续扫权重；下一固定C0目标单seed对照已选定、训练未提交。入口[completed_findings.md](alignment/v19/completed_findings.md)、[continuation.json](alignment/v19/continuation.json)。目标未达，v3final不重跑、140预留不运行；以下旧进度历史。 下一分支已开始实际实现：[v20固定C0对照](alignment/v20/README.md)；目前仅student/objective与CPU语法检查，driver/来源冻结/GPU训练测试待完成，尚无新GPU作业。

v18 两个5000模型和80条新开发评测已完成：Theia clean10/10、OOD18/30（增强对照18/30）；Memory＋Theia clean10/10、OOD20/30（Memory对照21/30），没有额外Theia净OOD收益。当前只读表示诊断revision2已提交CPU6907159→GPU6907160→CPU6907161，未完成。首诊断索引错误失败271GPU秒；第二次CPU调用系统Python失败、未启动GPU，均保留。已改为现有模型环境，并要求CPU实读20个原稀疏索引窗口后才启GPU。目标未达，GPU小时软上限已取消。权威入口alignment/v18/continuation_cohort_completed_diagnostic_running.json。

以下条目为保留的历史快照；旧running状态以当前权威入口为准。

v18已完整完成：两个5000新模型及80新＋80旧开发执行实际审计通过。Theia clean10/10、OOD18/30（对照18/30）；Memory＋Theia clean10/10、OOD20/30（Memory对照21/30），无额外Theia净OOD收益。目标未达，当前仅固定20窗口表示尺度／漂移诊断GPU6906839运行。入口[alignment/v18/completed_findings.md](alignment/v18/completed_findings.md)、continuation_cohort_completed_diagnostic_running.json。以下旧条目历史快照，勿重复提交已完成训练或评测。

当前v18：两完整5000训练GPU6902485/6902489继续；新80评测改为8组并行申请GPU，456来源及40重排初始观察／物理状态实际核验通过，CPU6905305等两完整训练终审再调度。旧等待CPU6903688/6904285已取消，勿重复串行评测。新成功率仍为空、goal未达。入口[alignment/v18/README.md](alignment/v18/README.md)与continuation_parallel_eval_locked_full_running.json。以下旧条目为历史快照。

当前v18：两个新Theia分支独立C0的5000步训练正在实际更新（GPU6902485/6902489），尚无新成功率；16步恢复后移除loss-only head的原生动作严格等值已真实通过。评测356来源/案例已冻结且CPU6903687通过；CPU6903688只在两完整训练实际终审后提交新80开发rollout，复用旧80组成单seed2×2。GPU小时无用户软上限，v3final不重复、140预留不运行。入口[alignment/v18/README.md](alignment/v18/README.md)、continuation_eval_locked_full_running.json。以下旧条目为历史快照。

v18实际全部zero-teacher16／semantic16 smoke及CPU终审通过：旧336参数／优化器／动作精确等值，新340张量全状态／全loss恢复通过。两条独立C0完整5000 GPU6902485/6902489已真实更新，前16步精确重放自己的semantic smoke，尚未完成／无新成功率。首16语义更新global clip较频繁已如实记录，不推断因果、不改配方。入口alignment/v18/smoke_completed_findings.md；目标未达，以下历史快照。

当前：Theia梯度校准已实际完成并终审（308GPU秒，lambda=1.741900，H17中位梯度比0.1）；学生／loss已实现，338源训练计划冻结。parity16＋semantic16 smoke作业6902483/6902487已提交（首组RUNNING、另一组排队），通过终审后才允许独立C0的5000 GPU6902485/6902489。没有新完整训练或闭环成绩。入口alignment/v18/calibration_completed_findings.md。

v17完整三seed开发结果已汇总：clean均29/30，OOD55/90→61/90（有限+6.67pp，描述区间含0），目标未达。v18冻结Theia当前教师目标2007窗口已真实完成并CPU终审（共403GPU秒，1987训练/20验证，无EP交叉）；新策略训练尚未实现或运行。入口alignment/v18/teacher_completed_findings.md、continuation_targets_completed.json；以下历史快照保留。

v17已完成240有效开发rollout：clean均29/30，OOD55/90→61/90，提升有限、目标未达。v18已提交并真实运行Theia当前帧teacher-only30窗口检查（GPU6900919，CPU前置6900918通过，后审6900920待运行），尚无新策略训练或rollout。入口alignment/v18/README.md、alignment/v17/completed_findings.md；以下历史快照保留。

v17已完成240条有效开发rollout（新160＋旧80），三seed：clean两组29/30，OOD增强55/90→memory61/90（+6.67pp；各seed+10/+6.67/+3.33pp），描述区间[-2.22,+16.67]含0，距clean仍28.89pp。主审计6899876/15秒、配对6899881/8秒完成；v17实际38550GPU秒含独立诊断。140预留未提交，目标未达。入口alignment/v17/completed_findings.md；以下历史快照保留。

v17 四个新增固定5000训练已全部COMPLETED并通过实际恢复终审；三seed全曲线CPU6896863完成17秒，辅助／扰动loss改善，clean后期方向混合。四个160开发评测GPU6899872/73/74/75已真实RUNNING，成功率尚未汇总；旧seed0的80条复用。主CPU6899876／配对CPU6899881等待原评测，140预留未提交。入口alignment/v17/training5000_findings.md；目标未达。以下历史快照保留。

v17 三 seed 的真实3500步CPU/曲线完成（6898836/110秒）：三seed光学、背景和光度动作误差及memory误差均低于匹配对照，clean差异小且方向混合；尚无新闭环结果/收敛结论。四个固定5000训练继续，原160开发评测仍待完整恢复审核，140预留未提交。入口 alignment/v17/training3500_findings.md。目标未达；以下为历史快照。

v17三seed真实2500中点CPU/曲线完成（6898274/28秒）：memory与背景/光度动作指标改善，clean/官方光学小幅差异跨seed混合，无新控制成绩/收敛结论。各2500动作更新/2429有效视频、308EP/1987窗口，六组顺序/增强像素一致。四个原定5000训练继续，新增160评测和140预留未运行。入口alignment/v17/training2500_findings.md，目标未达。以下为历史快照。

v17三seed真实2000步CPU/曲线完成（6898034/28秒）：memory误差继续降低，背景/光度动作loss低，clean/官方光学匹配优势不稳定，仍无新控制成绩。各2000更新/1940有效视频、308EP/1987窗口，六组顺序/增强像素相同。额外旧checkpoint诊断6897892/290GPU秒完成，240指标精确重现；不解释为失败因果，不改训练。四个固定5000继续，新增160评测/140保留均未运行。入口alignment/v17/training2000_findings.md。目标未达，以下历史快照保留。

v17三seed真实1000步CPU/曲线已完成（6897554/79秒）：memory误差低约4.5%–5.2%，各seed clean/光学/背景动作FM均小幅更低，视频略高；仅更一致的离线进展，无新控制收益/收敛证明。各1000更新覆盖308EP/999窗口，六组顺序/增强像素相同。四个既定5000训练继续，160评测未运行。入口alignment/v17/training1000_findings.md，目标未达。以下历史快照保留。

v17三seed真实500步验证/CPU曲线已完成（6897366，43秒），seed0只读复用：memory误差各低约1%，动作差异小且混合，seed1/2 clean略高；没有新控制收益/充分收敛证据。各500更新覆盖308示范/500窗口，六组序列/增强像素完全相同。四个固定5000训练继续，新增160评测未运行。入口alignment/v17/training500_findings.md，目标未达。以下为历史快照。

v17四组完整5000训练已真实开始更新，前16步全部精确重放各自独立C0 smoke（CPU原始log核对已保存monitoring/full_first16_CPU_replay.json）。四张H100作业6896795/6896797/6896801/6896803继续，尚未完成5000/新增160评测，success rate为空；原seed0完整80条复用。入口alignment/v17/continuation_full_prefix_passed.json。目标未达，140保留未运行。

v17四组16步smoke已实际完成并通过CPU终审（每seed636GPU秒，共1272秒；参数/全部loss恢复、锁定状态、native采样通过）。seed1/2×无对齐/memory0.1的四个独立C0固定5000训练已在四张H100并行RUNNING：6896795/6896797/6896801/6896803。新160旧开发评测尚未运行，成功率为空；seed0既有80条复用。140保留未提交，目标未达，GPU小时无用户上限。入口alignment/v17/smoke_completed_findings.md、continuation_full5000_running.json。以下为历史快照。

v17固定现有配方补训练seed1/2已冻结282源（beb2641f8016…），CPU前置6896763/条件调度6896764已提交；真实GPU状态见alignment/v17/training_jobs/。复用v16完整80条：clean10/10→9/10、OOD18/30→21/30，有限信号待跨seed复核。新160开发评测未运行，140保留未提交，目标未达，GPU小时无用户上限。入口alignment/v17/README.md。以下为历史快照。

v16完整80条旧开发已完成且通过终审：无对齐clean10/10、OOD18/30；memory对齐clean9/10、OOD21/30。OOD三增零损集中两个任务，clean损失009真实520失败，尚非稳定普遍收益，目标未达。40组A/B及60组clean/OOD初始状态精确配对；19050分配GPU秒。入口alignment/v16/completed_findings.md；下一阶段固定配置补seed1/2（尚未运行），140保留未运行。以下旧进度为历史快照。

v16两组独立C0/seed0固定5000训练已真实完成（各7661GPU秒）并通过完整恢复/native采样/CPU终审；锁定5000与恢复测试状态逐项精确相同。光学memory误差 -26.11%，光学/背景动作FM -3.63%/-4.50%，clean/video几乎相同，尚非控制收益。80旧开发GPU6895899/6895900已RUNNING，完整成功率为空，CPU6895901条件终审；140保留未运行。入口alignment/v16/training5000_findings.md。目标未达，以下为历史快照。

v16真实3500步CPU/曲线完成：memory相对同增强baseline的光学memory误差 -21.31%，光学/背景动作FM -1.12%/-4.43%，clean +0.37%，视频基本相同；仍只有有限离线差异，没有新控制成绩。各3500动作更新/3403有效videoFM，1987窗口/308训练EP，旧500/1000/2000/2500 checkpoint哈希不变。固定5000 GPU6893179/6893181继续，80开发与140保留评测未运行。入口alignment/v16/training3500_findings.md。目标未达，以下为历史快照。

v16真实2500中点验证/CPU完成：memory相对同增强baseline的clean动作FM +0.17%、光学 -0.47%、背景 -5.89%，光学memory误差 -16.89%，视频基本相同；仍是有限离线差距，无新控制成绩。各2500动作更新/2429有效videoFM，1987窗口/308训练EP，旧500/1000/2000 checkpoint哈希不变。固定5000 GPU6893179/6893181继续，80开发与140保留评测均未运行。入口alignment/v16/training2500_findings.md。目标未达，以下为历史快照。

v16真实2000步CPU/曲线完成：memory相对同增强baseline的背景/光度动作FM -6.70%/-3.95%，但clean/官方光学动作FM +0.54%/+0.49%；memory误差 -13.80%，离线结果混合、没有新控制成绩。实际各2000更新含1987窗口/308训练EP，全部50光学组合已使用，原500/1000 checkpoint哈希不变。固定5000 GPU6893179/6893181继续，80旧开发未运行；140保留清单仅只读metadata复用、不提交。入口alignment/v16/training2000_findings.md。目标未达，以下历史快照保留。

v16真实1000步验证/CPU终审与曲线已完成：memory相对增强baseline的clean动作FM -0.81%、光学动作FM -1.24%、背景动作FM -3.18%、光学memory误差 -5.17%，视频FM +0.14%；有限离线进展，非控制收益/平台期证明。实际1000访问含999窗口/308训练EP，50光学组合均已采样；两组5000 GPU6893179/6893181继续，新80开发未运行。入口alignment/v16/training1000_findings.md。目标未达，以下旧记录为历史快照。

v16两组实际500步验证与checkpoint CPU6893621终审/曲线已完成82秒：memory相对增强baseline的clean动作FM -0.28%、官方光学动作FM +0.02%、背景动作FM +0.14%、memory误差 -1.18%，暂无明显离线动作优势；不能推断控制收益/平台期。两组固定5000训练6893179/6893181继续，80新开发评测未运行、成功率为空。入口alignment/v16/training500_findings.md，目标未达。以下为历史快照。

v16两组16步smoke已真实完成并终审通过（6892917/633GPU秒、CPU6892918/18秒），参数/全部loss恢复和native动作重复精确。两组固定5000训练已独立C0在两张H100并行RUNNING：6893179/6893181；CPU6893180/82及评测调度6893183条件等待。新80开发rollout未运行，成功率为空；无GPU小时总上限。入口alignment/v16/smoke_completed_findings.md。目标未达，以下旧状态为历史快照。

v16完整训练/恢复/原生评测实现已冻结259源（1df3ce45…），CPU实际loader/preflight6892880及条件调度6892881已提交。仅通过真实16步smoke后才独立C0启动两组固定5000训练，之后最多80旧开发rollout；目前新5000模型/成功率仍为空。缓存5021条已审核，唯一配对因素为实际actor memory一致性0/.1；GPU小时无用户上限，实际PACE限制保留。入口alignment/v16/README.md。目标未达。以下历史快照保留。

最新：v15完整40开发已终审且无收益（clean9/10、OOD17/30 vs基线10/10、19/30）。v16 CPU覆盖400组与5021条配对图像缓存均已完成并终审；5000访问仍为1987真实窗口/308trainEP，50个光学family×severity组合均覆盖，10独立验证EP无训练交集。下一组官方光学增强baseline vs动作memory一致性已固定独立C0/seed0/5000预算；新模型训练/评测实现和完整source冻结尚待完成，实际GPU训练0。入口alignment/v16/cache_quality_completed.json、training_scope_plan.json、IMPLEMENTATION_NOTES.md。目标未达。以下历史快照保留。

v15完整结果已终审：光度读取对齐clean9/10、OOD17/30 vs匹配基线10/10、19/30，无净收益；历史9共同失败仍0/9，全部负结果/旧协议保留。v16已完成CPU光学覆盖400组核验（6891582，303秒），显示旧近似与官方算子不等价但不证明控制收益。下一组固定官方光学增强baseline vs动作memory一致性，均独立C0/seed0/5000预算；308训练EP/1987真实窗口重访，原head/teacher定义/LR不变。配对图像缓存CPU6892032/33/34/35实际运行，6892036条件终审；新模型训练实现/完整source freeze/GPU smoke尚待完成，实际新GPU训练0。入口alignment/v16/coverage_findings_and_decision.md和IMPLEMENTATION_NOTES.md。目标未达。以下历史快照保留。

v15已完整完成并终审：新增40有效rollout，clean9/10、OOD17/30，低于匹配光度基线10/10、19/30；两增四损、历史共同失败仍0/9，无可信净收益。真520失败保留，无重复评测；本轮5751GPU秒，旧v14共120条只读复用，v3/v4正式不改。入口alignment/v15/completed_findings.md。目标未达，下一v16只先执行官方光学覆盖CPU审计6891582（已提交，0新GPU/训练/rollout），新模型配置待证据后再定。以下历史快照保留。

v15新闭环clean10已全部完成并审计：9/10 vs匹配光度基线10/10，唯一配对损失clean_case009真实520失败，不重跑；全部起点/输入/RNG/counter/cache/actions通过。OOD16/30完成，完整成功率未知，GPU6890991继续。完整终审CPU6890992与结果图/共同失败子组CPU6891176条件等待，不新增GPU或rollout。目标未达。入口alignment/v15/evaluation/clean10_findings.md。以下为历史快照。

v15固定2000训练已完成3473GPU秒，CPU6890339终审通过114秒、336张量/优化器有限及全部恢复/native推理/覆盖检查通过，终点曲线CPU6890459完成。相对匹配2000光度基线，光度/背景动作FM低15.91%/10.80%，clean/video高0.78%/0.56%；仍非控制收益。新40开发评测GPU6890991已RUNNING初始化，报告CPU6890992等待，尚无新增成功率。旧120只复用；目标未达，GPU小时无用户上限。入口alignment/v15/training2000_findings.md。以下历史快照保留。

v15真实1000验证/CPU曲线完成：相对同预算光度基线，clean/光度/背景动作FM -5.52%/-24.36%/-16.26%，视频+1.98%；clean仅4/10任务更低，离线优势不均匀。1000步覆盖308示范/999窗口、500checkpoint哈希不变。固定2000训练6890338继续，40新开发闭环未运行、无新成功率。六个旧共同失败的CPU抽帧已完成，未发现可定位训练错误，noise50腕部哈希差异保留未知且不改协议。入口alignment/v15/training1000_findings.md。以下为历史快照。

v15真实500步共同验证已完成：相比匹配光度基线，clean/光度/背景动作FM降低6.94%/21.70%/8.70%，视频FM升高0.45%。CPU6890593曲线完成；旧12模型480记录CPU6890504核验发现9/30共同OOD失败，40起点/输入完全配对。仅离线/开发证据，固定2000训练6890338继续，新40闭环未运行、无新成功率，目标未达。入口alignment/v15/training500_findings.md。以下为历史快照。

v15最新实际进度：16步smoke6890216及CPU终审6890217完成，参数/全部loss恢复及原生动作重复检查通过。独立C0固定2000训练6890338已RUNNING；CPU6890339/6890340条件终审和提交后续40开发rollout，当前新成功率为空。旧v14三组120有效结果复用，不重跑旧正式评测；GPU小时无用户上限，目标未达。入口alignment/v15/README.md。以下为历史快照。

v15实现已冻结（219源），CPU正确性检查6890204通过；条件GPU smoke调度6890205已提交，后续独立C0固定2000步及40旧开发评测仅在实际检查通过后执行。复用v14全部120条，不重跑旧模型/正式结果。当前新成功率为空，目标未达，GPU小时无用户上限。入口alignment/v15/README.md。以下为历史记录。

v14已真实完成三模型2000步及120有效开发rollout：光度基线clean10/10、OOD19/30；背景基线9/10、18/30；背景读取对齐9/10、17/30。没有可信OOD净收益或接近clean的证据，目标未达。120条/40起点与全部恢复/source/RNG契约通过，原始失败均保留，0基础设施错误。费用21542GPU秒（仅本轮缓存/训练/评测，非全项目）。入口alignment/v14/completed_findings.md；下一项alignment/v15为缺失光度＋同一读取对齐控制，planned/not run，不重复v14。GPU小时无上限，实际PACE权限保留。以下为历史快照。

v14新真实clean开发结果：背景增强与读取对齐均9/10，十个标签相同；20有效rollout/10配对的起点、输入、counter、缓存、RNG和actions通过，各1真实520步失败保留，0基础设施错误。OOD继续，光度仍训练，完整成绩为空。当前调度见alignment/v14/RUN_PLAN.yaml与evaluation_overlap/；旧CPU6888965已取消，勿重复提交旧调度或已完成case。以下为历史快照。

v14两背景模型2000训练及完整CPU恢复终审完成（3324/3323GPU秒，各308示范/1987窗口）。对齐背景动作FM比匹配基线低20.15%，clean高16.51%，仍不是控制成绩。两组原定40案例GPU6889471/6889472已RUNNING，与光度原训练6888957重叠；仅调度修订，旧CPU6888965取消避免重复，全部196源、2000终点、40共同案例/120rollout及动作接口锁定。新完整成功率暂无，入口alignment/v14/evaluation_overlap/与training2000_background_findings.md；旧协议/结果均保留。以下为历史快照。

v14三组真实1000步共同验证已齐：背景增强比光度基线的背景动作FM低40.36%，额外读取对齐再低37.32%；对齐clean/视频相对同背景基线高3.68%/0.76%。仅为20验证窗口离线信号，不是控制成功率。三组实际1000访问完全同序列，各308训练示范/999唯一窗口；六个中间checkpoint哈希保留。2000训练仍在运行，固定120开发rollout尚未运行。入口alignment/v14/training1000_findings.md。GPU小时上限为空。以下为历史快照。

v14两背景分支真实1000步验证完成：额外对齐的背景动作FM比匹配基线低37.32%，但clean相对高3.68%；仅为20固定窗口离线证据，不是控制成功率。光度基线1000尚未获得。三组固定2000步继续，120条开发评测仍待真实训练终审；配置/终点不按中间结果改变。完整记录alignment/v14/training1000_background_findings.md，用户GPU小时上限为空。以下旧进度均为历史快照。

v14真实500步共同验证已完成：背景增强比光度基线的背景动作FM低27.04%，额外读取对齐再低17.64%（10/10任务下降），clean动作低3.48%。三组RNG/模块恢复、172/183冻结源检查通过。仅是20窗口/10验证示范的离线结果，不是控制收益；2000步三臂训练继续，120旧开发rollout尚未运行，不改配置或挑checkpoint。报告alignment/v14/training500_findings.md；用户GPU小时上限仍为空。以下均保留历史快照。

v14最新实际状态（2026-11-09）：318示范/2007窗口的新原生图像缓存已通过终审（4704GPU秒，约1.57GiB）；三组独立C0的16步smoke完成并通过精确恢复/原生采样（同一GPU作业1033秒）。三组full2000已在H100并行运行：6888957/6888959/6888961，前16更新逐值重放smoke通过。新40案例/组评测等待真实训练终审，尚无新成功率；不能把排队计完成。用户取消GPU小时上限，遵守实际Slurm与硬容量。入口alignment/v14/STATUS.md。以下旧预算等待与旧进度均为历史快照。

v13已完成：1000步独立C0训练、60新增有效开发rollout及120唯一记录四模型配对终审通过。clean/OOD：无对齐9/10、9/20；memory一致性8/10、10/20；原动作读取一致性10/10、11/20；校准9/10、10/20。校准相对无对齐OOD净+5pp，描述性区间[-10,+20]pp，无可信大幅收益，目标未达。主增量5488GPU秒，用户GPU小时上限已取消。完整报告alignment/v13/completed_findings.md；旧正式数据未重跑或覆盖。背景新路线已完成379示范CPU身份/时间核对，仍需新原生环境契约；未训练。以下保留历史快照。

v13最新实际状态（2026-11-08）：独立C0的1000步训练6886968 COMPLETED/2116GPU秒，完整参数/全部loss恢复与原生重复采样通过，CPU6886969完成36秒。固定候选30例6887480已RUNNING，CPU6887481及四模型联合CPU6887487等待依赖。已有AugOnly1000参考6887073 COMPLETED/1403GPU秒，30有效：clean9/10、OOD9/20（光照5/7、背景2/6、传感器2/7）；这是单seed暴露开发子集，不是正式测试。候选尚无完整成绩，不能报告收益。真实loss图见alignment/v13/monitoring/training_completed.json。背景原始状态CPU6887549已完成56秒：41示范/10898状态帧，33训练8验证全部通过固定时间检查，原LeRobot RGB/proprio对应仍未验证，尚未用于训练。用户GPU小时上限已取消，遵守实际Slurm权限。以下保留历史快照。

v13校准smoke6886738已COMPLETED/527GPU秒，CPU6886739完成17秒；首步H17梯度比0.001993803校准准确，336参数/优化器有限、全部loss/参数精确恢复及native重复采样通过。独立C0的1000步训练6886968已提交（初查PENDING），CPU6886969终审；成功后由CPU6886982自动提交原定30条开发评测。不要与自动协调器重复提交evaluation。用户已取消GPU小时预算限制，实际Slurm资源仍约束；尚无新1000步/闭环成绩。

用户已明确取消GPU小时预算限制：后续遵守PACE ICE实际账户/QOS/分区/文件系统权限，不再因旧5h/2h数字停下或重复询问预算。v13源码141份与原实验协议保持冻结，已提交H10016步smoke6886738及依赖CPU核验6886739，初查PENDING，不能算训练完成。原7200秒仅保留为本次现有作业的操作性计划窗口，必要时可据实测修订并保留原协议与费用；旧17944秒继续记账。入口alignment/v13/evidence/resource_policy_update.json。以下均为历史快照。

当前目标等待新增GPU预算确认：连续三次goal轮次中，同一资源依赖仍未解除；本次实查无授权文件、无新增GPU句柄、Slurm队列为空。v13 CPU必要准备已完成（141源、60旧记录/30配对及六类错误拒绝），后续真实训练/评测无法由重复CPU检查替代。原cohort实际17944秒，保守17950，锁定上限18000；请求新增最多7200秒仍待明确答复。目标未达，不标完成；新GPU smoke/full1000/30评测均NOT RUN。审计alignment/v13/orchestration/evidence/budget_blocked_audit.json。

v13 CPU后续流程已实际核验：6871975完成4秒，旧60条与30对起点复现、六类错误记录被拒绝，141源冻结及未授权提交拒绝通过。新GPU smoke/full1000/30开发评测均NOT RUN，无新增成功率或loss；新增2GPU小时答复待定，未重置原17944秒。入口alignment/v13/orchestration/CPU_findings.md。以下为历史快照。

v13单因素梯度强度校准代码与CPU前置检查已完成：127源校验、系数推导、Python/batch语法及未授权启动在Torch前拒绝均通过。系数由首样本梯度确定为0.0001573427，其余方法/数据/架构不变。GPU smoke/full1000/30新开发评测均NOT RUN；新增最多2GPU小时的预算答复待定，未提交新GPU作业。此前v12全部60条结果有效，但作业TIMEOUT；OOD11/20对10/20，目标未达。入口alignment/v13/README.md及alignment/v12/budget1000/completed_findings.md。以下为历史快照。

v12固定1000步的60/60开发rollout已有效完成，30/30起点配对通过；readout clean10/10、OOD11/20，memory clean8/10、OOD10/20。OOD2增1退、净+5pp，任务描述性区间[-10,+20]pp，未接近clean或证明可信大幅收益。GPU6870164为TIMEOUT/3261秒，但全部结果已保存，CPU6870165完成5秒；统计guard失败/修复CPU6871568完成，旧错误与日志保留，无重跑。cohort实际17944GPU秒、保守17950，低于18000，未增加预算。入口alignment/v12/budget1000/completed_findings.md。以下为历史快照。

# Cosmos 2.5 visual alignment experiments

Current executed v12: `alignment/v12/budget1000/progress.md`. Cost-only fixed1000 comparison, same C0/head and308episodes/999windows; CPU gate completed87s. Original2000 training was budget-cancelled after its durable1000 save, not completed. H100 job6870164 is RUNNING60 new paired development trials (30/model), total bound17923GPU-seconds including prior costs. No complete new robustness result; the mean validation improvement is heterogeneous. Original formal results/heldout140 remain unchanged.

Latest actual v12: smoke6869704 completed359 GPU seconds and all gradient/restore/native-sampling gates. Independent C0 full2000 job6869745 is RUNNING; fixed40 control evaluation waits on CPU gate6869749. New success rate unavailable. Slower actual node throughput triggers a pending cumulative5h→5.5h budget clarification; current allocations remain unchanged. Entry `alignment/v12/STATUS.md`.

Active independent experiment: `alignment/v12/README.md`, action-conditioned visual-readout consistency using the original action expert. Actual native CPU checks passed; one bounded H100 smoke6869704 is RUNNING. Full2000 and new control evaluation remain conditional on measured correctness/cost. No new success rate yet; prior results below remain preserved.

Latest completed evidence (2026-11-08): `alignment/reviews/20261108_completed/review.md`. Scratch-head5000 plus clean4 completed (0/4). Theia v11 completed2000 and40 development rollouts (clean9/10, OOD18/30; matched controls17/30 and19/30). Corrected diagnostic6869480 completed349GPU-seconds and reproduced all original validation aggregates. No new training/evaluation was submitted in this CPU review; unchanged Theia extension and S-VAM expansion remain deferred. Earlier paragraphs below are historical snapshots.

v11全部40有效开发rollout完成：clean9/10、OOD18/30（光照9/10、背景5/10、传感器4/10）；同增强无对齐OOD17/30、自一致性19/30。仅多一个旧自一致性也成功的光照案例，背景/传感器不优于无对齐，未见可信额外OOD收益，目标未达。80组新配对、全部reset/cache/RNG/action检查通过，13个真实520步失败、0评测基础设施错误/重跑。独立分项读出失败408GPU秒，错误只在补测索引；CPU6869422实际复现并核对20原样本/60原增强记录后，修复重试6869480已核实H100 RUNNING。原训练/40结果/协议不改。入口alignment/v11/control_completed_findings.md；错误与修复readout_retry/BUG.md。

Earlier snapshots:

v11固定2000训练与CPU终审全部完成：3795GPU秒，参数/全部loss恢复、重复推理、有限权重/source/sampler检查通过。完整曲线已生成并AI查看；终点Theia对齐1-cos0.541103，动作验证无匹配对照优势。40例开发评测6868936已核实RUNNING，无新成功率；CPU汇总6868937/任务配对6868943等待，时间视角读出6868944排在主评测后。入口alignment/v11/training2000_findings.md。

Earlier snapshots:

v11固定2000训练已COMPLETED/0:0，实际3795GPU秒；308episodes/1987windows，精确参数/全部loss恢复及重复推理通过。终点action clean/aug相对同增强无对齐+2.16%/+0.61%，无离线优势；对齐1-cos0.541103。CPU终审6868174运行后才提交40开发rollout，无新成功率。入口alignment/v11/training2000_findings.md。

Earlier snapshots:

Latest measured evidence: alignment/v11/paired1000_findings.md. TheiaAug1000 clean/aug action validation +0.25%/+0.29% against matched augmentation-only; no offline advantage or new control score. CPU1000 checkpoint finite check/plot review completed116s. Fixed2000 H100 training6868084 still RUNNING.

Earlier snapshots:

Latest execution evidence: alignment/v11/training_running_findings.md. H100 job6868084 has71 actual updates; initial losses and16-prefix fidelity passed, CPU pipeline passed, terminal gate6868174 pending. No new rollout score.

Earlier snapshots:

Active execution: v11 smoke passed699GPU-seconds; independent C0 full2000 training6868084 verified RUNNING. CPU evaluation preflight6868148 running; no new rollout score. See alignment/v11/smoke_findings.md.

Earlier snapshots:

Latest status review: alignment/training_status_review_latest.md. Baseline5000 andclean4 completed(0/4); Theia-H17 clean10/10 OOD16/30. v11smoke6867859 now COMPLETED699GPU-sec, both16-update correctness/restore arms passed; full training/evaluation not submitted. Earlier execution paragraphs are snapshots.

Active execution: alignment/v11/STATUS.md. The exactv8 augmentation recipe now pairs with frozen clean Theia targets at the action-reading H17; CPU checks passed and H100 smoke6867859 is RUNNING. No new full training/control result yet. Latest complete: alignment/v10/completed_findings.md (clean10/10,OOD16/30 equalH8); goal not achieved.

Latest complete: alignment/v10/completed_findings.md. H17 full2000 and40 fixed development trials finished; clean10/10,OOD16/30, all30 OOD labels equalH8. No large robustness gain; global goal remains active. Next isolated hypothesis is clean-teacher supervision under existing matched augmentation; no new model trained yet. Earlier text is historical.

Latest execution: alignment/v10/training2000_findings.md. H17 full2000 completed, exact restore and CPU finite gate passed; fixed40 development evaluation6867130 is running. End action validation regressed from1000; no new complete success rate. Earlier paragraphs are snapshots.

Current execution: alignment/v10/smoke_findings.md. Theia H8→H17 source-only smoke passed (602 GPU seconds), old H8 replay16 exact. Independent C0 H17 full2000 job6866481 is RUNNING; CPU gate6866515 waits before fixed40-case development evaluation. No new H17 success rate. Older paragraphs are snapshots.

Latest completed experiment:alignment/v9/completed_findings.md. Both2000-step models and80development trials completed; clean9/10 each,OOD15/30 vs16/30, no credible near-clean result. Active next experiment:alignment/v10/STATUS.md (sameTheia teacher, auxiliary H8→nativeH17 only, matchingv7 unaugmented recipe). CPUchecks passed; no new GPUtraining or control result yet. Older execution paragraphs below are historical.

The active task is defined in `Cosmos25_Alignment_Goal.md` and
`Codex_Cosmos25_SVAM_RobustWAM_AGRA.md`. Follow `STATUS.md`,
`METHOD_MAPPING.md`, and `RUN_PLAN.yaml` for actual progress.
Implementation lives in `alignment/`; the existing environments, weights and
normalization statistics in `phase1/` are reused read-only.

Storage update (2026-11-05): keep project code, environments, logs and personal
credentials in this personal workspace. Research assets/data/caches belong in
`/path/to/shared/assets/cosmos_visual_alignment`,
and checkpoints in the corresponding `checkpoints/cosmos_visual_alignment`
directory. Verified original-path symlinks preserve historical loading paths.
Migration state is recorded under `alignment/v6/evidence/storage_migration*`;
do not assume completion from the presence of a destination file. New v6 saves
route directly to shared storage through `alignment/v6/storage.py`.
The shared storage is user-authorized team storage, not a public upload target.

The newly authorized multi-depth/scratch-action-head and Theia teacher work is
tracked separately in `alignment/v6/README.md`, `alignment/v6/STATUS.md` and
`alignment/v6/RUN_PLAN.yaml`. Historical protocol files below retain their
original experiment settings; their 120GB/20GB soft limits are superseded.

The previous base diagnosis is retained below as historical context.
Previous completed experiments: `alignment/v7/completed_findings.md` covers the
5000-step scratch-head outcome, matched2000-step warm-start loss curves and120
completed development control trials. Its development results are separate from
the immutable three-seed v3 formal tables.
The matched current-RGB augmentation/memory-consistency arms completed2000
updates each and80 valid development trials: clean9/10 each,OOD17/30 versus19/30.
Full evidence and limits are in `alignment/v8/completed_findings.md`; the goal
of OOD close to retained clean performance remains unproven. A same-recipe bounded
adequacy continuation6859750 completed4000 per arm after measured-speed
budget revision, with exact restoration/inference and CPU artifact checks passed.
Its fixed80-case development evaluation6862106 completed: clean10/10 per arm,
OOD15/30 without consistency versus16/30 with it. Both arms lost OOD successes
relative to2000; the goal remains unproven. Completed report:
alignment/v8/continuation/completed_findings.md. The next isolated coverage
experiment is in alignment/v9: CPU/real-frame checks and GPU smoke passed. Both paired2000 models and exact restore/sampling checks completed;
final CPU audit passed. Fixed80 development evaluation6865025 is RUNNING, with
no completed success table yet. Full curves/report:alignment/v9/training_report.md. Smoke6859398's32 component updates/assertions were CPU-verified,
while its enclosing SlurmTIMEOUT remains recorded. The original5000 plan was not
run; all80 cases and the training recipe remain fixed. Resource evidence is in
`alignment/v8/budget_revision_after_smoke.md`.
Current state is tracked in `alignment/v8/STATUS.md`. Reserved independent
evaluation cases remain unused; historical checkpoints/results are preserved.

Preparation and diagnostic evaluation of released LIBERO-adapted Light-WAM and
DiT4DiT video backbones. That historical phase did not train alignment modules.

See `phase1/report.md` for the actual execution status. A successful download,
import, VAE reconstruction, or simulator recording is not future prediction.

All GPU work must run inside an allocated Slurm job. Resource selection must
come from this user's real Slurm associations and cluster state.
