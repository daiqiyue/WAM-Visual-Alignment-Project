## 12 月 7 日 · 原始示范与实际轨迹的晚期视觉读出

冻结 DINOv2 读出仅用原始 clean 训练示范拟合。独立原始 clean 示范中，32×32 视觉残差将松爪前 8 步的水平误差从 0.946 cm 降至 0.726 cm。实际执行的同状态配对里，原示范为 0.754 cm，视觉为 0.838 cm，未达到清洁闭环准入。仅 clean 训练拟合的条件警报未触发。原动作接口与官方分数保持原样，306 个新保留案例未使用。[完整配对证据](/path/to/reports/cosmos_late_visual_residual_dec07/findings.md)

## 12 月 7 日 · 首次放置的观察重试与释放前几何

70 个独立 clean 开局里，原动作、等时等待和观察触发重试逐例相同，均为 53/70。35 对额外原轨迹回放将偏差定位到首次松爪前。7 个同示范且双方稳定抓持的严格配对中，水平误差逐对中位差 +4.23 cm，最大的分量来自物体相对手腕的位置偏移。已验明 46 条独立原始 clean 示范的 165 个验证帧，最后打开前仅用本体状态的对照误差 1.04 cm。没有新策略分数，另封存的 306 条 Plus 案例仍未评分。[回放、标签与调度凭据](/path/to/reports/cosmos_first_placement_retry_dec07/status.md)

## 12 月 7 日 · 让示范排序训练与部署使用同一种视觉几何

部署接口已通过十个 clean 开局的特征与物理签名复核。1,004/1,075 个视觉候选回放已记入日志，6/10 个分片的 603 条动作已落盘验签。排序拟合仍等待剩余四个分片。另封存了 306 个未评分案例，补齐 41 个官方资源，正在安排原物理双复位。旧开发集六策略事后上界为 239/280，对应 238/280 的目标。已重放背景抓持失败的七条存档动作，九个未抓稳目标中六个在闭合指令下两指已接近目标 2 cm。[路由上界和抓取证据](/path/to/reports/cosmos_visual_transfer_dec07/routing_headroom.md)

复用原 clean 308 示范的 1,075 对候选转移，逐案用折外 DINOv2 几何驱动同一控制器，对比过去使用真实物体坐标的排序训练。独立 clean 70 示范的 233 条有效轨迹只用于最终比较。四个 H100 作业已完成全部 308 条折外原图估计。CPU smoke 已验签原控制和 7 条视觉分支轨迹，10 个完整物理回放分片均已运行，当前没有新 Plus 分数。[实际进度与冻结协议](/path/to/reports/cosmos_visual_transfer_dec07/status.md)

## 12 月 7 日 · 组合腕部视觉校正与抓取回退

固定示范开发对照已完成，72 条新轨迹和 248 条等价复用均验签。原守卫、可换示范腕部修正和固定示范腕部修正的 OOD 分别为 220/280、215/280、220/280，三组 clean 均为 38/40。固定示范救回九条旧回归中的五条，相对原策略净增为零，未触发新留出扩评。[逐例与配对统计](/path/to/reports/cosmos_wrist_guard_dec07/donor_locked_findings.md)

封存 312 案现已全部验收，包含 762 条实际轨迹。六类主 OOD 上，原生 v184、结构匹配的 clean 均值几何、当前图像几何分别为 137/240、178/240、188/240。Clean 三组均为 38/40。相对原生 +21.25 个百分点，任务配对区间 +6.25 至 +34.58。相对结构匹配对照 +4.17 个百分点，区间 −5.83 至 +13.75。候选 OOD 与自身 clean 仍差 16.67 个百分点，未达到事先约定的 10 点目标。新面板已解封供本次分析，今后视为已看过的留出集。[正式结果与逐例证据](alignment/research_week_20261204/wrist_repair_guard/status.md)

封存的 312 案已进入最后几例验收。一个布局开局的纯物理暖机可跨机器精确复现，原 EGL 暖机额外的物理计算会使它偏离封存见证。零策略验证 7616414 仅跳过图形上下文那次额外调用，复现该案的物理见证与双相机复位，并逐字节复现两个对照的既有签名。严格 CPU 审核 7616482 通过后才由 7616483 恢复这单一案例。正式成功率保持封存。[恢复证据与作业](alignment/research_week_20261204/wrist_repair_guard/status.md)

312 案封存三臂对照已实现并提交。CPU 7615649 已绑定 32 个分片。H100 7615650 在两个已暴露开局验收三臂，真实新面板只在试跑和双相机复位资格均完成后由 7615653 启动。第一次数组提交漏传分片号，在排队时取消，未打开任何评分。该链逐臂保存可核验回执。腕部组合旧开发实验的 15 项证据已共享归档，实占 399.416 GB。[三臂执行与作业](alignment/research_week_20261204/wrist_repair_guard/status.md) · [冻结比较](alignment/research_week_20261204/wrist_repair_guard/fresh_comparison.md)

7615650 在向个人 scratch 写第二份模型 staging 回执时因配额退出，零个策略动作。恢复 7615774 已按同一清单重新验证全部 C0 文件并保存持久回执。新面板资格 7615775、评分数组 7615776 和读回 7615777 使用不变的三臂代码和封存清单。CPU 的原子归档读写检查通过。[恢复链与验收](alignment/research_week_20261204/wrist_repair_guard/status.md)

312 案现已全部完成物理双复位，八类的八个固定开局通过 H100 双相机复位。旧开局三臂试跑同时验证了原生路线的动作逐值一致和检索路线的均值几何介入。正式评分数组 7615776 的首批五个分片已获得 H100 分配。全组回执通过后才打开统计，归档作业 7615890 随汇总触发。[实际作业与证据](alignment/research_week_20261204/wrist_repair_guard/status.md)

正式评分首轮逐条核对了 32 份直接运行的动作回执，10/312 个案例的三个条件均齐备。分片 2 在任何有效评分前连续四次双相机复位不一致，已由 7615996 在其他合格节点用原清单恢复。其余分片继续运行，统计仍保持封存。[恢复与回执范围](alignment/research_week_20261204/wrist_repair_guard/status.md)

正式评测现已验签 373 份动作回执，151/312 案三臂齐备。分片 9 同样在任何评分前反复出现双相机复位差异，由 7616064 恢复。分片 1 已完成九案，只缺一个暖机哈希不一致的布局案例，由 7616132 按原物理见证换节点补跑。正式成功率保持封存。另冻结了 72 个腕部校正曾启动的旧开发案例，以固定原示范、校正动作重定位的方式做单因素对照。试跑 7616090 通过后才释放 7616091。312 案的运行清单保持不变。[新试验与原案恢复](alignment/research_week_20261204/wrist_repair_guard/status.md)

前一轮 442 条接管开发轨迹已归档，共享盘实占 399.409 GB。25 次实际接管均已物理重放，首条动作差异都在记录的接管时刻。对齐头救回的四案中，三案原轨迹也曾抓稳目标。原始 clean 示范的抓爪闭合前观测中，达到 1 cm 位移的窗口只有训练 9/485、验证 1/110。

本轮沿用已用 clean 示范校准的腕部物体定位，在检索起步时修正有依据的目标点，并保持原抓取回退规则。在同一套已暴露的 320 案上固定比较，221 案需要真实闭环，99 案的原生控制可以精确复用。CPU 7614836 与 GPU 7614837 都已完成。同案验收逐值复现原动作，两个候选开局均未触发校正。生产分片已释放，早期验签 27/221 条、实际校正 5 条。两片在评分前相机复位失败，原案恢复已提交。组合总成功率待全部完成。[上一轮完整结果](alignment/research_week_20261204/preclosure_reobserve/findings.md) · [本轮协议与实际作业](alignment/research_week_20261204/wrist_repair_guard/status.md)

旧相机轨迹触发审计混用了官方编号和策略任务编号，初版触发数已撤回，7615303 用实际指令映射重算。真实 GPU 闭环使用策略映射。已按动作前缀核对 174 条实际轨迹的 clean 示范归属。独立确认储备锁定 312 个未评分官方案例和 72 个新物理初态。布局在任务 3 和 7 缺少合格未用初态，只有 32 例。首次双复位在缺失官方资源检查处退出。7615121 按原案补齐并验签 58 份缺失依赖，共享盘实占 399.412 GB，双复位恢复作业已释放。[原案恢复记录](alignment/research_week_20261204/wrist_repair_guard/status.md) · [新初态清单](alignment/research_week_20261204/wrist_repair_guard/fresh_reservation.json)

文件配额阻断四片的完成回执，7615398 已验签保留原来的 73 条闭环。组合组 203/221 条直接结果的快照已确认 clean 为 38/40。即使余下 18 条 OOD 全成功，它最多达到 220/280，低于预设的 223/280 晋级门槛，余案仍将全部计入结果。新留出确认已锁定已有当前图像路由与抓取回退策略，对照原生 v184 和相同结构的 clean 均值几何。新物理初态双复位通过后，7615463 只核对双相机输入，当前新增独立评分为零。[晋级判定证据](alignment/research_week_20261204/wrist_repair_guard/development_promotion_bound.json) · [锁定候选与对照](alignment/research_week_20261204/wrist_repair_guard/fresh_candidate_selection.json)

组合开发闭环已全部完成并逐条验签。直接运行 221 条，复用 99 条原生控制。组合与旧策略的 clean 同为 38/40，组合 OOD 215/280 对 220/280，四例转胜、九例转败。相机净增一例，背景纹理和传感器噪声各损失三例。按十个任务重采样的描述性 95% 区间为 −4.29 至 +1.07 个百分点。配额阻断的结果汇总已在个人证据目录完成，共享归档 7615532 在运行。更正后的相机影子审计完整输出显示 8→5 次预期回退，保留了控制台证据。未写入的详细回执字段不作复原。独立初态的部分物理回执还在按原清单恢复，暂未评分。[本轮状态与物理复位安排](alignment/research_week_20261204/wrist_repair_guard/status.md)

## 12 月 7 日 · 从 clean 示范的闭爪计划安排实时重新定位

CPU 7613225 逐案复算旧诊断的 16 个提前接管时点。每案所有与原命令前缀匹配的 clean 示范，都能从自身的计划闭爪确定相同目标和时点。新方法以所选示范排定检查，在当前双相机画面重新定位该目标，比较原视觉头和闭爪前对齐的空间头。冻结了 308 条原始训练示范和 70 条独立验证示范；特征提取已运行，10 任务拟合、共享归档和旧 Plus 开发集闭环均设置真实作业依赖。现阶段没有该方法的新策略分数。[时点核验](alignment/research_week_20261204/preclosure_reobserve/timing_review.json) · [固定实验协议](alignment/research_week_20261204/preclosure_reobserve/protocol.md) · [实际作业](alignment/research_week_20261204/preclosure_reobserve/jobs.tsv)

首任务 7613201 提取 74 个清洁抓取前观测，无排除。真实拟合 7613270 在该任务的 7 条留出示范上，首帧估计、原视觉头读取当前画面、闭爪前新视觉头的平均定位误差分别为 0.44、1.18 和 0.73 cm。两种当前视觉头分别在 2 条和 0 条留出示范请求接管。全任务分片仍按原计划运行。[实测单任务拟合](alignment/research_week_20261204/preclosure_reobserve/fit_smoke.json)

十个数据分片与 7613211 全量拟合已完成。308 条原始训练示范提供 485 个时点；69 条独立验证示范提供 110 个时点，另 1 条无合法时点并计为弃权。三种定位误差为首帧 0.568 cm、原头读取当前帧 1.437 cm、闭爪前对齐头 0.717 cm。当前两组分别在 2/70 和 0/70 的 clean 示范请求接管。两种头均获准进入冻结的旧 Plus 开发比较。[全量 clean 验收](alignment/research_week_20261204/preclosure_reobserve/clean_fitting_findings.md)

旧开发集首条真实 clean 闭环通过，两组均在第 32 步重定位，不触发提前接管，且逐值复现全部原动作与成功结果。两片 CUDA 启动故障在任何评分前退出，已挂接同案恢复 7613603、7613604。其余分片陆续运行。clean 特征与权重已归档，课程共享盘实占 399.403 GB。[执行状态](alignment/research_week_20261204/preclosure_reobserve/status.md) · [共享盘回执](alignment/research_week_20261204/preclosure_reobserve/clean_shared_receipt.json)

第三片 CUDA 启动故障同样零评分。第八和第十分片随后因双相机复位校验未通过而在评分前退出，现已在各自原始渲染节点用 7613701 和 7613638 恢复原案，两片均已产出有效结果。逐条验签的中间快照为 406/442。两种新规则的 clean 均已确认 38/40。即使对齐头剩余 20 条 OOD 全部成功，也最多达到 225/280，与其 clean 仍差 14.6 个百分点。CPU 7613818 重放首个机器人初态救回案，两组均抓稳杯子，接管后第 142 步入炉、第 240 步关门。全部接管的物理核验和最终报告在固定作业链等待完整闭环结果。旧开发集结果与独立确认分开保存。[物理回执](alignment/research_week_20261204/preclosure_reobserve/physics_smoke.json) · [操作与作业记录](alignment/research_week_20261204/preclosure_reobserve/jobs.tsv)

另一条手爪相对位置规则的 clean 验证已完成。只用首帧目标和实时本体信息的对照误差为 0.568 cm，当前帧对齐头为 0.710 cm。该规则未通过预定离线门槛，未进行新闭环。[真实拟合与读出结果](alignment/research_week_20261204/preclosure_relative/findings.md)

全部 442 条新增闭环已逐条验签。三组 clean 都是 38/40。原策略、原视觉头和对齐视觉头的 OOD 分别为 220/280、220/280、222/280。对齐头相对原策略救回两例机器人初态、两例相机视角，传感器噪声回归两例，净增 0.71 个百分点。它自身的 clean–OOD 差距仍为 15.71 个百分点。完整接管物理重放和共享归档由依赖作业执行。[运行记录和配对范围](alignment/research_week_20261204/preclosure_reobserve/status.md)

## 12 月 7 日 · 真实报警时视觉有信息，现有读出仍不宜接管

持物身份拟合 7612314 已完成。用 308 条原始 clean 示范中的 2,800 帧训练，70 条独立 clean 示范的 635 帧验证中，DINOv2、本体、图像错配分别正确识别 632、589、340 帧。在具有两个不同物体类别的同任务子集，识别数为 348/351、322/351、75/351。视觉通过预定 clean 门槛，接下来按原锁定 59 个报警点测量迁移。目前还没有新增策略成功率。[逐组读出](alignment/research_week_20261204/grasp_reapproach/clean_carry_identity_findings.md) · [训练回执](alignment/research_week_20261204/grasp_reapproach/clean_carry_identity/verified.json)

7612755 完成全部 59 个固定报警点审核。DINOv2 和本体分别识别 11/16、8/16 个真空抓，分别误报 5/43、2/43 个真实持物。DINOv2 超出四个误报的门槛，未作为新控制规则。九个渲染错误的同案恢复全部通过，资产归档实占 399.380 GB。[实际迁移结果](alignment/research_week_20261204/grasp_reapproach/clean_carry_identity/transfer/verified.json) · [归档回执](alignment/research_week_20261204/grasp_reapproach/clean_carry_identity/shared_receipt.json)

复算 831 个可用搬运检查点。目标尚未到位的 92 个真空抓时刻全部属于之前的 16 案，未找到额外可由完美检测发现的失败案例，也未记录到预期目标未接触却稳定夹持另一目标的时刻。固定同一 16 案，将接管时点前移至闭爪所在动作块之前的第二个重规划边界，检验原生控制是否有更早介入的机会。验收和分片已提交，当前没有该分支的闭环分数。[物理机会证据](alignment/research_week_20261204/grasp_reapproach/clean_carry_identity_findings.md) · [新诊断锁定规则](alignment/research_week_20261204/grasp_reapproach/early_native_return.md) · [作业表](alignment/research_week_20261204/grasp_reapproach/early_native_return_jobs.tsv)

提前接管首案通过真实闭环。背景纹理 `plus_long_0076_i47` 的原控制器和第 136 步接管均超时。新分支精确复现前 64 条动作，接管后第 436 步完成任务。案例与时机均来自已暴露物理诊断，剩余 15 案仍在运行。[首案回执](alignment/research_week_20261204/grasp_reapproach/early_native_return/carry_return_GPU_7612822/plus_long_0076_i47/early_native_return/router/carry_verified.json)

7612827 已完成 16 案汇总，原策略和晚接管均 3/16，提前接管 8/16，五案由败转胜，没有回归。五个 H100 分配共 1,194 秒。首案物理重放确认第 94 步夹稳黑碗、第 174 步达到入柜条件；其余固定物理重放和共享归档已开始。原始 clean 示范中找到 523 个抓取前监督点，独立 clean 116 个，覆盖相同的 16 组任务与目标。独立确认成绩仍为 113/139 OOD 和 19/20 clean。[完成的配对诊断](alignment/research_week_20261204/grasp_reapproach/early_native_return_findings.md) · [首案物理核验](alignment/research_week_20261204/grasp_reapproach/early_native_return/physics_0_CPU_7612943/verified.json)

全部 48 条动作回放已验收，两组接管均在预定命令发生首个动作差异。五个救回案例里，三个首次建立原对照未形成的稳定双指接触，另外两个从曾抓稳却未能放好，变为成功放置。32 份动作与物理状态数组的共享归档通过独立验签，实际总占用 399.380 GB。[全部物理证据](alignment/research_week_20261204/grasp_reapproach/early_native_return/physics_verified.json) · [共享盘回执](alignment/research_week_20261204/grasp_reapproach/early_native_return/shared_receipt.json)

7612232 已核验全部 16 个物理确认空抓的成对闭环。原控制器和报警时立即回退均为 3/16，逐案零改善、零回归。该干预用模拟器接触真值选时刻，说明固定回退动作在这一小组没有收益。[成对回执](alignment/research_week_20261204/grasp_reapproach/verified_empty_return/verified.json)

59 个固定报警全部通过现场复现，其中真空抓 16 个、真实持物 43 个。DINOv2 在默认阈值识别 12/16 个真空抓、24/43 个持物，高于本体历史的 9/16 和 18/43。只用原始 clean 训练分数作保守校准后，DINOv2 仍误报 17/43 个真实持物，未达到闭环准入。为区分识别与控制，另锁定全部 16 个物理确认空抓（含三个原成功案）做真实回退诊断。使用真值只决定诊断案例，保持原前缀和同一步原生回退。7612230 已通过首案前缀校验，原策略和回退均失败。其余对照在 7612231 执行。该诊断不产生视觉策略分数。[视觉结果与校准](alignment/research_week_20261204/grasp_reapproach/contact_transfer_findings.md) · [动作机会诊断](alignment/research_week_20261204/grasp_reapproach/verified_empty_return.md)

完成原始 379 条 clean 示范的盘点。搬运阶段只有三条训练和一条验证示范包含真空抓，低于原定准入。十个物体类别却有 2,800 个训练持物时刻和 635 个独立验证持物时刻。新实验以这些帧对齐夹爪附近特征与持物类别，比较本体、DINOv2、训练图像错配三组。六个任务的特征和首片尺寸核验已通过。其余四个依次恢复，公开源限流时等待后重试。拟合 7612314 和条件 Plus 回放 7612539 使用原始划分和 clean 阈值，当前没有新策略分数。[样本盘点](alignment/research_week_20261204/grasp_reapproach/closed_contact_support_verified.json) · [持物身份对齐协议](alignment/research_week_20261204/grasp_reapproach/clean_carry_identity.md)

已有八个任务取得完整持物特征。第八个任务的 7612530 因稀疏 RGB 的 2 MiB 字节块累计触及旧传输上限退出。恢复作业 7612682 已写出全部 478 行，经核对与锁定样本逐行一致，实际读取 1,076,041,020 字节。其余两个任务沿原依赖继续执行。[错误日志](alignment/research_week_20261204/grasp_reapproach/carry-identity-recover-7612530.log) · [恢复回执](alignment/research_week_20261204/grasp_reapproach/clean_carry_identity/GPU_7612682_t7/verified.json)

个人目录元数据达到 Lustre 硬配额，导致部分分片在写回执前失败。只清理有对应完整源代码、可重新生成的 912 个 Python 字节码缓存，释放约 18 MB 和相应文件配额，随后测试写入通过。四个未完成的回退案例和四个未出齐特征的 clean 任务已重新提交，恢复脚本仍逐案检查原始文件与指令。[恢复作业表](alignment/research_week_20261204/grasp_reapproach/return_retry_jobs.tsv)

## 12 月 7 日 · 用原动作核验报警时的物理抓持

旧开发集的 138 个开局已复现原终止状态和报警。59 个首次空夹报警中，43 个在前八步仍有目标双指接触，只有 16 个没有接触且目标待完成。11 个掉抓报警中，只有两个既在连续闭夹时先抓住又失去目标接触，两案原先均失败。未达到预设 6/11 和至少三案原失败的准入门槛，7611662 未启动策略闭环。物理信息仅用于诊断，阈值来自原始 clean 示范。[物理回放](alignment/research_week_20261204/grasp_reapproach/alarm_physics_verified.json) · [闭环准入回执](alignment/research_week_20261204/grasp_reapproach/hold_return_admission.json)

已锁定这 59 个首次报警时刻，复用原始 clean 训练的本体、DINOv2 与图像错配三个接触读出。153 个原验证帧的三个输出已逐点复现。首次 H100 验收在打分前因动作与观测历史长度不一致停止，已修复为只读已执行前缀并验证逐项相同，恢复验收 7612011 待分配。剩余 58 案等待验收通过，头、阈值和 clean 训练集固定。[视觉读出规则](alignment/research_week_20261204/grasp_reapproach/contact_transfer.md) · [作业](alignment/research_week_20261204/grasp_reapproach/return_retry_jobs.tsv)

## 12 月 7 日 · 鉴别空抓后的重试与完整任务成败

原 320 案开发面板的主动重试对照已完成。两种重试在 23 案中都执行满 72 步，触发前命令与立即回退组一致。七类 OOD 成绩为立即回退 220/280、按 clean 位置重试 215/280、按 DINOv2 位置重试 213/280。两组均未救回 12 个原失败案例，分别失去 5 个和 7 个原成功。Clean 三组 38/40。69 条存档动作复现均通过。在 12 个原失败案例里，DINOv2 的 72 步抓取数由 3/12 到 7/12，整项任务成功仍为零。保持立即回到原生策略。[实跑和物理报告](alignment/research_week_20261204/grasp_reapproach/return_retry_findings.md) · [作业](alignment/research_week_20261204/grasp_reapproach/return_retry_jobs.tsv)

持续空夹检测的 clean 校准中八个角色通过。首个闭环验收复现原动作至 520 步，未出现预期触发。核对发现 Plus 案例编号与 clean 示范库使用不同的任务顺序，两个离线报警脚本以案例编号取错了示范库。原先五个持续空夹报警和三个丢失抓持报警均撤回，保留原记录供审计。按策略实际指令匹配示范库的 320 案回放已通过 7611314 独立汇总。持续空夹报警 59 次，原策略成功 44 案（含两条 clean），原失败 15 案。丢失抓持报警 11 次，原成功 5 案（含一条 clean），原失败 6 案。两项修正回放均未产生新闭环评分。原首次和后续抓取回退已用正确映射，159 案独立确认成绩保留。[错误范围](alignment/research_week_20261204/grasp_reapproach/task_identity_recheck.md) · [空夹回放](alignment/research_week_20261204/grasp_reapproach/task_id_carry_verified.json) · [掉抓回放](alignment/research_week_20261204/grasp_reapproach/task_id_hold_verified.json)

## 12 月 7 日 · 完成 159 案独立确认

之前未评分的 20 个 clean 和 139 个七类 OOD 开局全部通过配对校验。三组 clean 均为 19/20。七类 OOD 为原生 87/139、DINOv2 场景路由 111/139、加首次抓取回退 113/139。新策略相对原生 +18.7 个百分点，描述性 95% 区间 +11.4 至 +27.7。回退相对同一场景路由净增两例，均为机器人初态扰动，距离自身 clean 仍差 13.7 个百分点。修复汇总 JSON 的布尔值类型，完整 CSV 逐字节一致，零次重跑。[完整结果](alignment/research_week_20261204/first_grasp_confirmation/verified.json) · [逐案记录](alignment/research_week_20261204/first_grasp_confirmation/paired.csv)

八个已暴露视角失败案的交接画面中，本体时间模型完整判对 0/8，两种 DINOv2 读出均为 2/8。相机校正从 7 次减至 6 次假完成，仍未通过控制准入。纯 clean 双相机一致读出在 70 条验证示范中减少假完成，但角色平衡准确率由 97.58% 降至 89.87%。丢失抓持规则的八任务 clean 校准保留，旧轨迹回放的三个报警因示范库的索引错误已撤回，等待修正回放。[相机交接证据](alignment/research_week_20261204/residual_goal_readout/viewpoint_readout_verified.json) · [映射修正](alignment/research_week_20261204/grasp_reapproach/task_identity_recheck.md)

## 12 月 7 日 · 159 个独立开局进入评分

全部 159 个开局通过双复位。两案 H100 相机 smoke 7609548 通过并发送零条策略动作。十个任务分片 7609549–7609558 已实际分配，7609559 等固定面板完成后汇总。后续抓取回退在 320 个旧开发开局的因果回放中触发四次，覆盖三条原失败和一条原成功。四案锁定并开始实跑，结果尚未核验。[独立面板进度](alignment/research_week_20261204/first_grasp_confirmation/status.md) · [后续抓取进度](alignment/research_week_20261204/later_grasp_gate/status.md)

对旧开发面板上三组都失败的 45 个开局，复用实际动作的物理回放定位放置目标。使用首次回退的策略后，28 案至少有一个未完成目标没有持续双指夹持，其中 24 案的所有未完成目标都落在这个阶段。另有 12 案的所有未完成目标都已夹持并移动至少 2 cm，但目标条件从未达成。同一案例可有多个目标，数字用于安排下一轮控制诊断。[逐目标回执](alignment/research_week_20261204/first_grasp_gate/residual_stage_readback.json)

为区分抓取方向误差是否来自两指标签的符号，将目标改为不分正负的夹爪轴。在 276 条原始 clean 示范拟合并验证 59 条独立示范，双相机 DINOv2 平均误差 33.18°，本体与阶段 27.84°，旧视觉拟合重算为 33.79°。方向读出未通过 clean 准入。独立面板任务 7 和 8 各在出分前遇到 RGB 双复位不一致，各自零策略轨迹，已排除出错节点并用 7609905、7609906 接上原汇总依赖。[方向对照](alignment/research_week_20261204/grasp_frame/axis_alignment_findings.md) · [独立复验恢复](alignment/research_week_20261204/first_grasp_confirmation/status.md)

后续抓取四案已完整核验。旧开发面板七类 OOD 从 219/280 到 220/280，clean 同为 38/40。唯一转胜是传感器噪声案。两条机器人初态失败留在分母，原成功案保住。独立 159 案保留原首次回退模型，任务 7 的有问题开局拆出后已通过两个视角复位并完成，另 14 案继续执行。[四案报告](alignment/research_week_20261204/later_grasp_gate/findings.md) · [独立复验](alignment/research_week_20261204/first_grasp_confirmation/status.md)

## 12 月 7 日 · 首次抓取回退物理复盘与剩余差距

全部 23 个切换案例复现原评分。10 个救回的任务中，7 个在切换后才第一次稳住至少一个原先漏掉的物体。现有三种已实测策略的事后合计覆盖为 235/280，仍比与 95% clean 相差 10 个百分点的门槛 238/280 少 3 例。45 个三组均失败的开局中，视角、背景纹理与机器人初态占 36 个。[逐案物理复盘](alignment/research_week_20261204/first_grasp_gate/physical_CPU_7609209/verified.json) · [覆盖核验](alignment/research_week_20261204/first_grasp_gate/residual_coverage.json)

同轨迹早期 DINOv2 模板在 45 对独立 clean 阶段图像上的定位误差为 1.939 cm，同结构当前帧为 1.938 cm。44 对有错配参照的案例也没有改善，未进入 Plus。独立复验方面，首片 32 个开局已通过双复位，所缺的 27 个官方场景文件已校验安装并归档。剩余 127 个开局进入复位核验队列。[时序视觉结果](alignment/research_week_20261204/landmark_temporal_memory/findings.md) · [复验状态](alignment/research_week_20261204/first_grasp_confirmation/status.md)

## 12 月 7 日 · 首次抓取回退完成全部开发闭环

320 个已曝光 Long 开局的同起点比较已核验。23 条新闭环与 297 条原动作复用得到七类 OOD 219/280 对原路由 209/280，十例转胜、零转败，clean 同为 38/40。物体布局增加四胜，视角仅增加一胜。与 clean 仍差 16.8 个百分点。共享归档后用量为 399,353,590,272 字节。独立复验的 159 个官方开局已锁定，原始物理状态 39 个，布局少一案。当前正在按清单补齐资产与验收复位，独立计分为零。[开发总结果](alignment/research_week_20261204/first_grasp_gate/findings.md) · [共享回执](alignment/research_week_20261204/first_grasp_gate/shared_receipt.json) · [独立复验状态](alignment/research_week_20261204/first_grasp_confirmation/status.md)

同物体跨任务共用 DINOv2 定位权重的 clean 筛选已完成。在独立验证的 56 条示范里，受影响目标的平均误差从同结构逐任务的 1.802 cm 增到 1.908 cm。按事先定下的门槛，此路径保持离线。[视觉读出结果](alignment/research_week_20261204/shared_object_alignment/findings.md)

## 12 月 7 日 · 四批闭环复核与传感续控结果

同一固定权重在四批相互独立的官方 Long 初态上，场景对齐路由相对原生的六类视觉和物理 OOD 成绩为 446/600 对 356/600，净增 15.0 个百分点，十任务描述区间 +7.3 至 +23.5。Clean 为 96/100 对 97/100。路由距自己的 clean 仍差 21.7 个百分点。背景与噪声的收益最大，物体布局减少 12 个成功。[四批证据](alignment/research_week_20261204/paper_evidence/four_panel_findings.md)

固定的相机开发对照 60 案全部核验。相机配准原策略、传感续控、加空抓守门的续控都为 clean 19/20，视角分别为 30/40、30/40、31/40。守门修复一例传感续控回归并保留原来救回的一例，另两条实际改变的轨迹仍失败。[60 案核验](alignment/research_week_20261204/guarded_continuation/direct_full_verified.json) · [完整物理回放](alignment/research_week_20261204/sensor_continuation/physics_CPU_7608287/verified.json)

## 12 月 7 日 · 首次抓取回退通过独立 clean 筛选

首次抓取回退的开度阈值来自 308 条原始 clean 训练示范，其中 270 条提供可用的首次抓取校准事件。70 条独立 clean 验证示范里，7 项任务通过预定部署门槛，覆盖 49 条含确认抓取的示范，其间无误回退。320 个已暴露 Long 开局的存档前缀核对识别出 23 次 OOD 切换，clean 无触发。完成的闭环分数见本页首项。[实验状态](alignment/research_week_20261204/first_grasp_gate/status.md) · [覆盖上界](alignment/research_week_20261204/first_grasp_gate/opportunity_bounds.json)

## 12 月 7 日 · 提前回退直接闭环和完整 clean 地标对照

按原始 clean 示范定下的空抓监测在唯一启用的新案例中第 400 步回退。真实闭环逐值复现无守门续控的前 400 步，最终第 514 步成功；原续控第 520 步超时。原策略这案原来已能成功，仍按相同视角面板继续核对整体表现。[闭环配对核验](alignment/research_week_20261204/guarded_continuation/status.md)

十任务的 70 条独立 clean 示范验证完成。新后段地标在同一当前观测上优于首帧训练的读出（1.53 cm 对 2.26 cm），冻结首帧估计整体为 1.44 cm。部分完成状态下，新后段模型相对冻结首帧的误差差为 −0.12 cm，未达预定部署门槛。[十任务独立验证](alignment/research_week_20261204/late_landmarks/status.md)

## 12 月 7 日 · 传感续控进入直接开发评测

六条官方配对小批已独立核验。Clean 两组均 2/2 并逐值复现原动作，视角案例原策略 4/4、传感续控 3/4。唯一启用新动作的案例进入抓取片段后超时。余下固定五片已启动，保留真实回归，无新增 Plus 训练数据。[传感续控与队列](alignment/research_week_20261204/sensor_continuation/status.md)

另训练任务进行中使用的 clean 地标读出。首任务的五条验证示范上，目标 XY 误差由原第一帧的 7.08 cm、同当前帧原读出的 6.78 cm 到后段训练的 6.05 cm。两厘米内比例在三组均为 80%。未将其作为整体收益，剩余任务沿原划分运行。[clean 地标协议和结果](alignment/research_week_20261204/late_landmarks/status.md)

## 12 月 7 日 · 剩余子目标读出与物理续控诊断已完成

原始 clean 数据的 4,536 帧全部通过物理对齐核验。308 条训练示范、70 条独立验证示范。本体时间、固定图像网格、接收区对齐读出的谓词平衡准确率分别为 91.85%、97.58%、96.63%。接收区对齐未通过相对固定网格的部署门槛。[完整对照和代价](alignment/research_week_20261204/residual_goal_readout/findings.md)

八个已暴露视角失败的物理诊断中，直接续接原始 clean 片段的七案都未形成稳定抓取。在同一个 520 步总预算里使用原本空余时间做隔离接近，五个可执行案例中四个接入原片段、两个完成任务，五个均保留已有进展。五案都逐值复现旧前 60 条动作。使用模拟器真值的回放提供了可达性证据，本阶段无新增 Plus 策略评分。训练权重与 clean 特征已归档。[配对回读](alignment/research_week_20261204/residual_goal_readout/remaining_CPU_7607206/paired_readback.json) · [归档与作业](alignment/research_week_20261204/residual_goal_readout/status.md)

## 原生 784-token 的 5,000 步配对实验已完成

两组从相同 v184 10,000 步权重和 AdamW 出发，保留原动作 DiT。两组均通过 16 步保存恢复核验，训练仅使用 308 条 clean LIBERO-10 示范。按冻结等价规则复用了无新增对齐组的训练终点和 140 条闭环记录。V-JEPA2 当前空间 K/V 对齐组完成 140 条新闭环。共同起点、匹配无新增对齐组、V-JEPA2 组的 clean 都为 20/20，旧 Plus 开发子集分别为 72/120、66/120、65/120。相对匹配对照有 4 个新增成功、5 个回归。本轮得到的辅助 KL 改善没有转化为净闭环收益。[完整配对报告](alignment/native_kv_alignment_followup/current_result.md) · [真实训练曲线](alignment/native_kv_alignment_followup/learning_review/CPU_7262994/learning_progress.md)

本次按同一授权对照作业链再次复核。Slurm 确认 7260524、7262336、7262337 和七个闭环分片均正常完成。重新从 280 条配对记录计算各扰动成功数并核对最终共享 checkpoint SHA-256。匹配组与 V-JEPA2 组依次为光照 34/40 与 35/40，背景纹理 12/40 与 11/40，传感器噪声 20/40 与 19/40。[配对记录](alignment/native_kv_alignment_followup/development/paired_rollouts.csv) · [训练与恢复回执](alignment/native_kv_alignment_followup/final_state_verified.json)

## 12 月 6 日 · 当前图像布局的同结构对照已完成

保留外观路由与检索控制器时，检索用当前图像布局和 clean 任务均值布局的七类 OOD 为 120/140 和 90/140，clean 都为 19/20。当前图像布局救回 38 例、丢失 8 例，净差 +21.4 个百分点，任务配对描述性区间为 +5.0 至 +37.9。完成 112 条新轨迹并按原协议复用 48 条无干预路径。选中同一示范的 42 个 OOD 开局为 32/42 对 26/42。这是已暴露面板上的机制对照。[实际结果与任务配对](alignment/research_week_20261204/heldout_reporting/mean_layout_control_results/findings.md) · [动作复核](alignment/research_week_20261204/heldout_reporting/mean_layout_donor_readback.json)

两批三训练顺序的共同六类 OOD 已从 1,800 份原始策略回执复算。保留同一三套权重、两个独立物理开局面板，对原生的净差分别为 +9.4 和 +21.9 个百分点，图像路由距自身 clean 分别 20.0 和 7.2 个百分点。背景纹理和传感器噪声在两批均改善，物体布局两批均回落。英文研究草稿整合这些边界、同结构布局对照、历史表示对齐、逐物体相机修正和实际延迟。[英文稿](alignment/research_week_20261204/paper_evidence/manuscript_draft.md) · [跨面板图](alignment/research_week_20261204/paper_evidence/completed_panel_evidence/cross_panel_effects.pdf) · [原始复算](alignment/research_week_20261204/paper_evidence/completed_panel_evidence/verified.json)

布局诊断从两批已曝光评测核对 80 个精确物理起点。40 个布局开局中有 8 个超过现有地标网格 1 cm，40 个 clean 均未达到这个距离。七个路由退化的布局开局中三个超界。单地标闭环四条和存档动作六条精确回放均已完成。汤罐案例定位误差从 2.63 cm 降至 0.77 cm，仍未形成稳定双指接触。两案成败均不变。[布局诊断和真实回执](alignment/research_week_20261204/layout_support_diagnostic/findings.md)

逐物体腕部修正的独立相机复验已核验 180 条轨迹。原生、原图像路由、路由加修正的 clean 分别为 18/20、19/20、19/20，相机视角扰动为 14/40、25/40、28/40。修正相对原路由救回四例、丢失一例，净增 7.5 个百分点，按任务配对的描述性区间 −2.5 至 +17.5 个百分点。[开发与独立复验](alignment/research_week_20261204/camera_geometry_gate/landmark_repair_findings.md) · [独立逐案](alignment/research_week_20261204/camera_geometry_gate/landmark_camera_confirmation_verified.json)

## 12 月 6 日 · 独立闭环轨迹已全部核验

下一轮官方 Long 确认池已封存。CPU 7593883 完成所有 160 个案例的两次无相机物理复位，clean 和七类扰动各 20 个，错误为零。20 个布局案例有各自的物理状态，另有 12 个扰动案例沿用记录中出现过的环境名称并使用新开局。已验证 2,140 份布局资产的共享盘校验和，并补齐 34 份场景依赖。确认池策略计分仍为零。[确认池核验](alignment/research_week_20261204/heldout_reporting/post_route_reservation_verified.json) · [复位验收结果](alignment/research_week_20261204/heldout_reporting/headless_CPU_7593883/verified.json)

双相机 DINOv2 几何判据已完成 clean-only 校准。只有外部和腕部同意同一个超出旧网格的目标位置，才允许阻止检索。H100 7593619 使用 308 个训练开局。两个视图都有足够区域的独立验证开局为 70/70，其中双相机标记 0/70，单外部视角标记 3/70。原生和检索策略固定，真实闭环 7593694 已启动。[固定实验协议](alignment/research_week_20261204/two_view_layout_guard/protocol.md) · [Clean 校准结果](alignment/research_week_20261204/two_view_layout_guard/GPU_7593619/verified.json)

11:07 核验了全部 1,680 条独立闭环轨迹。标准汇总和三套共享归档均已完成。原生、原路由、加配准路由的 clean 分别为 57/60、56/60、56/60，六类 OOD 分别为 230/360、264/360、262/360。背景纹理中两种路由都是 40/60，等于从已有策略中按已知成败择优的上界。物体布局中原生 50/60，两种路由均为 36/60，事后选择上界 53/60。三套顺序共用同一批物理开局。13 个 OOD 开局在所有策略和顺序下均失败。[正式汇总](alignment/research_week_20261204/independent_registration/results_all_orders/findings.md) · [全部共享归档核对](alignment/research_week_20261204/independent_registration/archive_reconciliation.json)

抓取后相对放置拟合已完成。在同一批 57 个独立 clean 事件上，训练由 270 增至 323 个事件后，腕部状态、当前视觉、双帧视觉平均误差分别从 0.904、0.961、0.983 cm 降至 0.860、0.946、0.967 cm。首轮腕部残差的全部 40 条配对闭环已核验并归档。Clean 保持 19/20，背景从 13/20 降为 12/20，救回 0 例、回归 1 例。17 对物理重放定位到回归开局的第二件物体未抓稳。[放置对齐结果与实际作业](alignment/research_week_20261204/relative_placement_alignment/status.md)

静态场景路由的 140 条开发闭环已全部完成并核验动作校验和。原 DINO 静态区域对 140 条全部报警，路由改变 0 次。Clean 为 19/20，OOD 为 88/120，与原策略相同。均匀区域在同一首帧的分支回读为 clean 20/20、OOD 91/120。仅对选择不同的 22 条提交实际闭环验证作业 7593745。此前的同分辨率校准 7593366 因额外的取图一致性核验停止，修正版 7593492 直接用闭环策略的 256 像素观察入口并已处理多项 clean 训练任务。针对独立评测中现有两种策略，事后路由上界为 309/360，其中布局最多净增 17 条。[完整原闭环回读](alignment/research_week_20261204/static_context_routing/completed_live_readback.json) · [新作业与训练协议](alignment/research_week_20261204/static_context_routing/status.md)

均匀区域跨训练顺序的存档轨迹复用已核验全部 420 个条件的起点。三个顺序的 OOD 分别为 91、93、92/120，原路由均为 88/120。汇总 clean 为 57/60，OOD 为 276/360。相对原路由净增 12 条 OOD 成功，汇总 clean 与 OOD 仍相差 18.3 个百分点。[跨顺序存档回读](alignment/research_week_20261204/static_context_routing/uniform_cross_order_readback.json)

部署分辨率校准 7593492 已完成。同样用 308 个原始 clean 状态拟合，两个掩模在 70 个独立 clean 开局上均为 0/70 异常触发。此次为异常分数的验证。两个开发闭环作业 7593493 和 7593494 已领取 GPU，继续测量任务成功。[同分辨率校准回执](alignment/research_week_20261204/static_context_routing/matched_render/GPU_7593492/verified.json)

均匀区域路由改变策略的 22 条开局已全部实跑，另 118 条通过相同动作校验后复用。直接开发结果为 clean 20/20、OOD 91/120，原路由为 19/20、88/120。OOD 新增 5 个成功、回归 2 个，净增 2.5 个百分点。[逐案例实跑、复用与配对结果](alignment/research_week_20261204/static_context_routing/uniform_live/results/verified.json)

三训练顺序的存档轨迹显示，背景纹理已达到现有两种策略事后任选的上界 40/60。布局为 39/60，同上界仍差 14 条。在 clean 维持 95% 时，若要把考察面板的差距收窄到 10 个百分点，OOD 至少要再增 30 条成功，纯路由的理论余量为 33 条。修正后的 CPU 7594225 用七个背景共同失败开局及匹配 clean 的实际动作，检查物体在夹持和松爪前是否到过原始训练示范中的接收物相对位置。演示位置参考来自原始训练示范，回放未生成新策略评分。[现有两策略机会分析](alignment/research_week_20261204/static_context_routing/uniform_opportunity_bound.json) · [修正后的背景几何回放协议](alignment/research_week_20261204/background_placement_geometry/canonical_protocol.md)

7594101 已完成原动作物理复现。核对时发现官方任务与 clean 示范库的编号顺序不同，首轮落点对应不成立。保留旧文件后，7594225 依照原指令文本匹配 clean 角色，并对同一组开局补齐第三个训练顺序。七个背景开局的三个顺序都共享完整检索命令前缀，各自的第一个差异均与唯一一条 clean 示范的命令长度和完整夹爪序列相符。其中一个开局在 327 步接回原生策略后，仅第三个顺序完成。新比较仍只重放已存档动作。[修正协议](alignment/research_week_20261204/background_placement_geometry/canonical_protocol.md) · [逐案动作前缀](alignment/research_week_20261204/background_placement_geometry/canonical_execution.json)

另核对已完成的 378 对原始 clean 实验。308 个训练开局中，55 个在检索示范结束后交给原生策略，其中 10 个最终成功。70 个独立验证开局有 23 个到达接管，其中 4 个最终成功。这些数值描述已经走到接管的困难开局，提供后续按阶段评估的样本量。全部定位都使用原始 clean 库的逐示范动作长度。[Clean 接管数据核验](alignment/research_week_20261204/background_placement_geometry/clean_handoff_support.json)

修正回放 7594225 已完成 14 个物理开局的三个顺序，共 42 个存档条件。背景失败末态有 25 个未完成放置，其中 22 个有原始训练释放参考。22 个中 16 个曾稳定抓持，5 个抓持时进入训练参考的水平区，0 个同时进入水平和高度区。配对 clean 对应为 22、22、20 个。第三顺序里有一次背景成功发生在该描述性参考区之外，参考区本身没有定义成功条件。[纠正后逐轨迹证据](alignment/research_week_20261204/background_placement_geometry/canonical_CPU_7594225/verified.json) · [配对阶段图](alignment/research_week_20261204/background_placement_geometry/canonical_CPU_7594225/paired_stages.pdf)

CPU 7594375 已核验 42 个存档条件。七个背景开局在三个已有训练顺序下，原动作成功 1/21，16 步组 6/21，64 步组 14/21。64 步相对 16 步有 9 例转为成功、1 例转为失败。匹配 clean 条件均为 21/21。该诊断用模拟器真值和存档开爪轨迹，计入物理诊断。[逐例结果与解释](alignment/research_week_20261204/background_carry_correction/findings.md) · [锁定条件](alignment/research_week_20261204/background_carry_correction/execution.json)

CPU 7594501 在 308 条原始 clean 训练示范中登记了 397 个合格的开爪事件。开爪前 64、48、32、16 步分别得到 161、311、394、391 个带双指接触标签。在训练集内按示范分五折，64 步用腕部状态预测物体相对手的位置，误差 1.31 cm，角色中位数参照为 1.36 cm。这一对照未用独立验证集。[Clean 标签和读出](alignment/research_week_20261204/background_carry_correction/findings.md)

CPU 7594693 已完成 59 个既有独立 clean 开爪事件的标签登记，开爪前 64、48、32、16 步的双指接触有效标签分别为 28、45、58、58 个。新双相机 DINOv2 读出以 48 步为主，比较相同任务内的腕部状态与错配图像。7594773 遇到 CUDA 设备不可用，7594815 实际提取 509 个训练帧后因远程 HDF5 读取超时终止。7594924 在原数据和拟合配置下运行，增加字节范围重试和逐任务中间结果，7594925 依赖完整结果后独立复算和归档。目前无新视觉误差或成功率。[独立验证标签](alignment/research_week_20261204/background_carry_correction/validation_CPU_7594693/verified.json) · [执行恢复](alignment/research_week_20261204/background_carry_correction/early_visual_execution_v2.json) · [视觉对照协议](alignment/research_week_20261204/background_carry_correction/early_visual_protocol.md)

从封存确认池固定选出的 16 案已全部通过有相机复位。Clean 和七类扰动各两案，两次 256 像素观察的 RGB 和本体哈希一致，暖机后的物理状态与无相机检查一致。7594807 在第二条进度写入时遇到独占冲突，复用该作业已验收的首案，7594834 验收剩余 15 案。确认池策略计分仍为零。[相机复位验收](alignment/research_week_20261204/heldout_reporting/rgb_GPU_7594834/verified.json)

同一 140 个已暴露开发开局上的统一路由、校准路由和双视角几何分支将按逐案原始动作证据比较。CPU 7594871 等待两组正在完成的直接开发评测，组合门控只从已执行的原生或检索动作读回，随后再决定独立确认候选。[统一比较实现](alignment/research_week_20261204/static_context_routing/compare_completed.py)

匹配 256 像素校准的静态掩模已核验 140 条实际开发轨迹，clean 19/20、OOD 88/120。它在两条 OOD 轨迹上改变决策，1 条转胜、1 条转败。该校准下均匀掩模的精确既有动作读回为 clean 20/20、OOD 91/120，和前版均匀掩模的总体分数相同。120 条 OOD 中四条改变所选策略，成败净变化为零。[匹配分辨率实跑和读回](alignment/research_week_20261204/static_context_routing/matched_render/development_7593492/verified.json)

早段双相机 DINOv2 位置读出 7594924 已完成。开爪前 48 步，45 个独立 clean 帧的视觉、腕部状态、错配图像水平误差分别为 0.794、1.113、1.197 cm。40 个匹配开发开局全部实跑，共 80 条新轨迹。两个修正组都在 4 个 clean 和 11 个背景开局上改变操作，三组成败逐案相同，clean 19/20、背景纹理 13/20。7595257 首条动作前相机复位失败，7595333 已完成原分片，7595361 已写入逐案核验并继续归档。32 步对额外两个旧失败的覆盖仍只来自存档读回。[80 条动作核验](alignment/research_week_20261204/background_carry_correction/early_feedback_results/verified.json) · [覆盖率核验](alignment/research_week_20261204/background_carry_correction/early_feedback_archived_coverage.json)

确认执行入口在三个已暴露条件全部复现了存档动作。首次 7595055 遇到相机双复位不一致，未执行策略动作。换节点后 7595111 已通过。首次派发 7595179 读取资格回执缺少的 checkpoint 字段后退出。已从锁定清单和三条真实回执逐项复核并绑定 checkpoint，7595559 已锁定均匀掩模和双视角门控，首批六个分片已提交。7595560 按 Slurm 名额补齐剩余分片，随后提交三臂统一报告。新确认池含 160 个开局，锁定前策略评分为零。[确认锁](alignment/research_week_20261204/heldout_reporting/confirmation_policy_lock.json) · [已提交分片](alignment/research_week_20261204/heldout_reporting/confirmation_jobs.tsv)

CPU 7595564 已完成 19 个开局的三臂物理回放。13 个背景事件在三组都维持双指抓持至开爪，按对应 clean 示范的平均水平误差为 1.39／1.27／1.13 cm。七个背景失败中四个未触发修正，两个完成受修正目标但后续物体未完成，一个仍高于 clean 示范开爪位置 4.44 cm。物理回放未生成新动作或策略评分。[物理回放结果](alignment/research_week_20261204/background_carry_correction/early_feedback_physics_CPU_7595564/verified.json)

独立确认首批正式作业发现 144 例仅有物理预检回执，旧复位代码却直接读取归档 RGB 字段。八个原分片和旧派发器停止，六条已核验轨迹保留，未发现有终止回执但未核验的轨迹。适配层只补齐无图像历史字段，沿用两次实际渲染一致及物理状态一致的核验。7595662 已派发全部八个恢复分片，候选及 160 个开局未改变。先前触发该接口错误的两个开局已在恢复运行中写出候选动作回执。最近盲态核验为 15/480 条轨迹，3/160 个开局具备三组完整回执。归档数据、原分片工作表及错误日志均保留。[接口修复回执](alignment/research_week_20261204/heldout_reporting/confirmation_headless_amendment.json) · [正式分片](alignment/research_week_20261204/heldout_reporting/confirmation_jobs.tsv)

后段定位的四臂 clean 对照 7595721 已完成。28 条独立示范的首帧、后段当前帧、匹配阶段差、错配阶段差平均水平误差为 0.500、0.463、0.479、0.457 cm。7595799 留任务的共享读出降至 0.390 cm，22/28 条示范改善。同一共享权重在全部 70 条独立 clean 示范的首抓阶段把误差从 0.564 降至 0.492 cm，43 条改善，无新训练或闭环。进一步核对七个旧背景失败的 clean 示范顺序，六个在终点缺少第一个计划物体，两例发生先错过首目标、后来完成第二目标的时序。[拟合、迁移和失败次序](alignment/research_week_20261204/late_grasp_alignment/findings.md)

独立确认 480／480 条已全部核验。原生 v184、原路由、均匀区域加双视角门控的 clean 分别为 19/20、19/20、20/20，七类 OOD 为 98/140、120/140、117/140。原路由相对原生净增 15.7 个百分点，clean 与 OOD 差距缩到 9.3 个百分点。新增门控相对原路由在 OOD 救回两案、丢失五案，两个背景纹理回归。7595943 的共享归档已校验，共享目录实测占用 399.226 GB。[分组结果和原始配对](alignment/research_week_20261204/heldout_reporting/confirmation_findings.md)

用两个不同训练顺序在同一组 160 个开局实跑原生 v184 和原路由，640 条新轨迹已全部核验。两套额外权重各用原始 308 条示范完成 5,000 次更新。合并三个顺序，七类 OOD 从 283/420 到 362/420，Clean 从 56/60 到 55/60。六类视觉及物理扰动从 225/360 到 304/360，距原路由自身的 clean 7.2 个百分点。[完整结果与英文图](alignment/research_week_20261204/heldout_reporting/order_replication_results/findings.md) · [两批子集的可比证据](alignment/research_week_20261204/heldout_reporting/router_cross_panel_evidence.md)

主确认批次中原路由失败的 20 个 OOD 开局已全部重放验收。CPU 7598284 正常完成 54 套存档动作。终点缺失的 23 个目标条件中，有 12 个对应物体曾持续双指接触且移动超过 2 cm。15 个失败有物理状态完全匹配的 clean 对照，其中 14 个 clean 成功。[动作回放结果](alignment/research_week_20261204/heldout_reporting/residual_failure_findings.md)

进一步复现 31 条原路由三维轨迹。23 个终点缺失的目标中，10 个未稳住对应物体，9 个在持物期间未进入 clean 示范的水平目标区域，3 个曾满足后失去，1 个缺少 clean 位置参照。在 15 对同物理状态且 clean 成功的目标中，持物同时进入水平与高度参考区的计数为 OOD 0/15、clean 13/15。20 个失败的三训练顺序动作均复核出同一个对应该案原始示范长度的共同前缀终点。[具体阶段和动作接管](alignment/research_week_20261204/heldout_reporting/residual_placement_findings.md)

更大独立 Long 面板的 320 个开局和 640 条轨迹已全部验收。原路由将七类 OOD 从 170/280 提至 209/280，两组 clean 均为 38/40。净增 13.9 个百分点，十任务描述性区间 +6.4 至 +21.1。原路由距 clean 20.4 个百分点。若保持现有动作路径、指令接口和 95% clean，即使选对每个已跑路径且三个未跑检索分支全部成功，也最多 234/280，距 85% 仍差四个。确认分片均正常结束，汇总和共享归档按原依赖继续。[当前结果与证据](alignment/research_week_20261204/heldout_reporting/broad_confirmation_status.md)

主面板正式汇总、共享归档和英文图已完成。共同失败的 49 个开局、94 条独立动作的回放也已验收。路由仍有 31 个未完成物体目标没有稳定双指接触、20 个抓住并移动后仍未达成放置目标，对应 30 个和 18 个开局，类别可以重叠。闭爪时序作业 7601260 已完成。仅提前闭爪在 18 个开局中的 8 个形成稳定双指接触，2 个移动首目标物 2 cm，0 个完成首目标或整个任务。CPU 7601461 已精确复现这 8 案的 24 条既有轨迹。13 次恢复的双指接触中位持续 6 步，只有 1 次在该接触段内抬高至少 2 cm。[正式图表](alignment/research_week_20261204/paper_evidence/broad_panel_evidence/findings.md) · [逐目标回读](alignment/research_week_20261204/layout_support_diagnostic/broad_goal_pair_transitions.json) · [时序对照](alignment/research_week_20261204/layout_support_diagnostic/closure_timing_findings.md)

本轮局部抓取对照已验收。CPU 7602358 在 18 个已暴露的失败开局上执行了 54 次物理轨迹。原轨迹、三维位置修正和完整物体坐标系修正的首物体抬升数为 0、11、12，完整任务为 0、5、5。只用原始 clean 数据获得 276 条训练和 59 条验证双指接触标签。70 案 clean 兼容性核验完成，原控制器 53/70、位置修正 55/70。clean 视觉中心误差 1.45 cm、仅本体 1.88 cm，方向读出未过门槛。已完成 38 个开发开局的 76 条直接轨迹。18 个原失败扰动案例里两组分别救回 7（本体）、5（视觉），20 个 clean 开局两组均 19/20，原路由 20/20。独立本体修正对照等待新场景资产和双复位验收，正式评分仍为零。[真实物理对照](alignment/research_week_20261204/grasp_frame/findings.md) · [核对和作业](alignment/research_week_20261204/grasp_frame/status.md)

相同接触状态的主动抬升对照已完成。CPU 7601672 复现 8 个曝露开局中全部 13 次短接触，在每次闭爪后配对插入等时等待或主动抬升。主动抬升时手腕上移中位数 5.30 cm，目标物最大只上移 0.42 cm。段末持续双指接触为抬升 0/13、等待 6/13，完整任务为 0/13、1/13。独立 clean 标签覆盖作业 7601651 已完成。阴性训练窗口 30 个、验证窗口 5 个，验证中无确证首次接触后的阴性。两个 H100 分片及 CPU 7601781、7602009 均已完成。时序视觉将 clean 读出平衡准确率从单帧 87.4% 提到 89.4%，三组阴性均为 4/5。连续位移误差 0.230 cm，高于仅本体的 0.144 cm，未接入策略。CPU 7602217 按 8 个已暴露开局核对 13 次接触，法线角度中位数从 clean 172.6° 到扰动 90.0°，多数帧大于 120° 为 13/13 对 1/13。全部新权重与物理数组的共享归档已校验，实占 399.280 GB。[真实配对结果与输入约束](alignment/research_week_20261204/lift_alignment/status.md)

原生策略接管瞬间，目标持物运输未达水平目标的九个条件均不再或尚未满足三步稳定双指接触。八个此前持物，一个接管后才首抓。仅对接管时仍持物的目标修正运输，覆盖本组 0/9。原始 clean 训练数据有 533 个闭爪稳定接触帧和 167 个闭爪目标未接触帧，71 条独立 clean 验证示范有 118 个和 35 个。持续闭爪后失去同一目标接触仅覆盖七条训练示范和一条验证示范。[接管与数据覆盖](alignment/research_week_20261204/heldout_reporting/residual_placement_findings.md)

Clean 抓持读出的三组对照已完成。腕部与动作历史、加入当前双相机 DINOv2、同结构训练图像按任务及目标错配的平衡准确率分别为 89.8%、92.0%、90.7%。配对视觉对无图像净差 +2.28 个百分点，区间 −2.50 至 +9.13。唯一真实持续闭爪后失去目标接触帧，无图像识别，两个视觉读出均误判。H100 7599722 提取 853 帧，CPU 7599723、7599782 完成拟合与复核。新增策略更新及闭环评分为零。[冻结输入和方法](alignment/research_week_20261204/heldout_reporting/grasp_alignment_readout_execution.json) · [独立配对结果](alignment/research_week_20261204/heldout_reporting/grasp_alignment_readout_review_CPU_7599782/findings.md)

已完成 80 对同物理状态的 clean／视觉扰动动作读回。两侧都走检索的 24 对中，原路由比原生的首块平移指令变化更小，OOD 成功从 14/24 到 19/24。55 对从原生切换到检索的案例中，OOD 成功从 31/55 到 45/55。均值布局对照原分片 7596982 在首次动作前连续四次重置不一致，零评分。恢复分片 7597171 和原完整分片 7596983 均正常退出，7596984 完成核验与归档。[动作证据](alignment/research_week_20261204/heldout_reporting/router_cross_panel_evidence.md) · [对照协议](alignment/research_week_20261204/heldout_reporting/mean_layout_control_protocol.md) · [恢复记录](alignment/research_week_20261204/heldout_reporting/mean_layout_control_recovery.tsv)

逐物体腕部辅助修正 7597146 已在 308 条原始 clean 示范校准，并复现 70 条独立 clean 示范的两个原定位头。Clean 定位误差从 0.550 变为 0.566 cm。仅改变外部特征采样坐标时，8 px 误差从 1.200 降到 0.980 cm，16 px 从 1.625 降到 1.184 cm。直接闭环 7597292 已完成，对照与修正触发条件下的动作差另有逐案核验。[筛查与闭环证据](alignment/research_week_20261204/camera_geometry_gate/landmark_repair_findings.md)

补齐原路由研究的训练链核验。逐条核对 v99 共享起点的前 5,000 次更新及 308 条原始 clean 示范覆盖，并将 checkpoint 哈希接到三个顺序和当前冻结评测。新增门控的 140 个开发案例与主确认的 160 个案例 ID 不交。[共享起点与本地训练链](alignment/research_week_20261204/heldout_reporting/training_lineage.json)

首抓前的共享定位闭环实验已核验 80 条新轨迹和 40 条原路由参考。Clean 三组均 19/20。背景纹理中原路由 13/20，冻结 DINO 直接回读 11/20，共享读出 13/20。CPU 7596162 已完成 51 次存档动作回放，12 个发生干预的背景开局中三组首抓接触和移动计数均为 11/12。共享读出相对原路由胜负互换的两例都发生在抓住首目标后的放置阶段。[配对与物理回放结果](alignment/research_week_20261204/late_grasp_alignment/findings.md)

两套完整顺序中重复失败的 14 个 OOD 开局及其 clean 对照已完成 87 条去重动作重放。背景纹理中路由最终未满足的 17 个放置目标有 13 个对应物体曾受到持续双指接触且移动超过 2 厘米。语言配对闭环的 60 条全部核验，clean 18/20、原始改写 17/20、在线解析 18/20。在线解析新增一个成功，无回归。[物理重放](alignment/research_week_20261204/independent_failure_physics/status.md) · [语言逐案结果](alignment/research_week_20261204/language_frozen_semantics/closedloop_results/verified.json)

CPU 作业 7591683 已跑完 70 个 clean 开局的 140 条配对轨迹。每步更新腕部反馈成功 55/70，八步更新成功 53/70。每步更新救回五例、丢失三例，10 个任务中有 8 个的腕部平移跟踪更准。成功数净增与回归数均未达到预先设定的门槛。[控制对照完整结果](alignment/research_week_20261204/clean_feedback/status.md)

在 308 个原始 clean 开局的 1,075 条已核验转移上拟合了随几何布局变化的示范可靠性，对 70 个隔离开局的 233 条已执行轨迹进行盲选评分。新排序为 55/70，固定示范可靠性为 57/70。相对固定可靠性选法改变五例，失去两个成功，没有新成功。候选未达到预设的 clean 门槛。[新排序完整结果](alignment/research_week_20261204/donor_context/findings.md)

27 个背景扰动报警状态的四条件物理对照已完成。26 个报警前尚未确认抓住目标的状态里，72 步内抓住的数量依次为原策略 1、等待后按 DINOv2 位置抓取 11、按位置先验主动重接近 14、按 DINOv2 位置主动重接近 16。视觉条件相对同动作位置先验净增两例，未达到预先固定的三例门槛。四组在 72 步内均无整项任务完成。CPU 作业 7592121 完成，零 GPU、零策略更新。两套已完成的独立评测都已按校验和归档。[恢复对照协议、逐案结果和核验](alignment/research_week_20261204/grasp_reapproach/status.md)

代码与动作回读确认，固定检索在示范结束后使用本训练顺序的 Cosmos 策略接管。旧开发集的 120 个 OOD 案例中有 26 个执行过接管动作，4 个在之后成功。两套权重间出现完整动作差异的 20 个固定检索案例，首个不同动作都对应能用夹爪序列唯一识别的示范结束位置。[接管与逐动作核验](alignment/research_week_20261204/independent_registration/retrieval_handoff_audit_20261206T144113Z.json)

## 12 月 6 日 · 多点配准六类开发评测完成

CPU 7590526 独立核验 140 条新闭环轨迹。原路由及加配准路由的 clean 同为 18/20，六类 OOD 为 95/120 和 97/120。新方案相对原路由新增 4 例成功、失去 2 例，95% 任务配对描述区间为 −1.7 至 +5.8 个百分点。自身 clean–OOD 差距为 9.2 个百分点。本轮直接使用已暴露的 Long 子集和一个固定训练权重，新增训练步数为零。单独的 40 案视角子集从固定检索的 26/40 提到 30/40。共享归档 7590553 完成，已核验 140 份执行动作，团队占用 399.135 GB。[本轮证据](alignment/research_week_20261204/spatial_camera_registration/findings.md)

## 原节奏撤离和握爪视觉读出完成，单帧平移无闭环净增

保留原松爪时刻的三组对照完成 70 个独立 clean 开局，原策略 53、抬腕对照 53、视觉撤离反馈 54 个成功，未达到固定准入门槛。冻结 DINOv2 握爪地标读出在 308 条原始 clean 示范上拟合、70 条隔离示范上验证。单帧法兰平移在相同的 20 个 clean 和 40 个 Plus Long 视角开局上完成 19/20 和 26/40，与固定检索相同。真实视角下法兰读出中位误差为 1.59 px，真实法兰平移后的场景剩余投影误差仍为 14.63 px。[撤离结果](alignment/research_week_20261204/release_clearance/findings.md) · [夹爪标定与真实视角结果](alignment/research_week_20261204/kinematic_camera_calibration/findings.md)

## 放置反馈与等时等待的配对结果已核验

独立 clean 的两轮实验分别完成 202 条和 229 条物理轨迹，加上未到可干预窗口的精确复用，共得到两轮各 70 个开局的四条件结果。扩展姿态库的最高值为 58/70，切换姿态范例的逐例成功与保持示范相同。在 120 条真实开发轨迹中，等时等待和当前示范姿态反馈都在 Plus Long 视角上完成 23/40，两个条件相对原固定检索 26/40 失去相同的三个成功。Clean 四条件均为 19/20。所有原始标签来自 308 条 clean LIBERO-10 训练示范。[实验规则、配对结果和原始材料](alignment/research_week_20261204/placement_pose_retrieval/findings.md)

## 独立视角校正实验和共同失败回放已完成

校正检索与固定检索都在相同的 20 个独立 clean 开局达到 19/20，在 40 个独立官方 Long 视角开局分别达到 27/40 和 26/40。全部 180 条轨迹已配对核验，归档后团队共享占用 399.079 GB。八个共同失败未被救回，CPU 复现了 30 条不同的原执行动作。后续仍需改善真实 OOD 控制，当前总体目标保持进行中。[实跑报告、动作与归档](alignment/research_week_20261204/camera_geometry_gate/canonical_view/findings.md)

## 无新增对齐基线完成终点训练与 20 条 clean 闭环评测

无新增对齐组完成新增 20,000 步并通过独立审核。固定 clean 开局成功 19/20（95%），共同起点为 20/20。唯一一次失败发生在任务 8 的初始状态 8，策略在 520 步内未能把两个摩卡壶都放到炉灶上；同一任务的初始状态 7 成功。首批 LIBERO-Plus 开发评测作业 7537568 已实际获得 H100。完整 OOD 成功率仍待全部 120 条评测。

任务均值组和图像教师组的完整保存点分别为 14,000 和 12,000 步，两组均已从相应 checkpoint 继续训练。因原评测节点可用 CPU 数不足，前两批评测分别保留原作业编号改派至通过同协议验证的同型号节点。clean 批次本次重置与物理动作校验均通过。

[基线终点报告与曲线](alignment/research_week_20261204/baseline_endpoint_20000/findings.md) · [20 条 rollout 与录像](alignment/research_week_20261204/baseline_endpoint_20000/clean_rollouts.csv) · [首批 OOD 作业](alignment/research_week_20261204/baseline_endpoint_20000/ood_start.json)

## Clean 成功后能通过多少种扰动

上轮原生 784-token 的 5,000 步实验中，两组在 20 个 clean 开局全部成功。按任务和初始状态编号对应到六个旧开发扰动变体，两组都是 0/20 个开局全部通过。无新增对齐组的 clean 与 OOD 相差 45.00 个百分点，V-JEPA2 空间关系对齐组相差 45.83 个百分点。图像教师与任务均值的新实验仍在训练。三组最近完整保存点分别为 18,000、12,000 和 10,000 步，跨分配后的下一次更新已逐项核验。新案例成绩将在终点汇总后按相同口径计算。

[历史逐开局结果](alignment/research_week_20261204/clean_gap_historical_CPU_7534766/findings.md) · [恢复核验](alignment/research_week_20261204/cold_after_18000_12000_10000.json)

## 当前画面的匹配优势

固定相同任务和相同示范进度，训练前策略已在 71/71 条 clean 验证示范上比错配平均值更接近对应画面的教师目标。新增 10,000 步后，外部和腕部的逐任务平均匹配优势在 10/10 个任务上均为无新增对齐组最高、V-JEPA2 组居中、任务均值组最低。426 次已训练权重的 clean 验证前向复现全部原动作损失。该诊断使用 289 个 H100 秒。

无新增对齐组已完整保存新增 18,000 步，另外两组各保存 10,000 步。三组主训练到共同中点，加上共享的 16 步验收与恢复，共使用 16.326 个 H100 小时。预先固定的 420 条开发评测仍等待各组 20,000 步终点。

[画面配对结果](alignment/research_week_20261204/image_specificity_GPU_7534443/findings.md) · [训练成本明细](alignment/research_week_20261204/matched_10000_costs/findings.md) · [18,000 步保存核验](alignment/research_week_20261204/baseline_verified_18000.json)

## 12 月 4 日 · 三组新增 10,000 步的独立验证

三组按同一顺序完成 10,000 个不同的 clean 窗口，来自 308 条训练示范，其中 9,701 个窗口执行了视频目标。三个永久权重快照通过独立 CPU 核验。动作验证使用 71 条独立示范的 142 个窗口。

无新增对齐、任务均值、V-JEPA2 均值三组的归一化动作 MAE 分别为 0.01204516、0.01203991、0.01204676。教师组相对任务均值组在 68/71 条示范上使腕部表示沿图像教师方向移动，同时仅有 36/71 条示范动作误差变小。相对无新增对齐组，对应计数为 1/71 和 35/71。图像教师组的动作流匹配损失最低，任务均值组的双相机教师 MSE 最低。闭环开发比较仍使用预定的新增 20,000 步终点。

[三组指标和曲线](alignment/research_week_20261204/matched_midpoint_CPU_7533016/findings.md) · [逐示范动作误差](alignment/research_week_20261204/matched_midpoint_CPU_7533016/paired_action_errors.csv) · [快照核验](alignment/research_week_20261204/matched_midpoint_CPU_7533016/completed.json)

## 12 月 4 日 · 三组前 9,000 步的数据配对核验

最近的完整保存点分别为无新增对齐 16,000 步、任务均值 9,000 步、图像教师 9,000 步。三组都已在下一次 GPU 分配中恢复。恢复后实际保留的第一步与保存时的探测更新逐项一致。第 7,001 至 9,000 步三组读取了顺序相同的 2,000 个 clean 窗口，其中 1,936 步带有有效视频目标。中点分析作业 7533016 已读回基线的 10,000 步永久快照，等待另外两组完成该保存点。闭环评测使用各组新增 20,000 步的固定终点。

[训练数据和保存记录](alignment/research_week_20261204/verified_matched_9000.json) · [跨分配恢复](alignment/research_week_20261204/cold_after_16000_9000.json)

## 12 月 4 日 · 基线新增 15,000 步的独立验证

基线在 71 条 clean 验证示范上的动作 MAE 从新增 10,000 步的 0.01204516 变到 15,000 步的 0.01203915，40 条示范误差下降。动作流匹配损失从 0.00303363 变到 0.00304545。三组在继续训练；15,000 步为中段验证，基线最近的完整保存点为 14,000 步。三组共同验证仍到 5,000 步，新开发成功率尚待 20,000 步终点。

旧 5,000 步配对实验里，V-JEPA2 空间关系对齐没有救回任何一个历史共同失败的开局（0/39）。三组新实验已锁定相同的分组方法。CPU 7532666 依赖最终 420 条汇总完成。

[最新实测曲线](alignment/research_week_20261204/validation_15000_CPU_7532868/validation.png) · [基线逐点验证](alignment/research_week_20261204/validation_15000_CPU_7532868/findings.md) · [共同难例](alignment/research_week_20261204/common_failure_historical_CPU_7532660/findings.md)

## 12 月 4 日 · 策略参数的梯度实测

无新增对齐基线已保存新增 14,000 步，两个对齐分支均已保存 7,000 步。三个分支在新分配中恢复后的第一步全状态与损失均通过逐值核验，训练继续。420 条开发评测等待各组预定终点。

H100 作业 7532462 在 30 个 clean 校准窗口比较两种监督。教师和任务均值在视频、桥接和动作 value 参数上的梯度方向余弦中位数为 0.736、0.742、0.810。教师的相对力度分别为任务均值的 86%、77%、77%。这项结果只描述共同起点上的梯度。

[完整诊断](alignment/research_week_20261204/parameter_gradient_GPU_7532462/findings.md) · [三组状态](alignment/research_week_20261204/STATUS.json)

## 12 月 4 日 · 三组共同完成 7,000 步

三组均按同序使用 7,000 个不同的 clean 训练窗口，覆盖 308 条示范。任务均值和 V-JEPA2 组的 7,000 步完整恢复权重已验证。基线已保存 12,000 步；冷恢复后第一步逐值复现。7,000 步没有安排验证，最新同预算验证为 5,000 步。420 条闭环开发评测等待各自的 20,000 步终点。

52 份缺起点编号的旧评测记录已由清单和历史执行代码复核。旧起点为 0，两处候选起点为 10，原始状态不同。候选清单有 7 个已见扰动环境名称。

[训练记录](alignment/research_week_20261204/verified_matched_7000.json) · [历史起点核查](alignment/research_week_20261204/legacy_starts_CPU_7531931/findings.md) · [同预算实测训练时间](alignment/research_week_20261204/matched_5000_costs.json)

## 新增 5,000 步权重在 LIBERO-Plus 上的动作验收

两组策略在相同节点分别从新增 5,000 步权重恢复。每组在 4 个已曝光的旧环境中各执行两次重规划，合计 128 个环境动作。4/4 个开局的双相机、机器人状态和指令在模型间及与旧验收记录逐项一致。四例的第一块动作在两模型间均有变化。GPU 作业 7531525 用时 301 秒。每例在第 16 步截止，成功率留空。

在 71 条 clean 验证示范上，扣除每项任务的平均差异后，腕部读出变化和动作误差变化的相关系数为 −0.093（相对任务均值）与 −0.066（相对无新增对齐）。三组主训练最新已保存 12,000 / 5,000 / 5,000 步。下一次闭环成功率比较使用预先锁定的新增 20,000 步终点。

[动作传输原始证据](alignment/research_week_20261204/transport_GPU_7531525/verified.json) · [动作与表示逐任务结果](alignment/research_week_20261204/matched_5000_clean_actions/findings.md)

# 12 月 4 日 · 三组共同完成新增 5,000 步验证

三组均已用相同顺序训练 5,000 个不同的 clean 窗口，覆盖 308 条示范。三个永久权重快照逐一通过哈希核验，三组保存阶段的完整恢复与动作重算均通过。当前已保存进度分别为 10,000、5,000、5,000 步，各自固定终点为新增 20,000 步。

在 71 条独立验证示范上，教师组腕部表示相对任务中心对照有 68/71 条沿教师方向移动，相对无新增对齐基线只有 1/71 条。三组的归一化动作 MAE 介于 0.012022–0.012047。420 条开发评测尚未开始。最终汇总完成后，CPU 7531273 将使用项目原有的任务配对区间计算，已用旧实验五组区间完成复算验证。

[实测验证曲线](alignment/research_week_20261204/readback_20261204T072653Z/matched_validation.png) · [逐条配对诊断](alignment/research_week_20261204/readback_20261204T072653Z/findings.md) · [训练窗口与快照核验](alignment/research_week_20261204/verified_matched_5000.json) · [七类候选曝光核查](alignment/research_week_20261204/exposure_CPU_7530907/summary.json)

# 2026-12-04T06:50:48.874614+00:00 — 一周研究轮次恢复，三组原GPU实际运行

目标已恢复active，按2026-12-11前形成可支撑投稿的证据包推进；当前未达到“顶会结果”或可信OOD改善，不以正结果为既定结论。

暂停期间实际保存进度：mean_none新增10000/20000，mean_task/mean_teacher各4000/20000。三组源更新顺序、保存checkpoint哈希、全部145份科学源码和已有验证点已CPU读回，未重训旧模型。本次三组跨节点冷恢复已真实通过：GPU完整状态和第一步loss/更新逐值相同，CPU另核对首条记录与保存探测结果一致，均已继续产生真实更新。证据：alignment/research_week_20261204/RECOVERY_VERIFIED.json。

已修复实际执行阻碍：个人scratch达到300GiB硬配额，释放22913024+256839680B可再生Python字节码；不改包源码、二进制库或版本，不删模型/日志/结果/源快照。旧审计副本扫描节约0B，未虚报。当前用户剩余空间后来增加，不能全部归因于本轮缓存清理。Shared实际398511777280B，计入既有预留399899759360B<400000000000B。

按真实训练段2178–3999秒，把三组时限统一为2h。原GPU ID7296283/7296337/7296340均已在COE/H100实际RUNNING；原CPU审核/开发/汇总依赖保留，仅合法调整QOS。新资源观察器7530292处理真实数组任务总额，不再错误要求GPU运行额度空闲才允许排队。Slurm仍在启动时限制运行分钟；没有修改其他项目，也没有重交/取消原GPU。

新三分支曲线仅在共同0/16/1000/2000真实点比较，较长基线点另保留。动作与对齐变化小，task-mean也会降低部分教师读出误差，不能当作V-JEPA2特异收益。新clean/Plus成绩仍为空。固定20k终点、clean数据、初始化/AdamW、784-token、原动作头、alpha/beta、LR与420条开发评测均不改。

[本轮入口](alignment/research_week_20261204/README.md) · [实际三组曲线](alignment/research_week_20261204/readback_20261204T064624Z/matched_validation.png) · [阶段数据](alignment/research_week_20261204/readback_20261204T064624Z/summary.json) · [固定研究清单](alignment/research_week_20261204/research_manifest.json)

---

# 2026-11-25T02:29:59.480513+00:00 — 当前资源阻塞，已提交的后台流程保留

连续至少三轮从Slurm直接核实，三个原GPU作业7296283/7296337/7296340均PENDING/ReqNodeNotAvail。CPU资源观察器7299930仍RUNNING；COE当前用户作业数量已超过50名额，现有运行预留后亦不足本轮最短2h申请。ICE对应节点尚不可分配。没有新的模型错误；不能在登录节点代跑GPU，也不修改其他项目作业。

已完成的基线新增2000步、完整checkpoint、热恢复与四个验证点保留；下一分配冷恢复not run，另外两个对齐组主训练not started，新闭环成绩unavailable。全部原GPU/CPU审核/开发评测/报告依赖链保留，无取消、重交或改方法。调度器正常分配后，已提交后台链可以继续。当前goal仅因等待外部资源而blocked，不是完成，也不是取消实验。

[实际资源阻塞核查](alignment/teacher_mean_alignment/resource_readback/resource_block_audit_20261125T022959Z.json)。下一条只读检查：`squeue -j 7296283,7296337,7296340,7299930`。恢复后首先核验原baseline下一步cold restore，然后继续原固定20k计划；不能用本次基线loss波动宣称OOD收益。

---

# 2026-11-25T02:20:12.864158+00:00 — 基线新增2000步完成保存，冷恢复待下次分配

mean_none已完成2000个不同clean窗口/308训练episodes（含已验收16步），1939次有效未来视频更新；原主段保留1984步，额外1次恢复探测更新被丢弃。所有更新顺序、145份冻结源码、4个固定验证点与checkpoint哈希经CPU读回核对。新报告不是只生成脚本，已实际运行并产出CSV/图表。

固定142窗/71验证episodes：动作FM0.003039511253→0.003053301637（+0.454%），六维归一化动作MAE0.01205062703→0.01204077407（−0.082%）。外部/腕部教师均值MSE0.59143825/0.43788448。这只是无新增均值损失基线的小幅波动，不能判断收敛或对齐收益。

新增2000/global12000完整FP32参数、AdamW/RNG恢复文件已实际提交，gzip90738011B，SHA270ab9f7da61f3e48bb20b9be28e0b88a9fa04684ed96e42971131632786a379；保存后hot状态/物理动作精确恢复通过。原7296283按预定边界自行requeue，job ID不变；下一分配cold next-update尚未运行，不冒充通过。此文件是声明的滚动恢复lease，不是新的永久中间快照；原16步永久weights保留。

实际首段allocation3873秒（1.075833 GPUh，含初始化/验证/容量检查/保存/恢复），训练更新计时总2680.84秒/中位1.32762秒；两种时长范围分开，不以纯更新时间冒充全部费用。容量检查：Shared398450793984B，计入固定预留399899759360B<400000000000B，旧结果不删。新闭环成绩仍unavailable，其余两组尚无主训练结果；20k总预算/同序数据和后续开发清单不变。

[阶段报告](alignment/teacher_mean_alignment/progress_readback/mean_none_boundary2000_20261125T021902Z/findings.md) · [完整验证曲线](alignment/teacher_mean_alignment/progress_readback/mean_none_boundary2000_20261125T021902Z/validation_losses.png) · [实际保存/来源证据](alignment/teacher_mean_alignment/progress_readback/mean_none_boundary2000_20261125T021902Z/summary.json) · [首段实际Slurm费用](alignment/teacher_mean_alignment/progress_readback/mean_none_boundary2000_20261125T021902Z/actual_allocation_accounting.txt)

---

# 2026-11-25T02:02:28.265726+00:00 — 修正资源观察器，原GPU作业继续

旧CPU观察器按sacct重建的运行预留与控制器实际值不一致。独立只读检查显示实际控制器预留110760 GPU秒、会计重建89759 GPU秒；在115200秒上限和3600秒余量下，当前只有840秒可申请，不足6小时长段。差异来源未证明，不能继续用重建值冒充控制器准入额度。

新CPU观察器7299930已实际RUNNING，采用控制器实时用户QOS预留与会计估算两者较高值，同时核对50作业名额；4个CPU解析/拒绝歧义案例通过。旧7299320仅CPU观察器已停止、日志/源码/状态快照保留。三个GPU ID不变、无重启/重交，145份冻结科学源码哈希一致；只管理本项目待运行作业的合法分区/QOS，不修改其他项目。基线继续训练，任务/教师两组仍排队。无新增闭环成绩。

证据：alignment/teacher_mean_alignment/resource_queue/controller_observer_active_verified.json；quota_v3_submission.json；controller_quota_verified.json。

---

# 2026-11-25T01:55:31.176589+00:00 — 新增1000步CPU读回完成，尚无新闭环成绩

无新增均值对齐的基线已完成1000个不同训练窗口、覆盖308个训练episodes，971次有效未来视频更新。固定独立验证为142窗/71episodes，0/16/1000三个真实测量点：动作FM 0.003039511253→0.003066100105（+0.875%），归一化六维动作MAE 0.01205062703→0.01206534084（+0.122%）。没有早期验证改善证据，也不足以判断收敛。外部/腕部教师均值MSE为0.592257/0.437529；该组没有新增均值损失，不能称其辅助目标学会。

CPU核对冻结源码145份哈希均一致；原始训练点、验证CSV、图表和读回源快照已保存。主训练仍在运行，另外两组排队；没有同预算对齐结果和新success rate。未到2000保存边界，本读回时最新完整恢复点仍是新增16步，不把日志进度冒充checkpoint。保留独立同序20k终点及已固定开发清单，无新增配置、权重或测试集选择。

[真实曲线和限制](alignment/teacher_mean_alignment/progress_readback/baseline1000_20261125T015056Z/findings.md) · [验证图](alignment/teacher_mean_alignment/progress_readback/baseline1000_20261125T015056Z/validation_losses.png) · [原始训练图](alignment/teacher_mean_alignment/progress_readback/baseline1000_20261125T015056Z/training_losses_raw.png) · [源码核验](alignment/teacher_mean_alignment/progress_readback/baseline1000_20261125T015056Z/source_integrity_verified.json)

---

## 2026-11-25T01:38:53.741587+00:00 — 基线实际新增600步，时限据实测调为2h以释放队列额度

7296283运行中，最新已记录600/20000；436条计时中位1.3297秒/P95 1.5025秒，已将基线每段申请6h降为2h，另两组保留6h，释放4GPU小时申请额度。GPU不重启，20k预算/数据/算法/边界/评测不变。新CPU观察器7299320实际运行，其他两组仍排队；完整恢复点仍16，新闭环结果0。[当前状态](alignment/teacher_mean_alignment/STATUS.md)。

## 2026-11-25T01:33:16.928112+00:00 — 基线20k长训练已实际更新至新增283，其余两组等待

原7296283实际RUNNING，已读回267条主段更新，连同资格16为283/20000，样本顺序逐项匹配；初始142窗指标复现，16步状态恢复及验证已完成。当前完整恢复点仍为16，未到2000保存边界；不把日志当作checkpoint或把早期loss当OOD收益。另两组ICE排队，quota观察器7298672运行，新闭环结果0。[实际进度](alignment/teacher_mean_alignment/progress_readback/actual_training_20261125T013037Z/findings.md)。

## 2026-11-25T01:29:18.016202+00:00 — 基线已运行且142窗初始化复现通过；额度观察器已修正

7296283在COE H100实际RUNNING，初始142窗/71episodes动作指标与旧共同v18410k逐项一致。尚未完成20k或新增闭环结果。旧仅查提交名额的CPU7298232已保留记录后停止；新CPU7298672同时检查1920GPU运行分钟限制，实际把超出共同可容纳范围的7296337退回ICE；另两组仍排队。只调原本项目待运行作业队列，不重交/重启GPU、不改配置/数据/预算/案例/其他项目。[实际状态与证据](alignment/teacher_mean_alignment/STATUS.md)。

## 2026-11-25T01:03:40.087594+00:00 — 原基线作业成功切换授权COE队列，模型仍等待资源

CPU观察器7298232在真实空名额出现时将原7296283切换至coe-gpu/coe-ice，保留原ID/6h/单H100/训练配置/依赖；另两组仍ICE等待。没有重交、重启或修改其他项目。三组尚PENDING，新训练/rollout结果仍未完成。[真实队列变更](alignment/teacher_mean_alignment/resource_queue/first_COE_transfer_verified.json)。

## 2026-11-25T01:01:21.200735+00:00 — 原三组GPU作业继续等待，授权队列观察器已实际运行

CPU7298232 RUNNING，每30秒只检查原7296283/7296337/7296340，COE名额实际释放时才尝试把待运行作业切换到已授权的COE队列。检查用户/账户/工作目录/原脚本/单H100/6h时限；不提交或重启GPU、不改其他项目。复用原已用观察器，模型源码、20k预算、数据、案例及依赖不变。名额50上限和Slurm所有资源限制照常执行。排队不是训练完成，新rollout0。[观察器范围与真实状态](alignment/teacher_mean_alignment/resource_queue/README.md)。

## 2026-11-25T00:51:03.429907+00:00 — 按实测吞吐调整三组长训练资源，实验配置不变

资格task/teacher中位约6秒/更新，原90分钟不足2000步；已将原7296283/7296337/7296340待运行作业上限统一改为6小时（分区允许16小时），三组1080GPU分钟请求低于coc-ice1920限制。未重启/重交、未改模型/数据/20k预算/边界/评测清单，排队仍不计训练完成。原始16点和真实资源覆盖记录已存，none耗时unavailable不补造。[资源与实测依据](alignment/teacher_mean_alignment/resource_readback/20261125T004132Z/measured_throughput/findings.md)。

## 2026-11-25T00:36:40.408572+00:00 — 三组16步与冷恢复全部验收通过，20k配对训练已准入

GPU恢复7297048 COMPLETED1114秒、CPU7297051 COMPLETED131秒，原17步零权重逐步回归及三组16更新/完整冷恢复/下一更新/物理动作全部通过。旧失败1038秒保留，真实调用94次、保留48、丢弃46。准入CPU7296282 COMPLETED184秒；三组原GPU7296283/7296337/7296340已解除依赖，等待资源，不计作完成训练。三组同20000不同clean窗/308episodes、原784-token和动作头；无增强或Plus训练。Shared实际398450793984B、全部预留后399899759360B<400GB。新rollout0，新OOD收益未测；旧67/120对64/120负结果不改。[当前状态/证据/冻结配置](alignment/teacher_mean_alignment/STATUS.md)。

## 2026-11-25T00:12:31.438677+00:00 — 新目标17步回归通过；基线16已保存，验收trace顺序错误正在独立恢复

原GPU7295764 FAILED1038秒；这是新验收脚本在训练后检查推理trace的顺序错误，未修改策略/动作接口。已完成17步lambda0全状态回归，基线16完整/weights-only前缀经CPU核对保留。恢复GPU7297048与CPU7297051已提交；旧未运行CPU7295773取消，原准入7296282改依赖新CPU，三组20k/420开发评测原链保留。长训练尚未准入/运行，新rollout0，不计排队为完成；400GB总cap继续执行。固定旧配对280结果仍为clean均20/20、OOD67/120对64/120，无额外对齐收益。[当前状态与恢复证据](alignment/teacher_mean_alignment/STATUS.md)。

## 2026-11-24T23:25:56.691678+00:00 — 新目标优化器资格已提交，未视为训练完成

GPU7295764与依赖CPU7295773已提交；三组各16更新/17步零权重回归/冷热恢复待实际执行，20k长训练仍not run/not admitted。容量准入实际398087759360B，含新1.3GB与其他512MB预留后399899759360B<400GB。原两组5k及280条完整结果已完成，67/120对64/120无额外OOD收益。[验收入口](alignment/teacher_mean_alignment/README.md)。

## 20261124T232311Z — 固定配对实验280/280完成；无额外OOD收益，新均值损失进入优化器验收

两组各5000个保留更新、完整FP32参数/AdamW/RNG保存恢复和独立审核均完成。主报告CPU7287569、共同起点上下文CPU7290312真实COMPLETED。匹配参考对照clean20/20、OOD67/120；参考+V-JEPA2当前空间K/V对齐clean20/20、OOD64/120。相同120个OOD案例5赢8输，净−2.5个百分点；光照均34/40、传感器均20/40，背景13/40对10/40。没有可信额外对齐收益，不据此继续延长旧目标。此为seed0、已暴露的LIBERO10/Long Plus视觉开发子集，不是新正式测试或完整Plus。

共同v184 global10000含既有clean腕部定位监督，并非原发布C0。原生784位置、原action DiT、同8160256个FP32可训练参数保留；两组同初始化/AdamW、同308训练episodes/4880独立RGB窗口/更新噪声顺序，仅clean训练，无视觉或latent增强、无Plus训练。主要因果对比是两组同样带beta1参考约束；共同10k的OOD72/120只作预算不同的上下文。推理不使用教师或参考。

独立clean均值读出已经完成：GPU7293657因新诊断误读历史验证JSON字段失败332秒，原记录保留；仅schema恢复GPU7294037完成767秒，CPU7293658完成319秒/2CPU。924训练窗口来自308episodes，142验证窗口来自71独立episodes；五折训练episode CV选ridge=1。相对训练任务均值参照，外部/腕部验证MSE为0.5450/0.4241，两者71/71验证episodes均优于任务均值和任务内乱配教师。只证明当前均值信息可预测，不证明OOD不变性或控制收益。两份新统计/固定读出资产共154219469B，未存全数据集多层空间hidden states。

新均值目标实际GPU7294939完成190秒：1066缓存目标FP64/FP32最大误差2.98e−6；30个预固定clean训练窗口均有videoLoRA/bridge有限非零梯度；future RGB/动作标签毒化及清缓存后的仅过去教师检查通过；参数/AdamW/RNG与8×7物理动作不变，0优化器更新/rollout。仅按这些训练窗固定单一lambda=0.0009132105546016616，不用OOD选权重，无动作创新量加权。以上读出+梯度准备实际1289GPU秒，包含原失败，不能说新策略已训练完成。

下一候选固定三个同结构独立组：无均值目标、任务均值目标、V-JEPA2预测均值目标。新20k clean窗口计划覆盖308episodes、20000不同当前帧、19384有效未来video窗口，与上轮4880窗口零重叠、0验证episodes；“新”仅相对上轮schedule，不是相对已见libero_all的发布基座。先做原参考更新对新增lambda0的17步全状态逐步回归，以及各16个真实更新/热冷恢复/物理动作验收，长训练尚未准入或执行。实际容量准入与Slurm状态见独立新目录，旧120GB软限不用，400GB总硬上限仍执行。

[固定完整结果](alignment/policy_reference_alignment/reports/CPU_7287569/findings.md) · [共同起点上下文](alignment/policy_reference_alignment/initialization_context/final_CPU_7290312/findings.md) · [真实学习曲线](alignment/policy_reference_alignment/training_report/CPU_7291472/findings.md) · [clean读出独立审核](alignment/absolute_kv_teacher_feasibility/audited_20261124T223927Z/findings.md) · [新目标/验收入口](alignment/teacher_mean_alignment/README.md)

## 2026-11-24T21:29:13.898227+00:00 首20个配对OOD均16/20、逐例相同；clean均20/20，新均值读出GPU已提交

两组固定5k和完整恢复/审核已完成。本轮累计100/280条有效rollout：匹配参考对照clean20/20、OOD前40为26/40；参考+V-JEPA2当前K/V对齐clean20/20、OOD前20为16/20。相同前20个OOD对照也是16/20，0赢0输、逐例结果相同；不能拿不同前缀直接比较或声称已有额外鲁棒性收益。原调度7291936/7292440继续，现GPU7293114/7293375运行；固定140/组与原报告/上下文依赖保持，不重跑真实失败或据中途结果改训练。已终态本研究GPU分配合计24342秒/6.761667GPUh，排除未完成分配和旧复用研究。

独立新增clean均值可学性检验已锁定并实际提交GPU7293657、afterok CPU7293658：冻结共同v18410k/现有教师，从924训练窗/308episodes和原142验证窗/71episodes提取后四实际reader的当前两视角K/V均值。仅小型统计量，不存全层空间hidden states。训练episode五折选ridge，与任务均值/任务内乱配教师比较；验证不选参数，0策略更新/新增rollout/Plus输入。CPU独立primal-dual数学检查已完成；GPU提交尚非执行完成，真结果unavailable。它检验当前关系loss直接忽略的均值分量能否泛化预测，不把不辨识性说成OOD根因，也不自动开始新策略训练。

准入真实Shared397879726080B，保留旧配对剩余reservation、新500MB与其他512MB后399316999424B<400GB；每次写入仍持锁复查，旧资产不删。模型/教师与数据已存在，不重复下载、不覆盖环境/旧checkpoint或正式结果。主训练和主评测源码锁保持。

[逐案例配对与费用](alignment/policy_reference_alignment/progress_readback/development_20261124T212711Z/findings.md) · [新检验、判据和真实执行](alignment/absolute_kv_teacher_feasibility/README.md)。

## 2026-11-24T21:12:50.096116+00:00 两组clean均20/20；对照OOD前40为26/40，固定评测继续

两组已完成各5000新增更新及完整保存/恢复/独立审核。对齐GPU7292531实际COMPLETED0:0/927秒，严格reset、恢复、IPC和动作/counter/RNG计量资格全通过；20条clean逐案例独立审核，20/20成功。匹配参考对照也20/20。对照GPU7292584实际COMPLETED0:0/1182秒，第二批20 OOD审核10成功，累计OOD26/40（光照13/16、背景7/12、传感器6/12）。两组累计80/280有效评测；这是固定已暴露开发前缀，不能叫完整/未见LIBERO-Plus或直接跨不同前缀比较。

对齐首批OOD GPU7292870实际RUNNING；对照下批7293114实际PENDING/Priority；调度7291936/7292440运行，原报告7287569和上下文7290312等待原固定依赖。旧真实520-step失败保留，不重复、不加步数或据中途成绩改教师/头/权重/案例。资格、两组主训练全部allocation、已终态评测/失败及129秒诊断合计23506 GPU秒（6.529444 GPUh）；运行/排队费用尚未计作终态费用，旧复用控制、此前primitive和旧完整头codec排除。

CPU只读补充完成：全部10000条原始JSON与CSV逐值相同。后半程reference MSE均值对照3.185e-5、对齐8.498e-5；两组只有相同4个更新的clip前norm>1，不支持普遍clipping解释。reference是训练噪声条件下有效坐标flow velocity，标量占比不是梯度/AdamW比例，更不是执行动作漂移；reference验证损失未测，保持unavailable。本轮308训练episodes全覆盖，但只用82651个可用当前帧位置中的4880个（5.904%），不是模型历史总曝光；尾部mask原规则保留。没有validation进入训练、没有新增GPU前向/训练/Shared写入，也不据此自动扩步。

只读进度脚本遇到新排队GPU的空AllocTRES时曾错误assert，旧失败源码/sacct保留；现已明确按0已分配GPU/0秒处理并成功复算80案例。此修复仅影响观察器，不影响模型、评分或队列。两组各103训练来源、两份评测13来源、报告/计量锁均重新核对通过。

[80案例原始表与真实费用](alignment/policy_reference_alignment/progress_readback/development_20261124T211201Z/findings.md) · [参考约束与数据覆盖CPU分析](alignment/policy_reference_alignment/anchor_objective_readback/CPU_20261124T210142Z/findings.md) · [完整学习曲线](alignment/policy_reference_alignment/training_report/CPU_7291472/findings.md)。

## 2026-11-24T20:53:16.017315+00:00 两组训练完成；对照clean20/20、OOD前20为16/20，对齐恢复评测中

两组独立5000新增更新和完整保存/冷恢复已完成并独立审核；固定原生784-token接口、现有action DiT、共同v18410k及完整AdamW、同样本/噪声顺序。v184有既有clean腕部定位监督，不能叫原发布C0或从头训练action head。推理移除teacher/reference，训练只clean LIBERO-10，未加增强或Plus训练。

终点对齐组相对同样带参考的对照：验证KV KL低1.2130%，动作MAE高1.1593%、FM高1.8926%；这不是OOD收益。资格+主训练全部5个真实分配含requeue共18091 GPU秒。学习曲线、10000原始训练行和10个验证点已保存。

新增已审核40/280条：对照clean20/20，固定OOD前20为16/20（光照8/8、背景6/8、传感器2/4）。只是开发前缀，类别/任务覆盖尚不完整；对齐组当前无有效评分，不能做两组控制结论。对照GPU7292193已完成且原reset/IPC/计量与逐案例检查通过；后续7292584运行，调度7291936运行。对齐GPU7292531在先前通过同协议的01010 H100/COE上运行，调度7292440运行，未完成结果unavailable。

零策略基础设施失败7291500/7291543/7292023共1302 GPU秒保留：两次严格RGB reset失败、一次大写模型标签被旧小写锁接口拒绝。锁问题CPU复现并以仅锁命名空间alias恢复，科学代码/模型标签不变。RGB根因未知；129秒独立诊断在另一获配GPU完成8/8精确reset，不能据设备关联认定硬件故障。没有放宽检查、重跑真实520-step失败、覆盖旧结果或新增训练。主报告原7287569依赖已修为7291936/7292440，后续7290312不变，全部模型/评测/报告来源锁重新核对通过。

[真实进度与逐案例](alignment/policy_reference_alignment/progress_readback/development_20261124T205153Z/findings.md) · [完整学习/成本](alignment/policy_reference_alignment/training_report/CPU_7291472/findings.md) · [验证曲线](alignment/policy_reference_alignment/training_report/CPU_7291472/validation_losses.png) · [故障、最小复现与恢复](alignment/policy_reference_alignment/recovery_render_7292023/README.md)。

## 2026-11-24T20:04:04.310213+00:00 两组完整5k训练/恢复/独立审核完成，首批开发评测已提交

原7287300/7287301真实COMPLETED0:0，分别两次allocation4132+4821秒、4120+4110秒；最终CPU7287407/7287408 COMPLETED71/57秒。各5000个保留动作更新、4834次有效video FM、308训练episodes/4880不同RGB窗、每任务500次、0验证episodes进入训练。两组所有6份16/2500/5000状态仍保留完整FP32参数及AdamW/RNG，冷12501和实际物理动作恢复通过；不是只出现5000行日志。

终点对照动作FM/归一化六维MAE/验证KV KL=0.003073196/0.0120620907/2.39288604；对齐组=0.00313136034/0.0122019262/2.36386061。对齐组KL低1.2130%，MAE高1.1593%、FM高1.8926%。辅助目标仍有验证进展，不能称已平台或由loss推断控制收益。CPU7291472实际COMPLETED9秒，全部10000原始行、10验证点及5个实际GPU allocations独立核实；本轮资格+两组主训练18091GPU秒=5.025278GPUh，包含加载/验证/保存/丢弃探针，不含旧复用组、此前reference primitive、新开发评测或旧head codec资格。未按曲线改终点或选checkpoint。

开发调度7287410/7287411运行，首片clean20 GPU7291500/7291543已提交，当前尚无新增有效rollout或成功率。每组仍固定20 clean+120已暴露LIBERO10/Long Plus视觉开发案例，主报告7287569及共同起点上下文7290312原依赖保持。未运行结果保持unavailable，不混入v3正式表格，不重跑旧真实失败。两组共同从已有clean腕部定位监督的v18410k开始，不叫原始发布C0或新action head从头训练。

独立旧完整头codec资格：CPU7290758 COMPLETED124秒，GPU7290775在合格H10001218实际COMPLETED630秒。170728200个FP32可训练参数的旧v6完整状态，1,730,066,740B字节平面gzip在全新runtime冷恢复后，全部参数/AdamW/RNG的实际5001更新及更新前后8×7物理动作逐值相同。两次探针均恢复丢弃，0保留更新/新模型/rollout/Shared资产，原2.049GB文件SHA不变。仅证明这份旧完整头的格式和一个窗口；未采用新格式于当前实验，未新增完整头正式训练。内测GPU allocated峰约8.71GB只属此单窗口，不能直接与其他Slurm采样峰比较。

只读CPU7290934 COMPLETED723秒，新增4KiB–1MiB范围169691 inode/39.247GB完整SHA、0错误，2402个字节相同组的未核权限/写者上界888180224B；0合并/回收，不当容量信用。先前实际释放1.0216GB仍有效；最新dispatch实际容量见快照，保持400GB硬上限。另CPU7291376 COMPLETED12秒，真实当前关系loss对合成每视角均值/正尺度/通道旋转不敏感，而普通attention可改变。是损失可辨识范围的数值证明，不是实际策略干预或OOD根因，动作/reference及共享参数仍能间接约束这些方向。当前训练源码103/组与主报告锁保持不变。

[完整学习/成本报告](alignment/policy_reference_alignment/training_report/CPU_7291472/findings.md) · [验证曲线](alignment/policy_reference_alignment/training_report/CPU_7291472/validation_losses.png) · [原始训练曲线](alignment/policy_reference_alignment/training_report/CPU_7291472/training_losses.png) · [损失范围CPU证明](alignment/policy_reference_alignment/loss_invariance/CPU_7291376/findings.md)。

## 2026-11-24T19:03:52.541687+00:00 实际释放1.0216GB、379原路径校验通过；两组5k继续运行

原GPU7287300/7287301均仍RUNNING，最新持久新更新3700/5000与3450/5000。两组冷恢复12501已通过；本轮新增有效rollout0，成功率unavailable。第二段更新中位1.432/1.396秒，已读取前缀所有loss/gradient norm有限；不是5000完成。固定主审计→各140开发案例→主报告的原依赖不变，未扩步或修改教师/头/损失。

新增CPU7290311实际COMPLETED2秒，完整140例checkpoint SHA、protocol、任务/扰动字段核对：共同v18410k为clean20/20、Plus72/120；旧无辅助15k为20/20、66/120；旧KV.01为19/20、65/120。共同10k仅作不同续训预算的描述参照；主因果比较仍是新同样带参考的两组。独立上下文报告7290312已依赖原主报告7287569，预先锁定全部案例和来源，不改主报告源码，不额外跑rollout。不能将恢复续训丢失的分数当作新的encoder alignment收益。

CPU7290446实际COMPLETED379秒，独立审核7290528 COMPLETED8秒：9组历史冻结源码/metadata的379个路径SHA、size/UID/GID/mode/ACL/xattrs全部保留，370个重复inode原子合并，原元数据及回滚日志保留。Shared实际398690150400→397668582400B，实测净降与释放重复inode blocks均1021568000B；0唯一内容删除、0 checkpoint/主评测改变。合并后的快照共享inode及canonical mtime，原身份和mtime在manifest中保留，后续独立编辑须先复制。两组各103训练来源及主报告锁全部不变。此前0秒CPU7290434因准备阶段网络不可达、计划未生成而在任何Shared修改前失败；修正后同源重交，旧日志未删。

[共同起点上下文](alignment/policy_reference_alignment/initialization_context/historical_CPU_7290311/findings.md) · [空间独立审核](alignment/policy_reference_alignment/asset_catalog/preservation_audit_CPU_7290528/summary.json) · [当前执行](alignment/policy_reference_alignment/current_result.md)。

## 2026-11-24T18:42:37.361200+00:00 两组中点保存与真实跨节点冷恢复通过，5000步仍运行

原作业7287300/7287301均在第二个H100 allocation实际RUNNING；当前已持久记录的新更新分别2850/5000和2550/5000（含资格16步）。两组12500完整FP32/AdamW/RNG已保存，跨节点恢复后实际12501与保存前探测的完整状态、loss逐值相同。首次allocation耗时4132/4120秒均保留计费记录；未因观察超时重启，其他项目作业未改。

固定2500步CPU7290220实际COMPLETED10秒，读取全部5000条真实更新和8个验证点，独立SHA/来源核对通过，图已查看。对照动作FM/MAE/KV KL=0.00307049072/0.0120542511/2.39258821；对齐组=0.00311324193/0.0121718598/2.37579638。相对对照KL−0.7018%，动作MAE+0.9757%、FM+1.3923%；当前仅表示目标学习，不能说明控制收益、平台或收敛。保留固定5000终点，训练源码两组各103项及主报告锁均未变。

两组最终审计7287407/7287408→开发调度7287410/7287411→主报告7287569的afterok依赖完整。新增有效rollout仍0，成功率unavailable；每组预锁20 clean+120已暴露Long/10 Plus视觉开发子集，不能叫完整或未见正式测试。共同v18410k包含既有clean腕部定位监督，现有784-token动作专家保留，并非发布原始C0或从头训练动作头；对照衡量新增阶段的增量。未据中点改权重/步数/案例。

[中点报告](alignment/policy_reference_alignment/learning_midpoint/CPU_7290220/findings.md) · [验证曲线](alignment/policy_reference_alignment/learning_midpoint/CPU_7290220/validation_losses.png) · [实际状态快照](alignment/policy_reference_alignment/progress_readback/20261124T184237Z/summary.json)。

## 2026-11-24T17:23:16.686496+00:00 第1000步真实学习曲线完成；两组继续5000

CPU7288544 COMPLETED466秒，真实2000行/6个固定验证点及图表核对。两组已覆盖308train episodes、1000不同窗口、0val train，videoFM同971次。KV验证2.384265vs对照2.393581（−0.389%），连续MAE0.01207203vs0.01203883（+0.276%），动作差区间包含0，尚无控制收益证据。5k GPU7287300/01继续RUNNING，未新增OOD。共同v184既有1250槽clean腕部监督来源补清，新增报告称继续训练对照，不改旧表。

[学习曲线实测](alignment/policy_reference_alignment/learning_prefix/CPU_7288544/findings.md) · [共同起点来源](alignment/policy_reference_alignment/baseline_lineage/findings.md)。

## 2026-11-24T16:55:30.625320+00:00 两组配对5000步已实际更新，起点142窗口验证逐项复现

7287300/01均实际RUNNING/H100/COE。已观测global10112与10070（新保留112与70，含资格16），约1.40秒/更新；不是5000已完成。两组common10000的全部142窗口JSON逐项复现旧C0，10016完整验证已存。CPU7287919/7288043分别COMPLETED11/5秒，注册参数轨迹差已测、旧原生16与本轮原生16全参数/AdamW/RNG摘要相同。无新OOD；全12500冷恢复及固定15000/各140开发案例链保留。

[真实更新与来源](alignment/policy_reference_alignment/current_result.md)。

## 2026-11-24T16:37:27.560806+00:00 新配对16步及完整恢复已完成；独立CPU通过，5000步等待资源

GPU7287194 COMPLETED908秒，CPU7287295 COMPLETED39秒。原生/零权重17步全参数/AdamW/RNG逐值回归、10固定clean训练窗梯度、两组16保留更新与完整冷恢复/下一更新/物理动作一致均通过。两组7287300/01依赖已释放，COE/coe-ice PENDING Priority，未完成5000或新OOD。固定每组clean20+Plus120开发评测链已提交；不改旧正式结果。

[实际记录与执行链](alignment/policy_reference_alignment/current_result.md)。

## 2026-11-24T16:17:41.375269+00:00 新配对实验已实现并提交，CPU准入完成、GPU排队

两组5000步及固定20clean+120Plus开发评测依赖链已提交。CPU7287189完成387秒，Shared398327228928B，预留后399839228928B<400GB。GPU资格7287194仍PENDING；两组训练7287300/7287301与开发调度7287410/7287411仅已提交，0新增训练/rollout成绩。COE切换被当前50作业上限拒绝，ICE原任务保留；不改其他项目。

[真实执行状态](alignment/policy_reference_alignment/current_result.md)。

## 2026-11-24T15:55:34.461427+00:00 新参考约束对照配置锁定，mask梯度CPU检查完成

新独立目录policy_reference_alignment锁定两组：C0参考系数均1，K/V系数分别0/0.01；共同v18410k+完整AdamW独立续5000计划，教师/层/784接口/动作头/LR/样本噪声顺序保持。不是从头训练完整head，不加增强/动作创新量权重，不混旧正式集。

CPU7286933实际COMPLETED0:0/109秒，原padded8维/4draws的mask loss通过有效梯度、padding/无效时刻零梯度、teacher无梯度与NaN边界检查。此前真实参考GPU80项仅NoGrad/eval通过；新训练模式、17步回归、16更新/完整AdamW冷恢复及两组5000均未运行。没有新增策略或OOD成绩；下一工作是实现并执行这些真实资格，未经门槛不启动主训练。[锁定配置与真实边界](alignment/policy_reference_alignment/README.md)。

## 2026-11-24T15:40:39.131585+00:00 真实固定C0参考80/80通过，尚无新训练或控制成绩

GPU7286476实际COMPLETED0:0/398秒，4端点×20clean窗口的普通FM80/80复现、固定共同C0参考80/80逐元素一致，student参数/buffer/注册冻结base/optimizer状态及全局RNG保持；未来RGB毒化2项通过。首次新脚本取消203秒保留，两次新资格分配合计601GPU秒。0优化器step/评分/Shared资产，不计为新策略或OOD收益。

raw summary硬编码shape7错误明确拒用；实际动态guard与固定loader证明训练padded8维/4draws，环境7维。raw未mask的全输出差异不当有效动作误差，mask后差异保持unavailable；原始source/JSON不覆盖。这是NoGrad/eval参考工具资格，训练梯度、零权重前缀、16更新及完整AdamW冷恢复仍未运行，下一步按此准入新方案。

[真实报告、报告字段纠错与下一门槛](alignment/c0_reference_primitive/gpu_check/findings.md)。

## 2026-11-24T15:19:12.998200+00:00 真实C0参考GPU验收已运行，保留一次新脚本纠错成本

GPU7286476实际RUNNING、H100/012-23/ece/ICE-coc，严格恢复模型权重已完成。固定四点/20clean窗口，0新增策略更新/评分/Shared资产，旧140报告保持。首次7286422在0测量时因发现新脚本错误batch1断言而取消，203GPU秒如实计费；已保留源码、plan和日志，新断言要求原4次diffusion重复，未修改原模型协议/案例。

训练8维（末维mask0），环境7维；新worker核心按实际item形状检查。硬编码summary shape7的元数据错误单独记录，独立报告须修正并保留原始结果；未掩盖为模型问题，也不把未mask全输出差异当控制收益。验收仍未完成。[实际计划、状态与纠错范围](alignment/c0_reference_primitive/gpu_check/README.md)。

## 2026-11-24T14:59:47.246527+00:00 后续容量只读检查完成，未准入新训练

CPU7286215实际COMPLETED0:0/111秒，全Shared观测398,327,228,928B；加假设新总资产1GB与其他512MB预留=399,839,228,928B<400GB。0Shared修改/旧资产删除。该结果是观测，不是实际预留或训练准入；后续写入必须持锁实时复查。原140评测/报告全部完成；真实C0参考GPU验收尚未实现或提交，下一步按独立范围执行，不重新补跑旧评测。

[真实容量、源码与Slurm](alignment/c0_reference_primitive/capacity_CPU_7286215/summary.json) · [下一GPU范围与未完成门槛](alignment/c0_reference_primitive/NEXT_GPU_SCOPE.md)。

## 2026-11-24T14:56:49.270988+00:00 固定5000更新与140条开发评测/报告全部完成，无OOD净收益

原最终GPU7285687实际COMPLETED0:0/1158秒，全部7分片140案例已审核；调度7284010、监督7284011和结果CPU7286116均COMPLETED0:0。高权重clean19/20、OOD65/120；0.001为20/20、65/120；匹配无新增KV20/20、66/120；共同10k20/20、72/120。高权重相对匹配6赢7输，相对低权重6赢6输；不追求正结果、不重新评测正式集或真实失败。

0.01相对0.001验证KL−1.502%、动作MAE+2.740%（58/71 episode变差），相关参数确已变化，但无控制净收益。所选高权重完整分配共4.79361GPU小时，含原失败/零策略诊断，不冒充全项目费用；旧控制复用，不计新seed。下一步为真实C0参考GPU验收，CPU小网络通过不是准入训练；新容量只读CPU7286215已提交，不删除旧资产或恢复历史hold。整体目标仍未达成。

[完整四组表、逐例/成本与下一决定](alignment/native_kv_weight_followup/current_result.md) · [英文图](alignment/native_kv_weight_followup/progress_readback/fixed_prefix_OOD120_20261124T144800Z/four_arm_success_rates.png)。

## 2026-11-24T14:41:57.318035+00:00 固定C0参考前向小型CPU原语完成，真实策略未准入

CPU7285875实际COMPLETED0:0/120秒；小网络8项状态/别名/RNG/梯度/异常检查通过，含3次合成SGD更新，0策略更新/GPU调用/rollout/Shared写入。源码按同一绝对路径核对提交前与执行后完整SHA。它只验证工具，不代表真实Cosmos/CUDA/AdamW/动作通路已通过；新GPU或训练尚未启动。

当前原140评测继续。后续任何C0参考方案仍须等待完整结果、真实模型资格与400GB容量；旧hold/增强不恢复。[CPU原语的真实边界与全部回执](alignment/c0_reference_primitive/README.md)。

## 2026-11-24T14:30:08.871110+00:00 OOD前100已审核：高权重61/100、低权重62/100、匹配64/100

新增累计120/140条有效评测；高权重clean19/20，其余三组20/20。固定OOD前100/120，高权重61/100、低权重62/100、匹配无新增KV64/100、共同10k69/100。相对匹配3新增成功/6失去成功，相对低权重4/5；仍无净收益。高权重三类光照33/36、背景10/32、传感器18/32，前缀不等同完整Plus或新正式测试。

原GPU7285369实际COMPLETED0:0/815秒，20案例和原严格reset/IPC审核通过；最后原GPU7285687已实际RUNNING，调度7284010/监督7284011运行。剩余20个固定OOD，不重跑真实失败、不改权重/教师/头/LR或新增训练。

已完成前缀评测7210GPU秒（含失败842秒与诊断449秒），训练8889秒，所选已完成分配合计4.47194GPU小时，不计未完成分配、复用控制或旧研究。[全部逐案例/来源和费用](alignment/native_kv_weight_followup/progress_readback/fixed_prefix_OOD100_20261124T142906Z/findings.md) · [旧机制与实际状态核对](alignment/native_kv_weight_followup/prior_method_review/findings.md)。

## 2026-11-24T14:21:31.642621+00:00 旧方法只读核对完成，未恢复历史hold或增强

核对已有终态记录而非README计划快照：v123旧DINO投影OOD67/120、限幅62/120，描述区间含零；v126未来噪声一致性61/120、匹配65/120。v72实际到10k后hold，不是20k已完成；其anchor为视觉读出监督。不同历史配方不混入当前四组表。v370生产7238640/另一历史7241684仍JobHeldUser，不释放；取消的v417不冒称已训练失败，旧Plus外观训练配方不复用。

本次0新训练/GPU申请/rollout/Shared写入，当前7285369固定评测继续。[关键机制、实际状态与来源SHA](alignment/native_kv_weight_followup/prior_method_review/findings.md)。

## 2026-11-24T14:15:17.537395+00:00 OOD前80已审核：高低权重46/80，匹配对照48/80

新增累计100/140条有效评测，clean19/20（其余三组20/20）；固定OOD前80/120，0.01与0.001均46/80（57.5%），匹配无新增KV48/80（60%），共同10k53/80（66.25%）。相对匹配3新增成功/5失去成功，相对0.001为4/4；相同总分不代表逐案例结果相同，仍无可信净收益。高权重光照25/28、背景8/28、传感器13/24，是前缀而非全120或完整Plus。

原GPU7284625实际COMPLETED0:0/1115秒，原reset/IPC与20案例审核通过；较慢启动未改worker或重启，一次只读CPU观察未得到进程映射，不作为原因解释。下一原流水线GPU7285369已实际RUNNING，调度7284010/监督7284011运行；剩余40个固定OOD继续，不改因素、不新增训练或重跑真实失败。

本前缀评测含失败842秒/零策略诊断449秒共6395GPU秒，训练8889秒，所选已完成分配合计4.24556GPU小时；尚未完成分配、复用控制和其他研究排除。[全部逐案例配对及真实费用](alignment/native_kv_weight_followup/progress_readback/fixed_prefix_OOD080_20261124T141416Z/findings.md)。

## 2026-11-24T14:07:19.300802+00:00 第四批OOD原验收通过，启动后计分继续

原GPU7284625在合格012-18 H100实际RUNNING；原4次canonical reset和8×7 IPC物理动作逐字节一致，实际进入scoring。启动较慢期间未重启、改模型或放宽检查；一次独立CPU-only只读step未取得cgroup进程映射，该空结果不能推断停止或根因，原worker自行继续。两个CPU调度7284010/监督7284011仍运行。

累计仍80/140已审核；60个固定OOD含当前分片仍待完整执行/审核，不把当前部分计分混入表格，不重跑真实失败、不改方法或训练预算。[Slurm、严格验收与只读观察记录](alignment/native_kv_weight_followup/progress_readback/startup_inspection_20261124T140226Z/qualified_scoring.json)。

## 2026-11-24T13:59:59.052103+00:00 完整5000步终点参数差异CPU实测完成

CPU7284885实际COMPLETED0:0/46秒，四个已有checkpoint的336个FP32张量/8,160,256参数读取并核对指纹，0模型/仿真/GPU调用、0训练或Shared写入。相对匹配原生15k，video LoRA数学B@A差值/原生自身更新范数：0.001为9.48%、0.01为97.01%；bridge原始参数对应8.90%/72.65%。不能再把未观察到控制收益简单归结为对齐完全未改变模型。

上述是完整训练轨迹差，包含主loss与AdamW交互，不是单独辅助梯度、整个视频主干变化百分比、BF16表示变化或控制贡献。固定140条评测继续；不据此新增训练、加权或修改方法。[原始数据、中文解释与限制](alignment/native_kv_weight_followup/parameter_readback/interpretation.md)。

## 2026-11-24T13:46:28.026191+00:00 OOD前60已审核：高低权重35/60，匹配对照36/60

新增累计80/140条有效评测，clean19/20（其余三组20/20）；固定OOD前60/120，0.01与0.001均35/60，匹配无新增KV36/60，共同10k41/60。三类各20个案例：高权重光照18/20、背景7/20、传感器10/20。相对匹配1新增成功/2失去成功，相对0.001为1/1，未证明OOD净收益；仍是单seed已暴露开发子集。

原GPU7284009实际COMPLETED0:0/983秒，严格reset/IPC和逐案例审核通过；下一原流水线GPU7284625实际PENDING，调度7284010/监督7284011运行。剩余60个固定OOD，不重复真实失败、不改模型因素/终点或案例。前缀评测含失败842秒及诊断449秒共5280GPU秒，训练8889秒，所选已完成分配合计3.93583GPU小时；不包含未完成分配、复用控制或旧研究。

[真实逐案例配对与成本](alignment/native_kv_weight_followup/progress_readback/fixed_prefix_OOD060_20261124T134504Z/findings.md) · [既有clean验证逐episode分析](alignment/native_kv_weight_followup/validation_readback/CPU_20261124T134331Z/findings.md)。

## 2026-11-24T13:44:24.931881+00:00 已有clean验证逐episode分析完成：较强对齐动作误差普遍上升

新CPU分析只读取锁定终点的142个验证窗口/71个episode，六组预先固定配对，0训练/模型/仿真/GPU调用，不选checkpoint、不使用OOD输入。权重0.01相对0.001 MAE+2.740%，58/71 episode增加；相对匹配原生15k MAE+2.688%，53/71增加。已有平均动作误差退化不只是少数窗口拉高；这不是闭环成功率或多训练seed显著性，不能用作已证明的OOD因果解释。固定140条开发评测继续，不改变任何因素。

[全部指标、逐窗口差值与固定分析协议](alignment/native_kv_weight_followup/validation_readback/CPU_20261124T134331Z/findings.md)。

## 2026-11-24T13:35:34.679064+00:00 恢复分配原严格reset/IPC全部通过，真实计分中

GPU7284009实际RUNNING；该分配4次canonical reset逐字段/图像精确，IPC的8×7物理动作逐字节一致，worker进入scoring。调度7284010与监督7284011运行。该结果证明本次执行资格，不证明历史渲染差异根因，也不算新任务成功。原模型/方法/83科学源码、固定案例和随机数规则保持；此前60条审核结果保留，80个OOD仍待完整执行和审核，不因中途结果调参或重跑真实失败。

[实际reset、IPC和Slurm凭据](alignment/native_kv_weight_followup/progress_readback/qualified_scoring_20261124T133534Z/observation.json)。

## 2026-11-24T13:29:47.650039+00:00 固定OOD评测在已诊断节点实际启动

原请求7284009已获配012-18 H100，实际RUNNING；调度7284010、监督7284011保留。此前16次零策略reset通过是资格诊断，新分配仍需原canonical reset、C0动作与IPC验收；启动不算新增有效rollout。已审核保持60/140：clean19/20、OOD24/40；剩余80个固定OOD，不重复已完成案例、不续训或修改方法。

[实时Slurm证据与结果来源](alignment/native_kv_weight_followup/progress_readback/qualified_worker_started_20261124T132947Z/observation.json)。

## 2026-11-24T13:16:46.901130+00:00 零策略诊断16/16通过，原OOD评测请求在合格节点恢复

实际诊断7283401 COMPLETED0:0/449秒，A/B原环境与C/D固定Python hash均4/4 canonical精确；对应31场景数组、编译XML、GL一致。没有复现原差异，不支持hashseed解释；根因仍未知，不改生产随机设置。16次reset不是任务rollout。原失败842秒与449秒诊断都真实计费，不记策略失败。

新GPU7284009当前PENDING，ICE/coc/H100、指定已测试012-18节点、保留原8CPU/96G/40分钟；新分配仍须完整原reset/IPC验收。调度7284010/监督7284011已RUNNING，资源入口及原body SHA另存，83科学源码保持不变。只提交剩余shard3–6，已有60有效结果不重复；80OOD尚未完成，不新增训练或改方法。

现有效clean19/20、OOD前40为24/40（匹配/0.001均24/40），整体收益仍未证明。已完成本前缀及基础设施4297秒+训练8889秒=3.66278GPU小时，当前未完成分配费用保持未完成。

[完整实测诊断、恢复入口与实际费用](alignment/native_kv_weight_followup/renderer_reset_diagnosis_7282829/README.md)。

## 2026-11-24T12:46:30.279813+00:00 第三批OOD再次零动作reset失败，零策略GPU诊断PENDING

原GPU7282829在同一010-30节点的另一GPU分配上canonical RGB失败，物理状态/proprio/指令逐值一致，0策略执行；471秒费用和原路径错误记录保留。此前该节点另一分配已通过并产生有效20例，所以节点排除本身未解释原因。调度7282391与监督7282392均已因终态退出，不再标running。

现有60有效结果不变：clean19/20、OOD前40为24/40（匹配及低权重也24/40），剩余80OOD未执行。实际新诊断7283401为PENDING，同一H100上四个独立进程检查继承环境/固定Python hash，0模型加载/动作推理/训练；四条件结果未测保持unavailable。原canonical gate、案例及83科学源码不变，未据中途成绩改参数。

两次失败累计842GPU秒，不计策略失败。已完成前缀及失败费用3848秒+训练8889秒=3.53806GPU小时，诊断与后续未完成费用不填。只读报告所有计数和逐例配对复现，新增来源快照可追溯。

[实际失败、图像对比、诊断方案与费用](alignment/native_kv_weight_followup/renderer_reset_diagnosis_7282829/README.md)。

## 2026-11-24T12:14:36.556834+00:00 OOD前40已审核：新旧两权重和匹配对照均24/40，下一批PENDING

新增累计60/140条有效评测：clean19/20（0.001、匹配对照和共同10k均20/20）；固定OOD前40/120，新0.01为24/40（60%），0.001及匹配对照也均24/40，共同10k为29/40。相对匹配及低权重均1新增成功/1失去成功，没有净收益；仍只是单seed已暴露开发前缀，不称完整Plus或最终OOD结论。

恢复GPU7282390实际COMPLETED0:0/1119秒，原严格reset/IPC及20条逐案例审核通过；原失败7282034的371秒保留，不混作策略失败。下一GPU7282829当前PENDING，恢复调度7282391与监督7282392继续，剩余80OOD固定案例。83科学源码及另外记录的节点排除wrapper保持；不改参数、加训练或挑案例。

实际已完成前缀评测3377GPU秒（含失败371秒），训练相关8889秒，所选已完成分配合计3.40722GPU小时；不含正在排队/运行的后续分片、复用对照或其他旧研究。只读通用汇总已在真实20/40前缀执行，旧20前缀四组计数/逐例配对完全复现，0新增GPU调用或训练。

[全部计数、逐案例CSV、费用及源码快照](alignment/native_kv_weight_followup/progress_readback/fixed_prefix_OOD040_20261124T121325Z/findings.md)。

## 2026-11-24T12:02:35.161827+00:00 恢复GPU精确reset与IPC均通过，OOD实际scoring继续

替代GPU7282390在010-30 H100实际RUNNING，原四次canonical初始化逐字节一致、进程间物理动作逐字节一致；worker进入实际scoring，调度7282391/监督7282392运行。全部检查与83原科学源码未变，恢复入口wrapper SHA另核对。已有40有效案例保持，剩余100OOD继续原计划；新分片尚未审核，不能把恢复资格通过算作新增成功。

原GPU7282034的0动作图像检查失败、原路径日志/数组及371GPU秒费用保留；原始差异根因尚未确定。本次操作恢复不计为alignment方法贡献，也未重跑真实策略失败。

[实际恢复资格与完整失败记录](alignment/native_kv_weight_followup/renderer_reset_recovery_7282034/README.md)。

## 2026-11-24T11:54:54.466762+00:00 第二批OOD零动作reset失败已归档，恢复作业已提交

原GPU7282034在010-20节点canonical初始RGB检查失败，物理状态/proprio/指令逐值一致，尚未加载策略、0scored rollout；371GPU秒计入基础设施成本，不记策略失败。失败图像差异为外部5.33%/腕部2.11%的RGB元素，不能忽略；根因尚未确定。旧日志和失败运行目录保持原路径，已有40有效结果保留。原调度7281203/监督7278371均FAILED并归档。

实际新提交GPU7282390（已RUNNING，H100/010-30节点）、调度CPU7282391/监督CPU7282392（运行）。只增加该节点排除，复用原GPU入口、模型、140案例和全部严格reset/IPC/动作检查；恢复入口wrapper另记SHA，83原科学源码不变。本地0GPU范围fixture通过，不重复已完成shard0/1；新的GPU资格仍待验明，不能提前写恢复成功。原6个资格/训练/审核ID保留。

当前已审核仍clean19/20、首批OOD16/20（匹配及低权重17/20），剩余100OOD未完成，不续训或改参数。

[实际错误、像素对比、恢复入口与提交凭据](alignment/native_kv_weight_followup/renderer_reset_recovery_7282034/README.md)。

## 2026-11-24T11:39:42.072557+00:00 首批OOD20已审核：16/20，对照均17/20；下一批运行

本轮已审核40/140条：clean19/20（对照和0.001均20/20）；固定OOD前20为16/20（匹配无新增KV及0.001均17/20）。首批OOD光照8/背景8/传感器4，不是全部120或完整Plus。相对匹配和低权重，OOD0新增成功/1失去成功plus_t01_c1_v0_i07；clean失去clean_t05_i08。保留原失败，不重跑。

原GPU7281640实际COMPLETED0:0/1020秒；下一GPU7282034实际RUNNING，调度7281203及监督7278371运行。剩余100旧Plus开发案例继续固定计划；83科学源码SHA不变，没有依中途成绩改因素、续训或挑案例。当前未证明整体OOD收益，目标仍未完成。

[完整首批表格、逐例配对及作业凭据](alignment/native_kv_weight_followup/progress_readback/OOD20_verified_20261124T113942Z/findings.md)。

## 2026-11-24T11:22:21.515504+00:00 新权重clean20审核完成：19/20；原OOD作业已运行

新权重0.01固定终点clean为95%（19/20），GPU7281258实际COMPLETED0:0/867秒，20案例、checkpoint、protocol逐条审核通过。同预算无新增对齐与0.001均20/20；新失败clean_t05_i08保留，不重跑。这里只是单训练seed/20例已暴露开发集差异，不扩大为因果或普遍显著性。

原首批OOD_GPU7281640短暂配额等待后已实际RUNNING，COE/ece/H100，CPU调度7281203与监督7278371继续运行。剩余固定120旧Plus开发案例尚无审核成绩，继续原计划，不根据clean结果改教师/头/LR/权重、加步数或选中途checkpoint。83科学源码SHA保持。

[clean完整结果与真实OOD状态](alignment/native_kv_weight_followup/progress_readback/clean20_verified_20261124T112221Z/findings.md)。

## 2026-11-24T11:06:47.836306+00:00 第一批固定clean开发评测GPU已运行，成绩未出

独立审核7273786/87/88均COMPLETED0:0，完整5000更新与checkpoint/FP32参数/AdamW/RNG验明，训练/验证曲线已生成。CPU调度7281203和监督7278371运行；第一批GPU7281258已真实RUNNING，ICE/coc/ece、H100一张、8CPU/96G，对应固定20clean案例。尚无完成shard或新成功率；后续固定120个旧Plus开发案例，不把GPU启动当完成。

评测plan `92e29a277cfd46f0d11ae9fa0aca98f55e211e214b9f7fcd08bf0469967c3884`，checkpoint `ce65a58eda7216223ea9ac2eb0504f7f89c7dc4112a3bca05311748d19ed85c5`。全部140案例与原contract一致，83科学源码SHA不变；只用clean LIBERO-10训练，旧控制按固定协议复用，不计新seed，不混入旧v3正式表。

[真实评测启动/固定清单凭据](alignment/native_kv_weight_followup/progress_readback/development_started_20261124T110647Z/observation.json) · [完整学习曲线](alignment/native_kv_weight_followup/learning_review/CPU_7273788/learning_progress.md)。

## 2026-11-24T11:04:29.612324+00:00 全部独立审核和曲线完成，开发评测调度运行

CPU7273786、7273787、7273788均实际COMPLETED0:0，分别267/10/15秒。完整5000次同序更新、308训练episodes/4880窗口、分段checkpoint、完整FP32参数/AdamW/RNG及实际冷恢复均验明；83科学源码SHA不变。现有动作头和784-token保留，只改变辅助权重，不是从头训练完整action head。

实际训练相关8889GPU秒=2.46917GPU小时，包含资格1109秒、首段3665秒、CUDA失败105秒和末段4010秒；不冒充全项目费用或后续评测费用。训练原始点和全部固定验证点已生成曲线。0.01比0.001最终验证KL−1.502%、动作MAE+2.740%，这些不是控制成功率。

监督7278371已在真实前置完成后提交CPU7281203，现RUNNING。固定20clean+120已暴露Plus开发清单不变；截至本记录尚无新增闭环结果，不把调度运行当作rollout完成，也不启动额外训练或按中途结果选checkpoint。旧v3/v4和原低权重结果保留。

[实际审核/成本凭据](alignment/native_kv_weight_followup/progress_readback/CPU_audits_completed_20261124T110429Z/observation.json) · [完整学习曲线](alignment/native_kv_weight_followup/learning_review/CPU_7273788/learning_progress.md)。

## 2026-11-24T10:57:55.762696+00:00 固定5000更新与GPU保存恢复完成，独立CPU审核中

原GPU7273785实际COMPLETED0:0，最后分配4010秒；此前首段3665秒和CUDA初始化失败105秒须一并计费，不能只报最后一段。新增5000次保留更新已全部完成，308训练episodes、4880不同窗口。全局15000 checkpoint已保存91,007,425B，SHA `ce65a58eda7216223ea9ac2eb0504f7f89c7dc4112a3bca05311748d19ed85c5`。GPU内完整参数/AdamW/RNG和动作恢复通过，跨分配实际12501逐值验收通过。83科学源码SHA保持不变，教师/头/LR/数据/噪声/原生784-token与冻结终点未改。

固定验证142窗口/71episodes；辅助20窗口/10episodes。同预算0.001→0.01：actionFM0.003106715→0.003180603（+2.378%），MAE0.012054923→0.012385240（+2.740%），原始KL2.390258014→2.354348707（−1.502%）。辅助拟合变化不能直接作为控制收益。独立CPU7273786运行，7273787/7273788待依赖，监督7278371运行；终点尚未通过全部CPU审核，固定20clean+120旧Plus开发评测尚未运行。

新保存时程序已执行原持锁额度检查；此前只读Shared快照398,194,906,624B及含预留399,134,703,872B不冒充保存后的当前du。没有删除旧资产或重跑旧v3正式评测。

[实际终点与来源凭据](alignment/native_kv_weight_followup/progress_readback/endpoint_gpu_completed_20261124T105755Z/observation.json)。

## 2026-11-24T09:56:07.261539+00:00 第二段真实冷恢复通过，原5000步实验继续运行

原GPU7273785在ICE/coc的H100节点compute-node实际RUNNING（Restarts2，4CPU/96G）。CUDA检查、C0暂存和模型加载均通过；已加载12500 checkpoint，实际更新12501的loss记录和完整参数/AdamW/RNG摘要与上一分配预存探针逐值一致。83项冻结科学源码SHA一致，没有从头训练、放宽容差或修改方法。

本次观测实际已写至全局12524，即本轮累计2524/5000保留更新；这不是5000完成。原CPU审核7273786–7273788仍等依赖，监督7278371运行；固定20 clean+120旧Plus开发评测尚未运行。已有低权重完整结果仍20/20 clean、65/120 OOD，对照66/120，不能据当前loss变化宣称新收益。

[真实冷恢复与Slurm凭据](alignment/native_kv_weight_followup/progress_readback/cold_resume_20261124T095607Z/observation.json)。

## 2026-11-24T09:46:10.504359+00:00 真实完整头编码成本已CPU测量，未采纳格式或启动新训练

CPU7278803实际COMPLETED0:0/359秒。旧v6完整170,728,200可训练参数状态（动作及bridge167,287,560）原文件2,049,511,589B；普通gzip3为1,890,672,022B，字节平面重排+gzip3为1,730,066,740B。CPU解码后参数/dtype/shape/AdamW/RNG逻辑值哈希完全一致，原checkpoint文件SHA不变；这是RAM大小测量，0Shared新资产/0GPU/0新更新/0rollout。

新的编码不保留原archive字节布局，实际完整模型GPU冷恢复/下一步尚未验明。用已有Shared快照再加单份状态与其他512MB预留已400,436,973,364B，尚不含当前剩余资产和原子保存副本，因此没有据此启动完整头新训练或改当前格式。当前0.01分支仍2500已保存、原7273785在ICE/coc等待，新7278371监督运行；5000和新140评测未完成。

[实际完整头大小与容量边界](alignment/checkpoint_codec_feasibility/full_action_head/README.md)。

## 2026-11-24T09:23:15.893021+00:00 同一主训练请求改用已授权ICE/coc，新监督器已运行

原GPU7273785仅在PENDING且核对UID/ece/本项目命令后从coe-gpu/coe-ice迁到ice-gpu/coc-ice；Slurm已接受，ID/Restarts2/4CPU/96G/实际01:22:00和2,500步checkpoint不变，0新GPU请求。该队列当时本用户无运行GPU，且有处于MIXED+PLANNED状态的H100空闲计数（CUDA可用性仍须在真实分配中检验）；不保证即刻获配，当前PENDING（Priority）。没有改其他项目作业或使用未授权QOS。

旧监督CPU7277917会将主请求自动迁回COE，已只替换本项目这一监督器：先归档、核验取消终态和锁释放，原监督代码加明确主请求豁免wrapper；新CPU7278371真实RUNNING。双份代码SHA与本地0Slurm调用scope检查保留；所有原六阶段ID、终态/依赖/额度重试逻辑保持。83科学源码及方法因素、原5000终点/140开发案例均未改。实际跨分配恢复和第2501更新仍待验收，新闭环成绩仍空。

[迁移与真实监督证据](alignment/native_kv_weight_followup/ice_queue_preference_recovery/README.md)。

## 2026-11-24T09:07:35.738742+00:00 CUDA初始化失败已归档、同ID恢复；731MB保全已真实完成

原GPU7273785第二次分配在011-28节点CUDA初始化失败，105秒、退出1:0，尚未进入segments模块或加载模型，0新增更新；2,500步checkpoint及全部83源码保留。已成功requeue同一ID（Restarts2），排除该节点并保留历史010-25/013-3排除列表；原三个CPU审核依赖重新挂接。当前PENDING（Priority）、4CPU/96G，实际TimeLimit01:22:00处于原75–90分钟范围。跨分配第2501实际更新仍未验收，不能写5000完成。

旧监督CPU7274045因正确检测失败而退出，错误/源码/状态归档；相同代码的新CPU7277917已RUNNING。没有新GPU作业或从头训练，也没有改教师、权重、LR、数据、噪声、动作协议或容差。旧失败JSON是历史记录，当前状态以新监督器的实际Slurm及tail_status为准。

空间保全CPU7277756已COMPLETED0:0/324秒：71组旧初始观察重复数据的4,402原路径、全部SHA和UID/GID/mode/ACL/xattrs前后核验，4331重复inode改硬链接，0独有内容删除。真实Shared398,925,985,280→398,194,906,624B，节约731,078,656B；原每路径mtime归档，合并后共享规范mtime，不宣称全部元数据未变。只处理旧v100–350评测NPZ，正式/增强/当前资产与checkpoint均排除，训练数据划分未变。

[真实CUDA失败与恢复](alignment/native_kv_weight_followup/cuda_initialization_recovery/README.md) · [空间保全完整证据](alignment/storage_preservation_20261123/initial_observation_preservation/README.md) · [当前2500验证曲线](alignment/native_kv_weight_followup/progress_readback/validation_12500/early_validation.png)。

## 2026-11-24T08:41:47.820373+00:00 教师背景诊断已存在：复用完成证据，未追加GPU

只读核对了旧v102的120个静态起点配对和v511的40个真实历史片段背景配对；7个原Slurm作业均COMPLETED0:0。教师并非严格背景不变：静态背景patch cosine中位外部0.7458/腕部0.6634；动态相对背景漂移较原生小，但时序方向保持较弱。已有证据不能证明策略失败因果，也不支持直接扩大未来动态监督或修改标准化。没有重新编码、训练、render或计分。

本轮固定0.01仍待原作业7273785第二次分配，2500已保存，CPU4资源override已记录；5000与新140评测未完成。继续同一实验，不追加重复教师诊断，83科学源码不变。[现有教师证据与全部来源SHA](alignment/native_kv_weight_followup/teacher_existing_evidence/README.md)。

## 2026-11-24T08:33:45.249859+00:00 原第二段待运行请求适配4CPU碎片；数值冷恢复验收仍必需

原作业7273785（2500步已保存、Restarts1）仅在PENDING且核对用户/ece/本项目命令/目录后，CPU6→4、CPUsPerTask4、MinCPUsNode4；96G、H100一张、75–90分钟和合法QOS保持，未新增GPU请求或动其他项目。实际010-15节点当时余4CPU+1H100，增加可利用组合，不保证立刻获配。当前PENDING（Priority）。

模型/教师/层/损失/精度/LR/样本及噪声顺序/原5000终点与140案例不变，83份source SHA一致；Torch/OMP仍8线程。原SBATCH6CPU声明保留，实际override另记。旧4CPU评测固定chunk不等于训练普遍等价；新worker必须通过原有完整参数/AdamW/RNG、动作和第2501实际更新逐值验收，未通过不继续或放宽容差。无新增闭环成绩。

[准入、实时资源与实际更新证据](alignment/native_kv_weight_followup/second_allocation_cpu_fragment/README.md)。

## 2026-11-24T08:21:05.793166+00:00 首2500更新已保存并原地恢复；第二次GPU分配等待中

候选累计2500保留更新（资格16+首段2484），全部步骤/样本/权重/有限loss和梯度核对通过；2485个不同窗口、308训练episodes、每任务250次更新。第2501步边界探针已丢弃，不额外计作保留训练。保存checkpoint90,714,997B，压缩SHA已独立重读核验；原地完整参数/AdamW/RNG及动作恢复一致。状态摘要`6f9c46b95ab51d90548a024094b63921683898999e64c6eef26675794121a0dc`。

同一原作业7273785首段实际3665秒，按计划自requeue，当前PENDING（Priority），Restarts1；没有新增GPU作业或重做前2500步。日志中的CANCELLED DUE TO JOB REQUEUE是计划中的allocation结束，不是模型失败。跨分配恢复及实际第2501更新还未验收，不能提前写完成。CPU7274045继续运行监督后续链。

2500步实际验证：对低权重同预算点，KL2.390943766→2.371138310（−0.828%），动作FM0.003083071→0.003121727（+1.254%），MAE0.012088669→0.012273391（+1.528%）。辅助20窗口/10episodes均改善；动作MAE按71episodes均值21改善、50变差。辅助目标改善未转化为已证控制收益，新权重仍无rollout。继续固定5000终点和140开发案例，不改教师/头/LR/权重或挑中途checkpoint。

保存前真实Shared398,835,269,120B、自己的181,486,592B；含剩余本轮700MB和其他512MB预留的预计399,865,782,528B<400GB。此为保存前观测，不假称当前du；旧文件未删除，保存时强制复查cap。

[完整2500验证与原始拆分](alignment/native_kv_weight_followup/progress_readback/validation_12500/findings.md) · [当前验证曲线](alignment/native_kv_weight_followup/progress_readback/validation_12500/early_validation.png) · [实际保存与恢复凭据](alignment/native_kv_weight_followup/progress_readback/first2500_saved.json)。

## 2026-11-24T07:47:28.230759+00:00 新增1000步验证已实际完成：KL改善、动作误差略升

固定0.01实验已完成预定第11000步离线验证。对同样新增1000步的0.001分支：KL2.392589545→2.382377601（−0.427%）；动作FM0.003059392→0.003077681（+0.598%），动作MAE0.012047942→0.012110931（+0.523%）。所有20个辅助验证窗口/10episodes的KL均降低；动作MAE按episode均值26改善、45变差。不能把辅助loss降低当作控制收益，也不把本小幅动作误差变化直接当闭环成功率。

前1000次训练更新按冻结顺序/权重及有限值全部核对，访问全部308个训练episodes、1000个不同窗口，每任务100次更新；不是1000个独立示范。动作验证142窗口/71episodes与训练独立，教师KL仅20窗口/10episodes。当前GPU7273785继续RUNNING；新权重尚无rollout，继续固定5000终点和原140开发评测，不中途改因素或选有利checkpoint。旧v3正式结果不动。

[真实中途指标与逐窗口/episode配对](alignment/native_kv_weight_followup/progress_readback/validation_11000/findings.md) · [已测验证点图](alignment/native_kv_weight_followup/progress_readback/validation_11000/early_validation.png) · [完整随机头旧结果补充](alignment/native_kv_weight_followup/full_head_history/README.md)。

## 2026-11-24T07:38:47.449156+00:00 随机动作头历史补充核验完成，当前训练不变

旧v6确实训练过完整随机初始化动作模块及多层bridge，动作侧167,287,560参数，另video LoRA3,440,640；原生DiT内核151,922,176只是动作模块的一部分。无对齐基线完成过5000更新，在原四任务clean开发集0/4；当时5k完整OOD未运行。后来v111/v112的654万参数/20k/18-20clean是另一条路线。准确未完成项是“尚无控制充分的完整随机头配对对齐研究”，不能误写成“从未训练完整头”。

本次CPU7275133只读核验实际2.0495GB checkpoint完整SHA/参数表/optimizer与RNG及原Slurm/metadata，COMPLETED0:0/12秒。初次只读统计断言失败7275086已归档，未影响训练；旧文件/协议不改。当前固定0.01训练7273785真实RUNNING，已超过750新增更新，尚无新闭环结果；83科学source hash不变。

[三条路线及完整证据](alignment/native_kv_weight_followup/full_head_history/README.md)。

## 2026-11-24T07:18:20.477175+00:00 0.01分支通过GPU与独立CPU资格；5000步训练已真实获配

GPU7273783已COMPLETED0:0（1109秒），独立CPU7273784已COMPLETED0:0（13秒）。两个分支各16次保留更新、完整参数/AdamW/RNG冷恢复、恢复后动作和下一步逐值一致、无新增对齐的原生前17步一致均已验明。教师未进入执行策略。

原定训练7273785已在H100节点compute-node真实RUNNING，6CPU/96G/coe-gpu+coe-ice；之前运行分钟上限排队是历史状态。保留同一原请求，没有重复提交或修改其他项目作业。当前处于加载/初始验证，不能称5000更新已完成。新权重暂无rollout；旧0.001完整结果仍clean20/20、OOD65/120，对匹配66/120没有可信收益。[资格与实际分配凭据](alignment/native_kv_weight_followup/submission_recovery/qualification_passed_main_running.json)。

## 2026-11-24T07:13:09.508649+00:00 完整140条已完成；单因素权重后续正在GPU验收

| 设置 | clean | 已暴露LIBERO-Plus开发子集 |
|---|---:|---:|
| 共同v184 10k | 20/20（100%） | 72/120（60.0%） |
| 匹配无新增K/V对齐15k | 20/20（100%） | 66/120（55.0%） |
| K/V对齐0.001、15k | 20/20（100%） | 65/120（54.2%） |

原定新增5000更新、checkpoint/完整AdamW/RNG恢复和140条评测均已完成；最终CPU报告7266430已COMPLETED。相对匹配对照4例新增成功、5例失去成功，净−0.83个百分点，没有可信额外收益。光照35/40、背景11/40、传感器19/40；这是一个训练seed、已暴露的LIBERO-10/Long视觉开发子集，不是完整Plus或未见最终测试。无新增对齐的继续训练也低于共同起点，不能把全部退化归因于对齐。

唯一已预登记后续只改辅助权重0.001→0.01：独立恢复同一v184权重及完整AdamW，原生784-token、现有动作DiT、教师/层/学习率/clean数据与噪声顺序不变。独立CPU准入7273886已完成，预计整个共享空间399,865,782,528B<400,000,000,000B。GPU7273783真实RUNNING，两个分支均已执行16次更新，但冷恢复及17步原生前缀资格尚未审核；5000步GPU7273785仍PENDING依赖。不能把资格步数或排队当作正式训练完成。

原launcher7270413曾因CPU提交数上限失败；错误和旧源码均保留，已有六个作业ID保留，只修复资格依赖。CPU7274045正在合法额度内等待并只补交尚未提交的后续评测/报告阶段，不重新训练旧模型。mocked CPU重试测试全部通过，不代表GPU资格。所有旧结果与正式协议保留，训练不使用Plus或增强。

[完整结果与逐例得失](alignment/native_kv_alignment_followup/results_review/CPU_7266430/findings.md) · [训练曲线](alignment/native_kv_alignment_followup/learning_review/CPU_7262994/learning_progress.md) · [单因素后续](alignment/native_kv_weight_followup/README.md)。

## 2026-11-24T06:11:51.193550+00:00 前100个OOD已完成：62/100，匹配64/100；仅剩20

GPU7272380已COMPLETED0:0/841秒，原控制器完成20条逐例审核；累计原顺序前100：新KV62/100、匹配无新增KV64/100、共同10k69/100。对匹配2胜4负，当前没有收益证据；不是完整各类40case或完整Plus，最后20未完成。clean此前三者均20/20。

最后原作业7272894已在compute-node真实RUNNING，实际8CPU/96G/00:40:00；观察到已运行后没有做CPU/时间更新或重投。后续0.01独立权重实验仍0GPU训练，严格等待全部140及报告、实际容量准入。

[前100完整得失与来源](alignment/native_kv_alignment_followup/development/partial_reviews/first100/findings.md) · [最后请求观察及未改动记录](alignment/native_kv_alignment_followup/evaluation_cpu_fragment/last_shard_resource_7272894.json)。

## 2026-11-24T05:55:10.181706+00:00 原定前80个OOD已完成：46/80，匹配48/80；还剩40

GPU7271796已真实COMPLETED0:0，4CPU共1232秒，原控制器已逐case审核完整20条。本原顺序前80汇总为新KV46/80、匹配无新增KV48/80、共同10k53/80；对匹配2胜4负，当前没有额外收益证据。类别分母分别28/28/24，只是开发前缀，不是完整各类40或完整Plus。clean此前三者均20/20。

下一片7272380已在compute-node真实RUNNING，实际8CPU/96G/80分钟；没有为统一资源而修改或重投这个运行中作业。剩40个固定OOD尚未完成。0.01独立权重实验仍0GPU训练，继续等待原完整140及结果报告，数据/模型/案例/科学source52和后续source83均未改。

[前80真实配对、所有得失与来源](alignment/native_kv_alignment_followup/development/partial_reviews/first080/findings.md) · [下一片真实分配及保留原配置](alignment/native_kv_alignment_followup/evaluation_cpu_fragment/next_original_8CPU_already_running_7272380.json)。

## 2026-11-24T05:28:51.745588+00:00 前60个OOD已完成：35/60，匹配36/60，共同起点41/60

GPU7270767已COMPLETED0:0/840秒/4CPU，原调度器逐例审核了本片20条；新只读汇总器亦已核验原顺序前60案例/三个checkpoint与协议/真实Slurm完成和完整得失清单。新KV35/60、匹配无新增KV36/60、共同10k41/60；对匹配1胜2负，净-1例，尚无额外OOD收益。本前缀只含任务0–4，各类20case，不当作全120或完整Plus。剩余60未完成；clean仍20/20。

4CPU分片14分钟不是CPU速度因果比较，case和I/O条件不同；还复用现有IPC记录核对同一训练current/seed7，8CPU与4CPU下该固定8×7物理动作SHA完全相同，不能扩大为所有输入等价。下一原请求7271796已按真实4CPU完整验收依据改4CPU/MinCPU4/96G/45–60分钟，未重投或改模型/case。后续0.01训练仍等待完整140及报告。

[真实前60逐例配对与来源](alignment/native_kv_alignment_followup/development/partial_reviews/first060/findings.md) · [已有4vs8固定动作核对](alignment/native_kv_alignment_followup/evaluation_cpu_fragment/existing_IPC_four_vs_eight_exact.json)。

## 2026-11-24T05:14:30.933412+00:00 4CPU实际严格部署检查通过，原OOD分片正在计分

GPU7270767真实RUNNING；原四重置exact、C0 fixture、IPC物理动作bitwise以及固定15k checkpoint/fingerprint均通过，持久状态scoring。当前快照记录3条trial，整片20尚未完成/审核；已出现的真实520step失败保留，不为提高分数重跑。4CPU完整分片耗时仍未知，不能由部署fixture宣称全面4vs8数值等价或更快。

完整已审核结果仍clean20/20、前40OOD24/40；剩80尚未完成分片审核。下一权重实验仍0GPU训练，等待原全部140及报告。科学源码/模型/案例/RNG不变。

[真实4CPU部署与捕获快照](alignment/native_kv_alignment_followup/evaluation_cpu_fragment/four_core_deployment_verified.json) · [当前已审核子集](alignment/native_kv_alignment_followup/development/first40_OOD_findings.md)。

## 2026-11-24T05:09:40.039139+00:00 原GPU7270767已真正获配H100/4CPU，正初始化

同一个原定OOD分片3请求已RUNNING于compute-node，实际4CPU/96G、TimeLimit01:00:00；授权H100 preflight通过。尚未完成四重置、C0/checkpoint/IPC及20case计分，不能称4CPU等价验收或评测完成。此前PENDING是历史状态。

已有结果仍clean20/20、前40OOD24/40（匹配24/40，共同10k29/40），后80尚未完成；原140固定清单、case/RNG/模型/动作协议不改。后续0.01训练仍等待完整报告与容量准入。

[真实分配凭据](alignment/native_kv_alignment_followup/evaluation_cpu_fragment/actual_four_CPU_GPU_start.json) · [已完成子集](alignment/native_kv_alignment_followup/development/first40_OOD_findings.md)。

## 2026-11-24T05:07:41.242642+00:00 原GPU请求允许45–60分钟回填；仍在排队

同一GPU7270767现有TimeMin45分钟/TimeLimit60分钟/4CPU/96G。原控制器和资源辅助器仍RUNNING；无新rollout，前40OOD仍24/40，剩80未完成。4CPU实际耗时尚未知，原模型/案例/科学源码不变。[实际证据](alignment/native_kv_alignment_followup/evaluation_cpu_fragment/README.md)。

## 2026-11-24T04:55:23.648697+00:00 仅修正原待运行评测的资源请求，结果不变

GPU7270767还是原同一请求，当前4CPU/MinCPUsNode4/60分钟/96G，仍等待Slurm；没有取消重投或新增case。实际观察到H100+4CPU资源碎片，前三个评测峰值RSS约63–65GiB，因此不减内存。旧两个CPU辅助器会强制改回40分钟，已只替换这两个本实验的1CPU helper；新CPU7271036真实运行，scope/4CPU60min/8CPU40min检查通过。原评测主控制器7260528不动，科学source52和后续source83哈希全部不变。4CPU实际吞吐和严格GPU检查尚未运行，不能称已通过。

当前实测成绩仍clean20/20、原顺序前40OOD24/40（匹配24/40，共同起点29/40）；剩80未完成。独立权重0.01后续继续等待原完整140报告及实际容量准入。

[实际资源更改与冲突证据](alignment/native_kv_alignment_followup/evaluation_cpu_fragment/README.md) · [已完成的逐例子集](alignment/native_kv_alignment_followup/development/first40_OOD_findings.md)。

## 2026-11-24T04:38:09.154195+00:00 原定前40OOD已完成：24/40，匹配对照24/40；仍余80

新KV15k模型前40OOD24/40，同预算无新增KV对照24/40，共同10k29/40。相对匹配对照1新增成功/1失去成功，非逐例完全相同，净差0；相对共同点0胜5负。这只覆盖按原顺序前三任务全部及第四任务4例，不能外推全120/完整LIBERO-Plus，后80未完成。新clean此前20/20。GPU7269410已COMPLETED0:0/1153秒并被原控制器审核，下一片7270767已提交。

容量整改CPU7270635已完成339秒：59组旧诊断中460份完全相同副本改硬链接，全部519原路径及内容SHA保留，0独有内容删除，不触碰v3正式、增强或活动试验。团队实测398.628GB，加入下一轮700MB及其他512MB预留约399.840GB<400GB；原路径时间戳共享的限制在保全报告明确记录。独立权重0.01后续仍0GPU训练，CPU7270413等待原完整报告7266430，保存/准入仍实际重测cap。

[前40真实配对结果](alignment/native_kv_alignment_followup/development/first40_OOD_findings.md) · [字节不变保全证据](alignment/storage_preservation_20261123/small_reset_preservation/README.md) · [后续固定方案](alignment/native_kv_weight_followup/README.md)。

## 2026-11-24T04:20:23.511059+00:00 原配对模型继续评测；单因素权重后续仅完成CPU准备

原模型新增5000更新与恢复审核已完成，clean20/20；已审核首20OOD17/20，与匹配15k对照逐例相同。剩余100OOD尚未完成，其中下一片7269410真实RUNNING，不能发布全120成绩。原140与报告控制器保持，不重跑旧case。

唯一预登记后续固定辅助权重0.001→0.01已在独立目录完成CPU7270289（42秒）：数值训练/教师/恢复代码逐字相同、同308train episodes/4880窗口、零权重等价及0.01的非零AdamW下一步恢复通过。它不是Cosmos GPU验收，0新权重后续训练更新。CPU7270413严格等待原完整140报告7266430后，重新核对真实容量≤400GB，才可提交16步GPU资格→CPU→同序5000→开发评测依赖链。缺容量则在GPU提交前失败，不删旧资产、不放宽cap、不改教师/层/动作头/LR。

[后续独立入口](alignment/native_kv_weight_followup/README.md) · [实际CPU与排队凭据](alignment/native_kv_weight_followup/queued_admission.json) · [原配对实时进度](alignment/native_kv_alignment_followup/execution_progress.md)。

## 2026-11-24T03:53:25.640954+00:00 实际完成：clean20/20、首20OOD17/20、90只读梯度审核；其余100OOD未完成

当前KV候选首20OOD为17/20，同预算对照17/20、共同起点18/20；这不是全120结果。90个clean只读梯度测量和独立450组审核均完成，参数/AdamW/恢复后的RNG不变。加权辅助梯度中位约主梯度0.5%，方向近正交，不能当作控制收益或强冲突因果。下一片7269410排队；唯一条件后续为固定权重0.01，尚未训练，先完成原全部评测与资格/容量检查。[实时执行](alignment/native_kv_alignment_followup/execution_progress.md) · [实测诊断](alignment/native_kv_alignment_followup/gradient_diagnosis/interpretation.md)。

## 2026-11-24T02:39:48.207168+00:00 当前进度：新KV模型clean20/20已完成，OOD仍在评测队列

固定15k模型完成5000新增更新及GPU/独立CPU恢复审核。新clean20条已逐案例审核，20/20；共同10k起点和匹配15k对照均20/20（旧有效结果复用），净差0。后续120个Plus开发案例尚未完成，首片GPU7267889排队；只读clean梯度GPU7267423也排队。没有新OOD成功率，不把离线KL下降当作鲁棒性收益。[实际clean证据](alignment/native_kv_alignment_followup/development/clean_findings.md) · [实时执行入口](alignment/native_kv_alignment_followup/execution_progress.md)。

## 2026-11-24T02:07:38.158096+00:00 KV模型训练/恢复审核已完成，最终曲线已产出，140开发进入排队

主GPU及独立CPU全部成功；相对匹配对照，离线动作FM基本持平、辅助KL仅低0.093%，不能据此宣称OOD收益。首片7266991仍PENDING，尚无新成功率。[真实完整学习曲线](alignment/native_kv_alignment_followup/learning_progress.md) · [当前执行](alignment/native_kv_alignment_followup/execution_progress.md)。

## 2026-11-24T01:52:11.836891+00:00 KV配对实验：5000次新增更新已执行，最终模型尚待验收

原始日志已记录完整5000步；主GPU仍RUNNING，终点验证/保存与后续独立审核尚未完成。新clean/OOD成功率为空。[实时证据与后续作业](alignment/native_kv_alignment_followup/execution_progress.md)。

## 2026-11-24T01:33:04.380134+00:00 原生KV配对实验仍在运行

新增4050/5000更新，跨节点下一步逐值恢复已通过。最终checkpoint审核和固定140开发评测尚未完成，新clean/OOD成功率为空；所有科学配置保持锁定。[当前入口](alignment/native_kv_alignment_followup/execution_progress.md)。

## 2026-11-24T01:07:03.667559+00:00 真正跨节点完整下一步已逐值复现，后半段实际更新

H1007262336第二次分配已在compute-node运行，第一段为compute-node。重新建模并新建冻结V-JEPA2教师后，12500的全部可训练参数/AdamW/RNG和物理动作检查通过；首个12501更新的整条loss记录、更新后全部可训练参数/optimizer/RNG的SHA与第一段丢弃探针完全一致。独立CPU只读检查再次比对实际第一行和预存探针、对应state SHA、52份冻结来源，均通过。[真实跨分配证据](alignment/native_kv_alignment_followup/segmentation/cold_resume_independently_checked.json)。这不是仅CPU夹具或同进程重建，未重置AdamW、噪声种子或采样位置。

最近status总step12800，新增2800/5000；第二段实际落盘311条更新，最近最多50条平均1.206秒/更新。第二段按第一段3749秒实测将请求从90降为75分钟，固定剩余2500更新和全部loss/数据/教师/头/精度不变；不是全项目GPU小时上限。[资源调整凭据](alignment/native_kv_alignment_followup/segmentation/second_allocation_measured_walltime.json)。最终15000 checkpoint、独立CPU7262337及新140开发评测仍未完成，成功率留空。

新增CPU7265579已COMPLETED，独立队列桥接器7265582已提交并等待实际终点审核。它只检查本实验EVAL_GPU命令的待运行作业及UID/账号，不触碰主训练、运行中/挂起或其他项目作业；不创建GPU作业、不取消/释放、不写case或dispatch。七个旧同接口参考分片最长843秒，预先将未来待运行评测请求设为40分钟；有空名额时可将ICE/coc-ice转至COE/coe-ice。案例、源脚本、物理/动作/RNG协议和fixed15k均不改，原GPU评测仍由冻结控制器执行。[实际CPU准入](alignment/native_kv_alignment_followup/evaluation_queue_bridge/plan.json)。

新CPU逐例描述：相对10k共同点，12.5k教师KL20窗口18改善/2退化，10episodes均值9改善/1退化；动作MAE142窗口72改善/70退化，71episodes均值31改善/40退化。这些相关窗口不是独立试验，预算未匹配到15k，因此不视为alignment的因果收益或控制成功率。[完整逐窗口表](alignment/native_kv_alignment_followup/clean_progress_12500/findings.md)。

教师“当前”目标真实为[-12,-8,-4,0]因果片段的两个tubelet时间组平均，再从16×16池化为8×8；actor仍保留原生future noise tokens。空间关系对齐没有历史光流重投影，腕部移动可能增加目标难度，仅记为未验证限制，没有据此改配置。[当前方法精确范围](alignment/native_kv_alignment_followup/method_fidelity.md)。

## 2026-11-24T00:20:43.055394+00:00 原生KV2500恢复点真实保存且独立CPU通过，第二段等待GPU

主H1007262336第一段实际完成2500次新增更新（资格16+主2484），另一次12501探针已恢复丢弃。checkpoint12500已写Shared，90716697B，SHA a24e2c7b82c68ac2033ed7f5f257358361818302ebed37e4316257300ef3b917；同分配的完整参数/AdamW/RNG恢复和物理动作一致性检查通过。独立CPU7264346实际COMPLETED0:0/114秒，压缩/原始SHA、全state SHA、参数指纹和实际2484行顺序均通过；336个FP32可训练tensor/8160256参数、336个AdamW状态、所有计数12500且moments有限。真实梯度覆盖308train episodes/2485不同当前窗口，不算2500个独立示范。[真实保存与CPU证明](alignment/native_kv_alignment_followup/segmentation/boundary_cpu_verified.json)。

Slurm按计划自重新排队，Restarts1，当前`PENDING|(Priority)|coe-gpu|coe-ice`；原afterok终点审核7262337、开发调度7260528仍等待主模型完成，没有提前评测。实际跨分配的新模型/新教师12501更新比对仍未运行，不能把CPU完整性或同分配roundtrip称为它已通过。第一段实际分配3749秒（62分29秒），不是当前sacct重新计时的0秒；排错/资格/补测加第一段的已关闭分配合计5463 GPU秒，整个新试验总GPU小时仍为空。[逐分配实际成本](alignment/native_kv_alignment_followup/learning_review/CPU_7264347/training_costs.json)。

CPU7264347实际完成四点学习曲线10000/10016/11000/12500。10k→12.5k：full142动作FM0.003039511253→0.003083071068（+1.4331%），动作MAE0.012050627031→0.012088669053（+0.3157%），first-four MAE0.012054461747→0.012073311738（+0.1564%）；固定20窗教师KL2.393391466141→2.390943765640（-0.1023%）。目标仅小幅拟合，动作指标略退，尚不能判断平台期，更不能宣称OOD增益。保持固定总5000更新/15k终点，不因中途指标改变配置；新140开发成功率仍为空。[真实曲线与全部原始点](alignment/native_kv_alignment_followup/learning_review/CPU_7264347/learning_progress.md)。

Shared保存前398631636480B，含原800MB本试验与512MB其他在途资产预留399762150400B<400GB，当前新增约90.7MB恢复点计入该预留，不删除旧结果。新方法仍用原784/原动作DiT的QVLoRA、视频LoRA和8bridge；不称从头训练完整action head，旧完整scratch head要求仍开放。无新增教师、扰动增强、测试环境训练或在线教师。

## 2026-11-23T23:43:40.550168+00:00 新增1000步完整验证已完成：KL仅微降，动作指标混合

H1007262336仍真实训练，最近status总step11350；固定11000完整验证和CPU7263255已实际完成。共同10k→11k，142窗/71episodes动作FM0.003039511253→0.003059392014（+0.6541%），动作MAE0.012050627031→0.012047942277（-0.0223%），first-four MAE0.012054461747→0.012064992425（+0.0874%）；20窗/10episodes联合KV教师KL2.393391466141→2.392589545250（-0.0335%）。全量原始点、固定验证点和来源快照均保留。[实际学习曲线与表](alignment/native_kv_alignment_followup/learning_review/CPU_7263255/learning_progress.md)。

三个早期验证点不足以证明平台期，微小KL下降不能叫可靠表示学习成功或OOD控制收益。普通无新增KV的15k对照实测KL2.392483949661255，预算不同，当前不作方法胜负结论。坚持原5000步与固定15k终点、不改教师、层、loss权重或动作头；12500实际跨分配恢复、最终独立CPU审核和新140开发闭环仍未完成。新成功率留空。教师读出只使用原clean验证，未新增训练/rollout。

首版aux字段误标签的全部旧文件和源码保留；相同输入CPU7263097修复已核验，新1k图沿用正确的“No added K/V loss”语义。旧无辅助臂1250个接触诊断是weight0/no-grad额外forward，不混入新KV曲线或训练覆盖。52份冻结模型执行来源SHA再次全部不变。[解释与未完成项](alignment/native_kv_alignment_followup/learning_review/CPU_7263255/interpretation_11000.json)。

## 2026-11-23T23:34:29.161999+00:00 匹配基线教师读出实际完成，学习图表已按真实目标修正

H100只读作业7260847实际COMPLETED0:0/452秒；独立CPU7262993检查142个验证窗口的动作误差与原15k基线逐值一致。相同当前KV目标的20窗KL为2.392483949661（C0为2.393391466141），full142动作FM为0.003107126408、动作MAE为0.012061008646。没有优化器更新或新增rollout。原生无对齐训练自身也略降该KL，因此不能把候选相对C0的下降全算作新增对齐的效果，必须等相同15k预算比较。

首版CPU图误将旧基线1250个非空auxiliary标为本次KL，源码核查发现它们是另一组clean窗口的零权重接触诊断；原训练通过no-grad/RNG fork且weight0不反传。本次仅修正分析语义，候选训练和旧baseline checkpoint/成绩均不改变。首版图、原始日志、源码和错误说明保留。CPU7263097对完全相同的514更新快照重新生成图，核验所有输入SHA、全部验证点、候选全部数据与基线action/video数据不变；只将错误命名的基线KL列置为unavailable。不是按新结果换样本。[修正核验](alignment/native_kv_alignment_followup/learning_review/CPU_7263097/analysis_correction_verified.json)。

当前主H1007262336仍真实训练，最近status总step10950、新增950/5000。实际完整验证仍只见10000、10016两个早期点，不能判断收敛或新控制收益。独立最终审核7262337、固定140开发调度7260528以及最终CPU曲线7262994均保留真实依赖，不改5000预算。全部仍clean-only后训练、旧暴露LIBERO10/Long Plus开发，不访问新封存留出，不触碰v3正式结果。[真实学习记录与图表](alignment/native_kv_alignment_followup/learning_review/CPU_7263097/learning_progress.md)。

## 2026-11-23T23:17:40.770933+00:00 原生KV主续训已真实运行：新增保留166/5000，恢复读出逐值一致

H100主作业7262336已在compute-node获配并真实更新，当前观测总step10166，包括16次资格前缀和150次新增主更新。不是5000完成，也没有本候选新成功率。共同起点142验证窗/71episodes的逐窗口动作MAE和first-four误差与原v184记录完全一致；恢复10016后，20个资格窗口的完整指标逐值复现。主训练首更新的辅助梯度到视频LoRA与bridge均非零。指标相等不冒充逐元素动作张量相等。[CPU只读实际启动核验](alignment/native_kv_alignment_followup/segmentation/actual_startup_verified.json)。

仅16步的同20窗辅助KL从2.393391466140747到2.39315687417984；两个早期点不能证明收敛或OOD收益。固定5000预算、原784-token/动作DiT/完整AdamW、教师/损失/学习率/样本顺序/精度均保持原冻结协议。12500边界之后仍须实际跨分配验证完整参数/optimizer/RNG和下一更新；CPU9=4+5夹具通过不能代替尚未运行的GPU边界检查。

独立终点审核7262337和固定20clean+120Plus开发调度7260528继续等待真实训练完成。已完成的无对齐15k模型/结果按既定代码等价与17步精确前缀规则复用，不作为新seed或新增rollout。既有只读匹配基线教师验证7260847已成功转入获准coe-gpu/coe-ice，仍以实际完成证据为准；未修改其他项目作业。Shared最近全量398631636480B，含全部预留399762150400B<400GB；当前主作业尚未新增checkpoint。训练覆盖仍308episodes/4880重复RGB窗口，不宣称扩数据。整体OOD接近clean的目标仍未实现。

[主日志](alignment/native_kv_alignment_followup/segment-gpu-7262336.log) · [实时训练状态](alignment/native_kv_alignment_followup/training_status.json) · [执行协议与证据](alignment/native_kv_alignment_followup/segmentation/README.md)。

## 2026-11-23T23:02:29.846139+00:00 已授权原生KV续训：精确分段CPU验收完成，主作业链已替换

真实资格GPU7260524与独立CPU7260525此前均完成：两个分支各16次保留更新、非零AdamW/RNG冷恢复和下一步精确，原生784/八reader保留，V-JEPA2仅loss。新增CPU7262121实际COMPLETED0:0/372秒，连续9步与4+checkpoint+冷建模+5步完整参数/optimizer/RNG及loss精确；CPU7261953真实自重新排队后，7261954核验afterok只在最终分配完成后生效。不能将CPU夹具算作Cosmos训练。

原4小时长作业7260526及其旧审核7260527均在0秒/0主更新时取消，原文件与处置凭据保留。替代H100主作业7262336、独立CPU7262337已真实提交，已有开发调度7260528已改接新审核。当前主状态`PENDING|(MaxGRESRunMinsPerUser)`，尚未新增主更新或新成功率。两次最多90分钟分配仍是同一候选5000次保留更新（资格16+2484+2500），边界12501额外探针恢复丢弃，跨实际分配须精确核验全state和下一更新。教师、损失、LR、数据顺序、精度和最终15k选点不变。

新执行计划`d79346527681fb2d34bad64b7750655d264d2ec2edda868e30466eda055433e1`保留原41来源及全部科学字段，扩展52来源；旧84bec计划不覆盖。匹配无对齐15k旧结果20/20clean、66/120Plus按已固定等价复用规则保留，不称新seed；起点v184为20/20、72/120。新候选固定20clean+120Plus开发，当前未运行。全部仍为暴露LIBERO10/Long视觉子集，不是新正式留出或完整Plus。

CPU实际容量398631636480B，全预留399762150400B<400000000000B。额外12500恢复点计入原800MB资产预留，旧唯一checkpoint/结果不删除，其他项目作业不改。训练覆盖仍308episodes/4880不同RGB窗口，与父训练段重复，不能称扩数据。[实际分段与证据入口](alignment/native_kv_alignment_followup/segmentation/README.md) · [当前作业链](alignment/native_kv_alignment_followup/submission.json) · [安全依赖切换](alignment/native_kv_alignment_followup/segmentation/actual_handoff.json)。

## 2026-11-23 GPU 教师参考逐值复现，短片段全部完成

H100 `7258907` 完成原教师入口与手工当前片段对照，原特征及旧参考 Gram 的最大差均为 0。H100 `7258999` 再对十条原始 clean 验证示范复验十个旧参考，全部逐值一致，并完成八条可用短片段。V-JEPA2 两视角均为 8/8，比值中位数 1.81／1.70，RGB 为 7.39／4.97，尚不能由该 clean 时序读数主张额外控制收益。CPU 路径的参考差异未解决，保留原错误。重复的未开始 V100 作业及审核已取消。[实测报告](alignment/v516_teacher_reference_gpu/findings.md)

背景迁移两个分片 `7257738`、`7257739` 都已实际获 H100，原生动作与配对状态诊断正在运行，独立 CPU `7257740` 等二者。原暂停申请仍 JobHeldUser，临时 QOS 变化及原配置已留档，新增优化器更新为零。[队列操作记录](alignment/v499_authorized_ice_evaluation/held_queue_slot_exchange_20261123.json)

## 2026-11-23 联合目标量级校准与原教师 GPU 入口复验

仅用已测十个原始 clean 训练窗口、40 个实际动作读取位置的梯度，暂取四分之一范数为量级标尺，并向下取十的整数次幂，得到待验证系数 0.001。已测位置的加权比例中位数 5.43%、最大 22.17%。未用验证或 Plus 成绩挑选，未执行优化器更新。该比例限读取位置，不能当作参数更新范数。[真实计算](alignment/v508_paired_visual_training_path/train_reader_weight_calibration.json)

原教师 GPU 入口复验 `7258642` 已提交，直接比较现有 `Teacher.targets()` 与手工当前片段的特征及旧参考。它与背景迁移两个作业仍在排队，CPU 差异原因尚待确定。[复验范围](alignment/v516_teacher_reference_gpu/README.md)

## 2026-11-23 早期切换完整 140 案全部核验

最后两个 H100 分片和独立 CPU `7255830` 均完成。Early switch clean 20/20、Plus 73/120（60.8%），原生 72/120，历史 v398 同案 73/120。光照 36/40、背景 13/40、传感器 24/40。28 次实际切换救回一条传感器案例，无反向退化。v398 救回另一条背景案例。保留现有结果并停止扩大触发时机变体。[完整开发报告](alignment/v497_early_envelope_policy_switch/findings.md)

原生键值联合梯度已由 H100 和独立 CPU 完整核验。下一步若恢复该路线训练，先按 clean 训练窗口校准辅助梯度量级。此次保持零新增更新。CPU 教师参考定位 `7258250` 已完成，当前批量 2／18 和注意力实现变化不足以解释旧参考 Gram 差异 0.32174，原教师统计哈希相同。原因仍待跨设备复验，未用该差异修改旧成绩。[梯度实测](alignment/v508_paired_visual_training_path/findings.md) · [教师参考定位](alignment/v515_teacher_reference_diagnosis/README.md)

## 2026-11-23 原生键值联合梯度已实际通过

恢复 H100 `7258165` 完成 416 秒，独立 CPU `7258166` 正常结束。10 个固定原始 clean 训练窗口、四个实际读取层的动作 FM 逐值保持一致，辅助梯度可到原输入桥和视频 LoRA。40 个位置的未加权梯度范数比中位数 54.28，范围 1.007–221.73，方向余弦中位数 0.000860。旧 CUDA 自检失败的 54 秒另留档。没有新更新、checkpoint 或 rollout，不将梯度核验当作控制收益。[真实结果](alignment/v508_paired_visual_training_path/findings.md)

最后两个早期切换 Plus 分片都已开始真实计分。累计独立复核到 102/120，同案候选 57/102，原生 56/102，净改善仍一例。CPU 教师复验差异的单窗定位 `7258250` 等候队列。[逐案进度](alignment/v499_authorized_ice_evaluation/early_switch_progress_20261123T201623Z.json)

## 2026-11-23 H100 梯度恢复运行，CPU 教师参考失败待定位

原 `7257278` 在 CUDA 自检失败，54 秒且尚未加载模型。恢复 `7258165` 保留原锁定源码、窗口与权重，在排除已观察到 CUDA 错误的节点后获得 H100，已实际运行。独立 CPU `7258166` 等依赖。早期切换第一 Plus 分片 `7255824` 也已获 H100，其余固定分片继续排队。[恢复作业](alignment/v508_paired_visual_training_path/recovery_cuda_20261123.tsv)

CPU 教师 `7258063` 运行 242 秒后在第一个旧参考复验退出，Gram 最大差 0.321743，超过原阈值 0.0005。退出已自动恢复 V100 排队，原日志保留。单 clean 窗口定位 `7258250` 已提交，分别检查两种批量、注意力和标准化，无策略训练。[具体错误与定位](alignment/v515_teacher_reference_diagnosis/README.md)

## 2026-11-23 教师短片段 CPU 回退

原 V100 继续等 Slurm 优先级。新增 `7258063` 在实获 ice-cpu 节点后才接管同一个锁定的 V-JEPA2 FP32 教师实验，避免 V100 与 CPU 重复计算。CPU 会核验同一旧教师参考、模型哈希和原始 clean 视频，失败时释放旧 GPU 排队。结果暂未产生，原生 H100 背景、梯度与 Plus 作业保留，训练暂停。[CPU 回退与锁定来源](alignment/v514_short_phase_teacher_cpu/README.md)

## 2026-11-23 V-JEPA2 抓取前短片段核查

复用同十条原始 clean 验证示范与已验收的首次闭爪标记，锁定闭爪前 32／16 帧以及固定的因果取帧对照。8 条具备完整历史，两条标记为不可测。提交到 V100，逐条重现旧 V-JEPA2 教师参考再测短间隔，权重、策略和原生接口无更新。V100 `7257943` 与 CPU `7257944` 已提交，仍待实测。H100 策略评测、梯度与背景迁移照常排队。[方案与作业](alignment/v513_short_phase_teacher/README.md)

同一取帧清单的原始 RGB patch 关系 CPU 对照已完成，外部与腕部均为 8/8。短时点的关系变化与同端点采样变化比值中位数为 7.39／4.97。该二分类读数已经被简单像素对照做满，不能用它单独主张教师增益。冻结教师 V100 仍候 Slurm 优先级。[实际 RGB 结果](alignment/v513_short_phase_teacher/raw_rgb_verified.json)

## 2026-11-23 教师稳定性与动作恢复联合复核

用同一 40 个已暴露背景开发回放配对已完成的 DINOv3 时序读出和真实动作键值干预。23 个固定共同失败中，外部时序方向与同状态干净键值能恢复的平移误差的秩相关为 0.709，去掉任务和原误差影响后降到 0.263，逐一去掉任务后 0.020–0.402。腕部调整后接近零，全部 40 案的调整相关均在 0.064–0.111。教师表征稳定性不足以单独证明控制能受益。此次仅复算存量结果，无评分、训练或正式留出读取。实际联合教师背景两分片、原梯度和 Plus 分片均仍候 H100。[联合配对](alignment/v512_teacher_control_association/README.md)

## 2026-11-23 锁定联合键值教师的背景迁移核查

在旧 40 个背景开发案例的原抓取前 32／16 步，比较冻结 V-JEPA2 与 v184 四个真实动作读层。用实际回放的前 12、8、4 步和当前图像向教师构造每路因果片段。逐案核对原渲染哈希和原生动作，并按视角测量同状态背景偏移相对 clean 时序变化的大小以及变化方向。CPU 已实际测过双视角取帧、图像变换与跨案重置。H100 `7257738`、`7257739` 排队，独立 CPU `7257740` 等依赖。训练保持暂停，无新增评分或访问正式留出。[实验与锁定来源](alignment/v511_joint_target_background_transfer/README.md)

## 2026-11-23 联合视觉时序关系的方向对照

在同十条独立 clean 示范上，80 个读层对照的原教师交换 KL 差可精确拆为距离和方向两分量。外部中位距离 0.080、方向 0.724，腕部 0.053、0.428。实现仅使用两次原始当前观测间方向变化的目标。CPU 合成验证梯度可到两次学生读出、教师梯度为零。真实存量图像关系下两个视角正确顺序都为 10/10 优于反转，对比零变化却仅外部 1/10、腕部 0/10 更低。因此不把该版本推进训练或闭环。单时刻联合目标真实梯度 `7257278` 与旧 Plus 分片保留，训练继续暂停。[分解和方向目标的实际结果](alignment/v510_directional_visual_relations/README.md)

## 2026-11-23 键值目标可区分 clean 时刻，早期切换覆盖上界

发布 C0 的真实动作读层归档复现 160 个正确配对的损失。十条隔离示范各含两个相隔至少 100 帧的时刻。互换同示范的教师后，外部及腕部各 10/10 对的平均 KL 都上升，中位差 +0.801／+0.473。固定跨任务同阶段配对为 90/90、88/90。多个比较复用同十条示范。该结果验证现有目标有观测时刻信息，尚未涉及控制收益。真实零更新梯度作业 `7257278` 继续等 H100，独立审核等依赖。[锁定错配对照](alignment/v509_joint_target_specificity/README.md)

核对早期切换最后两个开发分片，共 16 条光照、12 条背景和 12 条传感器扰动，既有原生与 v398 在这 40 条均为 34/40。早期切换已有 39 条成功，即使其余全成功，整套也最多 79/120（65.8%）。两片仍排队，未计入新成绩。训练继续挂起。[剩余逐案清单及上界](alignment/v499_authorized_ice_evaluation/early_switch_80_remaining_scope.json)

## 2026-11-23 早期切换 80 案与原生键值联合梯度

分片 `7255825` 正常结束。独立读回四个分片的 80 个固定 Plus 开发案例。早期切换 39/80、同案原生 38/80、历史 v398 39/80。25 个案例实际切换。早期切换救回一条传感器扰动，v398 救回另一条背景扰动。两套方法在这 80 案以外不作比较。最后两个 20 案分片 `7255824`、`7255828` 仍在等待 H100。完整开发集最高已核验结果仍为 v398 的 clean 20/20、Plus 73/120。[同案对照](alignment/v499_authorized_ice_evaluation/early_switch_vs_v398_80_verified.json) · [原始配对记录](alignment/v499_authorized_ice_evaluation/early_switch_progress_20261123T192343Z.json)

实现从原动作损失前向直接读取四个较晚层的键和值，用冻结 V-JEPA2 的原始 clean 当前及过去片段计算辅助目标。CPU 模拟线性投影测试确认同前向的动作损失逐值不变、四个读层有梯度、未来位置无直接辅助梯度、钩子卸载。已锁定 10 个实际原始训练窗口与相同原生策略权重。真实零更新 H100 `7257278` 等 Slurm 优先级，CPU 独立审核 `7257279` 等依赖。新增优化器更新和 checkpoint 均为零，既有训练作业仍挂起，正式留出未访问。[诊断和边界](alignment/v508_paired_visual_training_path/README.md) · [实际提交](alignment/v508_paired_visual_training_path/submission.tsv)

## 2026-11-23 渲染校验恢复与有干净参考的时机诊断

晚期位置／时间切换 clean `7254927` 与干净参照诊断分片 `7254930` 在起点 RGB 哈希检查退出。本体和物理哈希相同。两次均未产生有效结果，按相同清单在已通过其他评测的 H100 节点恢复为 `7256643`、`7256645`。审核 `7256644`、`7256646` 等待新作业，保留既有完成分片 `7254929`、`7254931`。联合对齐无更新探针 `7256532` 已保留编号改派，暂受每用户 H100 运行时长配额约束。[错误和恢复映射](alignment/v499_authorized_ice_evaluation/canonical_render_recovery.tsv)

两个已完成特权分片的 9 案复核完毕。到真实告警才使用干净双相机画面救回 1/9。固定第 64／192 步的旧记录裁到同样剩余步数后为 2/9、1/9。实际分支物理状态和旧时刻不同，诊断数不计入部署成绩。[等时限核对](alignment/v495_pregrasp_trigger_visual_bound/verified_prefix_9_equal_allowance.json)

用发布 C0 的旧真实 clean 当前 K/V Gram 矩阵复算联合读出目标。20 个已有验证窗×后四读层×两相机中，值单移位损失上升 158/160 次。外部 KL 2.4526→2.9136，腕部 2.3380→2.6912。同步重排的差异在浮点精度内。数据全为原始 clean 验证，模型无更新。保留编号的 `7256532` 已获经过验收的一张 H100，继续实际 v184 前向验证。[真实归档复算](alignment/v506_paired_visual_readout/archived_clean_readout.json) · [实际资源认证](alignment/v506_paired_visual_readout/gpu-7256532.log)

在同一数据上只交换相邻值位置，两个方向各有 160/160 切片使 KL 上升，外部平均增加 0.4260／0.4131，腕部增加 0.3207／0.3264。每个 token 仅移一 patch，键和值各自的向量集合保持相同。[局部错配复算](alignment/v506_paired_visual_readout/archived_locality_readout.json)

实际冻结 v184 探针 `7256532` 和独立审核 `7256533` 已完成 20 个真实 clean 窗／10 条验证示范。值错配使外部 80/80、腕部 78/80 损失增加，同步重排最大变化 `4.77e−7`。首窗四个后半读层均核查到 K、V 与原生输入非零梯度，观测钩子前后动作逐值一致、模型指纹保持一致，优化更新为零。早期切换第二个 Plus 分片 `7255825` 已保留编号改派并开始执行。[独立探针结论](alignment/v506_paired_visual_readout/verified.json) · [Plus 改派回执](alignment/v499_authorized_ice_evaluation/downstream_reassignment.tsv)

## 2026-11-23 早期切换首个真实救回

早期切换已独立复核 60 条 Plus，候选 28/60，对照 27/60，21 次实际切换中救回一例、无反向变化。案例 `plus_t05_c2_v1_i08` 第 24 步切换，304 步成功。两套实际切换权重各自从起点执行均是 520 步失败，两个不同历史权重早已在同案例成功。CPU 回放 `7256484` 对五个固定动作档案审核完成。原生、备用和切换的稳定抓持始于 85、81、84 步，只有切换在这三个条件中完成放置。其余早期分片继续排队。联合对齐探针第一次 CUDA 自检失败，未触及模型或数据，等原同一清单的恢复作业 `7256532`。[60 案逐条对照](alignment/v499_authorized_ice_evaluation/early_switch_progress_20261123T184848Z.json) · [五路物理回放](alignment/v507_early_switch_gain/README.md) · [探针恢复](alignment/v506_paired_visual_readout/recovery.tsv)

## 2026-11-23 键值配对诊断与七次真实停滞干预

键值配对 80 个同态前向和独立审核 `7255728` 均完成。23 个共同背景失败中，距抓取 32／16 步，正确配对的动作平移 RMS 为 0.03711／0.02577。键值在同视角同步移位为 0.03710／0.02571，只移位值为 0.12419／0.12592。同期真实七案物理回放完成，五个原生成功案已在触发前形成持续双指夹持，两个失败案中双壶已夹住第二只，黑碗未夹住。这个停滞规则多在已经抓取后触发。早期切换第三、四片 `7255826`、`7255827` 已改派并开始运行。[键值逐状态](alignment/v502_key_value_pairing/verified.json) · [七案阶段](alignment/v505_stall_trigger_phase/verified.json)

实现联合键值读出损失。用动作实际读取的键确定当前 patch 的相关位置，按相同权重聚合对应值，然后对齐冻结 V-JEPA2 的 clean 因果片段读出。合成 CPU 测试值单移位 KL 从 0.01113 升到 2.62103，键、值、教师同步重排保留数值。两路梯度非零，教师目标分离。实际冻结模型测试锁定 20 个原始 clean 验证窗，H100 `7256382` 与独立审核 `7256383` 已提交，无优化或新计分。[真实探针的计划与入口](alignment/v506_paired_visual_readout/README.md)

## 2026-11-23 未来槽重采样全量配对完成

六个 H100 分片和独立审核 `7255891` 均完成。相同的 120 个原版 Plus 开发案例中，重采样与原生均为 72/120，且 120 个逐案成败完全相同。光照 36/40、背景 13/40、传感器 23/40。七个实际触发案例中四个光照、一个背景、两个传感器，五个成功、两个失败均保持成败。Clean 20/20。由于全量未见闭环收益，同时覆盖信号偏向原已成功案例，保留结果并停止追加这一重采样规则的变体。正在开展七案阶段回放 `7256258`–`7256261`，其中四条复用既有物理轨迹。[全量逐案](alignment/v490_closed_stall_noise/verified_plus.json) · [独立审核回执](alignment/v499_authorized_ice_evaluation/stall_portable_audit_receipt.json) · [阶段回放](alignment/v505_stall_trigger_phase/submission.tsv)

## 2026-11-23 双摩卡壶阶段与高触发分片完成

早期切换第六片 `7255829` 全部结束。同案两组都是 3/20，10 次实际切换全部逐条改变执行动作，10 个案例在两组均失败。未来槽重采样的独立配对截至 105 条，两组都是 63/105，触发 7 条，五条保持成功、两条保持失败。其余分片继续运行或等待。键值配对两份作业已在原渲染验收节点获 H100 并启动。[早期完整第六片](alignment/v499_authorized_ice_evaluation/early_switch_progress_20261123T182602Z.json) · [未来槽 105 案](alignment/v499_authorized_ice_evaluation/stall_progress_20261123T182812Z.json) · [键值诊断](alignment/v502_key_value_pairing/README.md)

双摩卡壶的 8 份物理轨迹与 6 个固定起点独立审核完成。早期切换的改变动作案两条均未触碰壶。未来槽改变动作案由两个壶皆未放好改善为放好第二只，且第 394 步夹起第一只，仍未完成第一只的放置。两案闭环成败不变。原汇总漏计炉灶谓词，修正后复用已经完整的两条 clean 回放，无重复策略评测或训练。[恢复与阶段](alignment/v504_two_pot_stages/README.md)

## 2026-11-23 首个触发案的物理失败阶段

未来槽重采样独立配对已增加到 61/120，候选和原生均为 41/61，只有首个背景案出现干预，成败仍相同。物理回放复现两条 520 步动作流，均在第 108 步首次触碰黑碗，在第 224 步干预后更早推动碗（274 对 291），但全程都无双指接触，最终均只关好柜门。CPU 写完轨迹后出现汇总字段错误，已从准确的完整轨迹恢复，无重复模拟。[61 案配对](alignment/v499_authorized_ice_evaluation/stall_progress_20261123T181202Z.json) · [回放表](alignment/v503_future_stall_mechanics/README.md)

早期切换首批已有 6 条独立通过起点、重规划和动作复算，其中三次真实切换分别在第 104、104 和 32 步，三条对应原生和干预均失败。两组同案为 0/6；这是高触发分片的已执行前缀。未来槽重采样第六片 `7254925` 也已启动。[早期切换逐案例前缀](alignment/v499_authorized_ice_evaluation/early_switch_progress_20261123T181408Z.json)

## 2026-11-23 未来槽运行中配对与可移植审核

未来槽重采样已有 47 条真实 Plus 轨迹完成独立复核，两组同案均为 30/47。唯一触发背景案成败不变。重规划种子、判据、每个规划块和实际动作逐条核验。局部复算发现两次位移读回相差最多 `3.47e−18 m`，所有触发判定精确一致。独立全量审核改用可移植包装 `7255891`，仅允许位移浮点计算至多四个末位单位差异，仍要求干预标志、闭爪计数、种子及动作完整一致。原实验代码、案例和结果没有改写。早期切换最高覆盖的 Plus 分片 `7255829` 已启动。[真实 47 案](alignment/v499_authorized_ice_evaluation/stall_progress_20261123T180722Z.json) · [审核替换回执](alignment/v499_authorized_ice_evaluation/stall_audit_replacement.tsv)

## 2026-11-23 早期切换 clean 试跑与键值配对

早期位置告警切换 `7254933` 保留编号改派到已验证 H100，并已正常结束。固定 clean 20/20，独立审核 `7254934` 确认零告警、零切换，20 条实际动作与原生一致。审核成功后已派发固定 120 个原版 Plus 开发案例的 6 个分片 `7255824`–`7255829` 和审核 `7255830`。未来槽重采样第二个 Plus 分片 `7254921` 已在通用 ICE 分区运行并通过实际 H100 鉴权。固定第三片 `7254922` 保留编号转入课程队列，并更新到刚通过完整 clean 的节点。[独立 clean](alignment/v497_early_envelope_policy_switch/verified_clean.json) · [实际 Plus 作业](alignment/v497_early_envelope_policy_switch/plus_jobs.json) · [改派回执](alignment/v499_authorized_ice_evaluation/downstream_reassignment.tsv)

冻结测试在原固定 80 个同状态前向中比较键值保持位置配对与只移位值，CPU 基础注意力对照已通过。两个 H100 作业 `7255726`、`7255727` 和审核 `7255728` 已接受。预飞修正权重回执的类型，清单的案例、干预和实际权重均逐项核对。未新增训练或策略计分。[具体机制、清单与作业](alignment/v502_key_value_pairing/README.md)

未来槽重采样第三片 `7254922` 已进入真实评测。背景开发案 `plus_t03_c1_v1_i07` 在第 224 步首次触发，第 224 步也是独立比对得到的首条不同执行动作。此前动作逐值相同，此后 296 步的动作均发生变化，两条轨迹仍都在 520 步超时。该例验证干预进入闭环；成败未改善。完整两片仍运行中。[单案配对和种子](alignment/v499_authorized_ice_evaluation/first_active_plus_7254922.json)

## 2026-11-23 Plus 试跑通过与键值交互复算

H100 `7254770` 的首片 20 条全部完成，独立恢复审核 `7254808` 正常退出。逐案为 18/20，与原生一致，无一例触发干预，20 条执行动作 SHA‑256 均逐案相同。其余预登记 GPU 作业已从依赖等待转到 Slurm 优先级队列。32-token 续训仍挂起。[首片配对](alignment/v499_authorized_ice_evaluation/pilot_paired_readback.json) · [实际恢复作业](alignment/v499_authorized_ice_evaluation/recovery-7254808.log)

在 23 个共同背景失败中，距抓取 32／16 步的动作平移 RMS，用同状态干净键、值分别造成的动作变化相加，为 0.09668／0.08218，实际联合换入后为 0.03711／0.02577。如果替换来自已有 clean 示范频谱，同样比较为 0.16683／0.11691 至 0.16441／0.10890。动作端相加无法重现强干净参考的联合效果，频谱参考联合使用也未带来同等改善。此次为已有 80 个配对状态的 CPU 复算。[表格和逐状态结果](alignment/v501_attention_interaction/README.md)

## 2026-11-23 最佳路由策略的早期告警核查

CPU 分片 `7255324` 与独立审核 `7255325` 已完成。38 条存档动作流复现原起点和成败，补齐此前截断的两个原生轨迹。v398 开局选择 v119 的 18 个案例中，14 个失败，原始 clean 标定的早期位置告警只覆盖 4 个。同一批 14 案的 v184 轨迹有 8 个告警。全体 v398 有 24/47 个失败告警，背景为 11/26，20 个 clean 无告警。轨迹切换后的告警覆盖下降，后续不采用原生比例估计组合策略的介入范围。无新增策略计分或训练更新。[冻结清单、作业与逐案结果](alignment/v500_routed_early_envelope_replay/README.md)

Slurm 出现一个 `coe-ice` 提交位置后，待启动试跑 `7254770` 保留编号和依赖改派到已通过验证的 H100 节点 `compute-node`。作业于 12:27:13 EST 启动，日志已记录真实 H100 分配校验，独立恢复链仍等待本作业成功。[改派回执与运行日志](alignment/v499_authorized_ice_evaluation/README.md)

`7254770` 已产生首批真实 Plus 轨迹。复核前 7 条的配对起点、checkpoint、计数器、种子、每八条规划命令与实际执行数组，均通过。这 7 条均成功，均未触发未来槽干预，执行动作与原生归档完全一致。整分片 20 条及独立审核仍进行中。[分片记录](alignment/v490_closed_stall_noise/GPU_7254770/status.json)

核对等待中的恢复作业时发现字段格式错误。分片摘要只有案例、步数与成败，原审核却从摘要读取逐例状态和异常。已在原作业读取的 CPU 审核入口改成逐条读取正式产物，同时核对固定顺序、哈希、起点和正常终止。已用已完成的 20 条真实 clean 分片验证可接受，用正在运行的 Plus 分片和填充重复案例的临时副本验证会拒绝。试跑作业和所有依赖编号保持不变。[审核实现](alignment/v499_authorized_ice_evaluation/recover.py)

## 2026-11-23 早告警的视觉动作误差复核

共同背景失败中，11 个第 64 步或之前触发的案例在距抓取 32 步的固定状态，干净键和值同步替换令平移 RMS 从 0.17644 降到 0.05066。原始 clean 频谱参照同步替换为 0.19843。较晚的固定状态，干净键和值将 44 条夹爪命令的分歧从 9 条降到 2 条。早晚告警并集 35 案中，33 案没有被此前 20 套有完整数据的策略救回。训练保持暂停。[阶段与逐状态证据](alignment/v498_early_warning_visual_readback/README.md)

首个 Plus 分片 `7254268` 获通用 ICE H100 分配，但旧代码分区断言在任何计分前退出。兼容入口仍核对真实账户、QOS、单节点 H100，保留原计划和全部科学配置。`7254770` 试跑仍待分配。其余 10 个 GPU 分片和 4 项验收 `7254921`–`7254934` 已逐个登记，真实 Slurm 依赖已核对。等 `7254770` 的 20 例及恢复审核 `7254808` 通过后才开始下游作业。当前暂无新 Plus 计分。[错误与条件恢复](alignment/v499_authorized_ice_evaluation/README.md)

## 2026-11-23 早期位置告警与路径告警时机

只用原始 308 条 clean 训练示范构建末端位置范围。原生归档 28 个 Plus 失败告警，23 个不晚于第 64 步，含 16 个背景共同失败。实际 20 clean 无告警，独立 clean 示范 4/71 告警。用与 v494 同一冻结权重对和动作接口，只改变切换时机，已签收 clean 作业 `7254490` 和审核 `7254491`。此前 v490、v494 的真实作业仍保留。[位置范围回读](alignment/v496_early_approach_envelope/README.md) · [直接对照](alignment/v497_early_envelope_policy_switch/README.md)

14 个被路径超限规则覆盖的共同背景失败中，8 个原生告警晚于第 192 步，中位第 236 步。旧的同案干净视觉诊断从第 64／192 步开始时完成 9／6 案，按各自新告警后剩余步数截取旧轨迹则为 3／2。新增机制诊断用实际告警状态作为干净视觉恢复起点，三份 H100 `7254431`、`7254433`、`7254434` 与审核 `7254435` 已提交。结果仍待实际运行。v490 和 v494 已接受的真实闭环作业全部保留，训练仍暂停。[时机诊断](alignment/v495_pregrasp_trigger_visual_bound/README.md)

## 2026-11-23 首次持续闭爪前的更广介入机会

停滞未来槽的全部六个 Plus 分片 `7254268`–`7254273` 和独立审核 `7254274` 已被通过正式资源预检的通用 ICE 队列接受。使用同型号 H100、原固定清单和同一锁，尚未实际计分。[作业回执](alignment/v490_closed_stall_noise/plus_jobs.json)

用 308 条原始 clean 示范固定耗时及末端路径阈值，首次持续闭爪前两个指标同时超限的原生归档前缀为 24/120，原生均失败，含 14 个背景共同失败。20 个实际 clean 无触发。新冻结切换使用相同的 v184／v119、八步重规划及同一原版开发清单，状态机在 140 个前缀逐案复现判据。作业 `7254331` 和验收 `7254332` 已被 Slurm 接受，尚在排队。没有新增训练、Plus 拟合或正式留出访问。[机会复核](alignment/v493_pregrasp_coverage/README.md) · [直接评测](alignment/v494_pregrasp_policy_switch/README.md)

## 2026-11-23 同案覆盖上界与八步闭环恢复

加入六套近期完整策略后，用同案已知结果事后选策略的 Plus 覆盖从 81/120 增至 82/120，最佳真实直接策略仍 73/120。再纳入四套只测背景的策略后，背景覆盖仍 17/40，23 个共同失败保持全败。原生有 10 案未接触首目标、5 案已移动，干净双相机特权诊断共救回 18/23，干净平移与夹爪共同替换救回 14/23。只有上述两组诊断可用干净参考画面。没有访问正式留出或新增训练。[复核入口](alignment/v491_control_coverage_update/README.md)

修正八步后完整 clean 20/20，H100 `7254032` 和独立审核 `7254094` 都已正常完成。19 条未触发轨迹与原生命令逐值相同。唯一触发案第 264、272 步只替换未来槽，首条变化在 264 步，358 步成功，比原生多 6 步。旧四步误执行继续归档，未计分。Plus 首次派发受每用户提交上限影响，暂无新增 Plus 成绩。[完整 clean 审核](alignment/v490_closed_stall_noise/verified_clean.json) · [恢复记录](alignment/v490_closed_stall_noise/recovery.tsv)

用既有原始 clean 拟合的八步抓持估计检查上述停滞范围，固定 0.5 阈值下，归档已观察的 7 个 Plus 停滞案只有一个属于低抓持概率。该原生失败的同状态物理回放也没有稳定抓持。新增阈值没有接入执行，避免再扩大一个覆盖很小的版本。[归档筛查](alignment/v492_stall_contact_screen/README.md)

## 2026-11-23 操作后半段回放和持续闭爪停滞对照

摩卡壶的两个 clean 和四个传感器起点已全部复核，26 段已有轨迹中 14 段新做 CPU 物理回放。20 条传感器轨迹都能开炉，成功差异出在后续放壶。闭爪前刷新唯一救回的摩卡壶案在第 325 步放到位，两种相机降权也能很早夹住壶但没放到位。[阶段结果](alignment/v489_moka_full_stage/README.md)

新冻结推理仅在持续闭爪并停滞后更换未来槽噪声。原始 308 条 clean 示范标定与 71 条隔离示范检查完成，独立组仅 2 条触发。归档回读在已观察原生前缀找到 7 个 Plus 可介入案例，其中 5 个原生成功，23 个前缀有截断。实际首试 `7253819` 因渲染子进程四步默认值被八步主进程拒收，失败日志、动作和旧锁完整保留。子进程八步修复已测并重新锁定。第一次恢复提交时每用户的 50 个 Slurm 提交位置已满，未创建替代计算作业。策略训练和正式留出访问为零。[本轮对照](alignment/v490_closed_stall_noise/README.md)

## 2026-11-23 真实相机策略开发对照和首次闭爪刷新

相机早期三次降权两组均为 clean 20/20。12 个原版 Plus 分片与两项独立 CPU 审核全部完成，外部和腕部降权均为 70/120，低于同权重原生 72/120。变化都在传感器噪声，该类两组均为 21/40，原生为 23/40。40 条 clean 完整执行轨迹无触发并逐字节复现原生。[完整结果](alignment/v486_early_camera_reliability/README.md)

首次闭爪前后刷新两组均独立核对为 clean 20/20，各有 13 案多读一次观察。240 条完整 Plus 均经审核，闭爪前 67/120、闭爪后 65/120、同权重原生 72/120。两组背景均为 13/40，23 项归档共同背景失败无一救回。闭爪前两次零动作基础设施退出未计分。新增策略训练和正式留出访问均为零。[完整配对结果](alignment/v487_grasp_transition_refresh/paired_final.json)

对早期相机降权的全部八个成败变化案例，CPU 回放并独立审核了 24 段已有动作。外部降权丢失五案都曾持续双侧接触且移动目标。两种相机降权和闭爪后刷新共同丢失同三个传感器摩卡壶案，另用 CPU `7253681` 查证各策略均能开炉，失败都发生在放壶目标；闭爪后刷新三案均未稳夹壶，外部降权三案均有稳夹并移动。没有调用策略或新增评分。[物理过程与任务谓词](alignment/v488_early_camera_physical_readback/README.md)

## 2026-11-23 运动补偿历史和单帧模糊恢复

冻结原生 784 动作接口，历史方案用当前、提前 8、16 步的外部相机观测做光流对齐。在独立验收的 40 个传感器配对案例中，门控历史像素 RMSE 降 4.82%，前四步平移误差增 6.97%。方向性单帧细节恢复在 22 个主要模糊案将像素 RMSE 从 18.887 降到 18.541，低于预锁 3% 改善要求。这两组未进入真实闭环。只用原始 clean 标定，无额外策略更新。[历史动作](alignment/v482_motion_compensated_sensor/verified.json) · [单帧对照](alignment/v483_clean_edge_restoration/verified_pixels.json)

复用原始 clean 边缘统计，降低动作专家的外部相机读取权重。冻结 H100 与独立 CPU 已完成 120 个早期传感器状态和 142 个隔离 clean 窗。外部降权的平移误差较原生降 4.25%，反向等幅腕部降权增 8.24%，clean MAE 几乎不变。持续应用早期未过 5% 准入。用相同配置重测全部 40 条轨迹的第 64、128 步，独立核对 80 个真实动作块，合计只改善 0.38%，第 64 步退化。持续降权停止扩展。[早期独立对照](alignment/v484_camera_reliability_attention/verified.json) · [中途验收](alignment/v485_later_camera_reliability/verified.json)

早期三次重规划假设已单独锁定真实闭环和反向对照。候选与控制各从 20 个 clean 开始，全部成功后才各自提交 120 个原版 Plus 开发案例。Clean 作业 `7253255`／`7253257` 均在真实模拟器完成首案，两组不触发、254 步成功和原生完整动作逐字节一致。各自审核、调度 `7253256`／`7253258` 等待完整批次。新增正式留出访问和训练仍为零。[真实作业](alignment/v486_early_camera_reliability/submission.tsv) · [首案动作回读](alignment/v486_early_camera_reliability/first_clean_readback.json)

## 2026-11-23 动作视觉键／值拆分和局部时序

两组冻结 H100 与独立 CPU 已实际验收 80 个原版背景配对状态。23 个共同失败的较晚状态，首四步平移 RMS 从原生 0.11088 降到只恢复键 0.08159、只恢复值 0.07222、两者 0.02577，夹爪分歧 13、13、8、3。较早状态的平均平移以恢复键更明显，八任务等权配对区间跨零。这里的 clean 条件只用于定位。[机制结果](alignment/v479_action_key_value/verified.json) · [任务等权配对](alignment/v479_action_key_value/paired_task_readback.json)

只用原始 clean 频谱参照构造视觉值的 v481 已实际验收 80 个配对背景状态和 142 个隔离 clean 窗。只换值的 clean 动作 MAE 增加 0.15%，两个时点的背景共同失败平移 RMS 分别增加 10.6% 和 6.5%，未过部署准入。首次分片在首帧渲染失配后零动作退出，替换节点按原协议完成。没有额外计分闭环或训练更新。[可用候选完整结果](alignment/v481_clean_value_alignment/verified.json) · [作业及恢复](alignment/v481_clean_value_alignment/submission.tsv)

任务几何区域内的 DINOv3 时序检索在固定 4,462 个原始 clean 时刻实际完成。正确区域相对全局将命中从 4/89 升至 7/89，误报从 6 增至 19。等量错位是 6/89、36 个误报。未过部署准入。训练仍挂起，无新计分 rollout。[逐窗和覆盖](alignment/v480_local_visual_phase/verified.json)

## 2026-11-23 门控双视角和均匀视觉时序完成

门控双视角已独立验收两组 80 条原版 Plus 背景闭环。任务区域 12/40，等幅移位与同权重原生各 13/40，历史 v398 为 14/40。任务区域相对原生无改善、1 例退化，23 个历史共同失败仍为 0/23。两组 clean 均 20/20。真实背景门控两臂一致触发 18/40，有一例与旧离线记录不同。按保存原始首帧复算并校验了全部实际动作，差异案例相机像素与旧档案逐字节相同。冻结阈值和旧失败记录均保留。这条方案停止扩展。[逐案和录像](alignment/v475_edge_gated_joint_policy/verified_background.json) · [结果](alignment/v475_edge_gated_joint_policy/control_comparison.json)

在相同首帧像素与 clean 模板图像上，等比例整数灰度计算复现同一案例跨阈值，证明中位数边缘筛选对数值细节敏感。部署未变。三组历史命令的独立无渲染重放确认，任务区域唯一退化例成功把碗放进抽屉，但在 520 步内未关上，两个对照均完成。无新增计分回合或训练更新。[数值复算](alignment/v475_edge_gated_joint_policy/numeric_replay.json) · [物理阶段](alignment/v475_edge_gated_joint_policy/drawer_replay.json)

原始 clean 示范的因果本体匹配，在首次闭爪附近将前四步夹爪不一致次数从 0.789 降到 0.683，平移误差没有明确改善。加入冻结 DINOv3 后，在按事件加密的诊断网格命中 21→23。用 71 条隔离示范的 4,462 个观测时刻重新按每四帧固定抽样，仅命中 3→4/89，误报同为 6/2,246，未过部署准入。没有启动训练或向 Plus 部署该夹爪规则。旧 32-token 和独立动作头保持暂停。[因果本体](alignment/v476_causal_demo_phase/README.md) · [事件窗口](alignment/v477_visual_demo_phase/README.md) · [均匀窗口](alignment/v478_uniform_visual_phase/README.md)

## 2026-11-23 32-token clean 回归复核

按请求再从原评测文件核对历史 warm 20k 基线、三组 32-token 和同权重恢复。首段动作 180/180 与规划日志哈希相符，八组评测的完整执行块 6,346/6,346 相符。恢复原生接口的 15 例改善分布在 8 个任务。另核对原生 7,500 步三组的归档摘要哈希，clean 各为 20/20。Slurm 的续训及待启动调度保持挂起。本次只运行 CPU 复算，新增训练更新、GPU 作业和 rollout 均为零。[复核记录](alignment/clean_interface_diagnosis_20261118/clean_32_token_verified_20261123_et.json)

本轮只读复算已存记录。无对齐 20k 的 checkpoint SHA-256 与原闭环逐条记录一致。20 个相同起点只恢复原生 H17 的 784 个视觉 token，clean 从 5/20 升至 20/20，15 例败转胜，覆盖 10 个任务中的 8 个。历史 warm 20k 为 20/20。76 份固定验证原件的哈希全部一致。旧 32 用学习到的视觉摘要替换整个原生视觉输入，动作侧只更新了 475,136 个 Q/V LoRA 参数。已核查的恢复、动作反归一化、重规划和执行记录未发现能解释回归的推理错误。保留原生接口作为对照，相关训练仍暂停。本次新增训练更新、GPU 提交和 rollout 均为零。[逐案和录像](alignment/v69_native_regression/paired_clean_results.csv) · [训练与推理核查](alignment/clean_interface_diagnosis_20261118/clean_32_token_review_20261122.md)

## 2026-11-23 外部区域 clean 验收和移动腕部几何

v473 已完整验收，始终开启的任务区域/移位 clean 19/20、20/20，原生 20/20；预锁资格拒绝，背景派发取消。v475 门控两臂及原生 clean 都是 20/20，新 40 条 clean 闭环均未触发，全部命令逐字节复现。背景四个真实分片 7252524–7252527 已提交，配对审核 7252528 依赖四个终态。训练仍挂起。 [始终开启](alignment/v473_joint_geometric_closedloop/verified_clean.json) · [门控已完成 clean](alignment/v475_edge_gated_joint_policy/verified_clean.json) · [Plus 作业](alignment/v475_edge_gated_joint_policy/submission.tsv)

v475 门控的两条真实 clean 回合均恢复 `clean_t00_i08` 到 251 步成功，动作与原生逐字节相同。首案的跨节点边缘分数有约 2.15e-6 差异，门控判定相同。仅替换独立 CPU 审核和下游派发为 7252450/7252451，原冻结 GPU 实验继续。 [实际失败案复核](alignment/v475_edge_gated_joint_policy/formerly_failed_clean_check.json) · [审核恢复](alignment/v475_edge_gated_joint_policy/audit_recovery.tsv)

v473 始终开启任务区域已独立验收为 19/20，唯一真实超时 `clean_t00_i08`，预锁背景资格未达到。移位 clean 对照继续。v475 复用 clean 首帧阈值，未触发时完全走原生。过去同清单 clean 0/20、背景 19/40 触发，CPU 接口核对通过。两组新 clean H100 7252402/7252403 已运行，背景派发只依赖实际 clean 审核通过，训练保持暂停。 [始终开启的实际审核](alignment/v473_joint_geometric_closedloop/verified_task_region_clean.json) · [门控与作业](alignment/v475_edge_gated_joint_policy/README.md)

v473 双视角真实 clean 首例已通过动作、种子、初态及双掩码独立核验。v474 两视角分歧回退在早期有小幅改善，但距抓取 16 步的困难案例改善数从始终联合的 18 降至 9，保留主配置。 [真实首例](alignment/v473_joint_geometric_closedloop/first_clean_integration.json) · [回退对照](alignment/v474_cross_view_action_agreement/README.md)

v472 两批和独立 CPU 已完成。晚期背景联合平移 RMS 0.093812 对原生 0.095932、外部 0.094730、腕部 0.095024、移位 0.096558，困难组改善 18/23，早期和夹爪无同样收益。v473 固定真实 clean 和 40 个原背景同案，CPU 接口通过，两臂 clean GPU 7252329/7252330 和独立审核 7252331 已提交。训练仍暂停。 [联合实测](alignment/v472_joint_geometric_readout/matched_reader_comparison.json) · [部署计划与作业](alignment/v473_joint_geometric_closedloop/README.md)

v467 80 条原版背景闭环全部独立验收。任务区域 11/40、等幅移位 11/40、原生 v184 13/40、既有 v398 14/40。任务区域相对移位 2 胜 2 负，两组在 23 个共同失败案例仍各 0/23。固定外部区域停止扩展。v472 两批联合读出已经领取 H100，首批通过精确归档渲染。训练保持暂停。 [完整背景](alignment/v467_projected_grasp_background/verified.json) · [固定状态与闭环](alignment/v470_geometric_action_correction/closedloop_correspondence.json) · [联合读出](alignment/v472_joint_geometric_readout/README.md)

v469 完成两批 H100 和独立 CPU 验收。距抓取 16 步的背景平移 RMS 从 0.095932 到 0.095024，腕部移位对照 0.096518。与外部区域的已测差值算术相加时，困难案例晚期 MSE 降 3.99%，较早时点反而略升。v472 已通过真实接口 CPU 检查并提交两批真实联合读出。 [腕部测量](alignment/v469_dynamic_wrist_readout/README.md) · [算术诊断](alignment/v470_geometric_action_correction/cross_view_linear_readback.json) · [联合测试](alignment/v472_joint_geometric_readout/README.md)

v467 任务区域已独立验收 40/40 个固定背景案例，成功 11/40 对同案 v184 13/40 和 v398 14/40。相对 v184 两胜四负。两臂等幅移位仍执行。v469 两批均取得 H100，并通过多条归档渲染的精确比较。 [任务区域全组及六个分歧录像索引](alignment/v467_projected_grasp_background/verified_task_region40.json)

v470 将外部区域引起的平移修正分解到干净参照方向。距抓取 16 步的 23 个共同失败背景案例中，匹配区域有 13 例误差下降，合计 MSE 降幅 2.39%；距抓取 32 步几乎无收益。v468 在已有 140 个真实起点的腕部区域均有效，中位 15 格。v471 在 71 条原始 clean 示范的因果门控复核表明，距离软门控会在距闭爪 16 步只保留 13.1% 平均剂量，暂不部署。 [动作方向](alignment/v470_geometric_action_correction/README.md) · [腕部起点](alignment/v468_dynamic_wrist_grasp_prior/reset_support_verified.json) · [门控测量](alignment/v471_grasp_attention_timing/README.md)

v467 首个真实背景案例成功并通过独立行动审核，区域分支从第一条指令起改变输出。两臂全部四个背景分片已提交。v469 两批腕部冻结动作均已实际提交，无结果前不报告动作或控制提升。 [首例原版 Plus 回执](alignment/v467_projected_grasp_background/first_plus_integration.json) · [腕部两批作业](alignment/v469_dynamic_wrist_readout/submission.tsv)

v467 四个背景分片已全部提交，两组任务区域已取得 H100。首片通过精确重置并恢复原生权重。等幅对照等待正常调度。v469 第 0 批冻结腕部诊断也已提交，另一批接续 PACE 额度。 [背景作业](alignment/v467_projected_grasp_background/submission.tsv) · [腕部作业](alignment/v469_dynamic_wrist_readout/submission.tsv)

v467 原版背景闭环的首个任务区域分片 `7252027` 已提交。原节点满载，在启动前改到通过移位 clean 精确重置的节点。待全量结果审核后再判断控制收益；其余分片和 v469 接续正常额度。 [实际作业](alignment/v467_projected_grasp_background/submission.tsv)

v466 移位重试 `7251895` 正常结束，原生、任务区域和等幅移位各 20/20，独立核对两臂所有实际命令。v467 实际 clean 准入通过，PACE 首次派发受用户 50 个作业的上限约束。 [clean 配对完成](alignment/v466_projected_grasp_closedloop/verified_clean.json) · [背景计划](alignment/v467_projected_grasp_background/README.md)

v466 任务区域真实 clean 20/20，与原生相同，CPU 复核 654 个已发送动作块和全部 20 个配对起点。移位重试已通过精确重置并执行原清单。v467 冻结 40 个同案原版背景纹理闭环，两臂同种子，作用域 CPU 检查通过。 [主组命令](alignment/v466_projected_grasp_closedloop/task_region_clean_readback.json) · [背景闭环](alignment/v467_projected_grasp_background/README.md)

v468 从原始 clean 示范确定的椭球投向移动腕部，独立 71 条示范的抓取前 16 步，区域中位 25/196 格，命中 71/71，等面积移位 0/71。已复现全部 71 个运行时区域。v469 冻结动作诊断锁定并通过 CPU 接口和同种子测试，实际 GPU 待作业容量。模型训练继续挂起。 [腕部几何](alignment/v468_dynamic_wrist_grasp_prior/README.md) · [动作诊断](alignment/v469_dynamic_wrist_readout/README.md)

## 2026-11-23 核对更大范围的运动提示和夹爪对照

v462 已全部验收。原生 v184、匹配夹爪、等幅移位的 clean 均 20/20，120 案 Plus 分别 72/120、67/120、70/120。匹配 2 胜 7 负，传感器从 23/40 降到 18/40。v466 任务区域真实 clean 正在运行，移位在首个 RGB 重置检查失败，零动作、零得分，保留原始记录并按原协议恢复。训练仍挂起。 [完整配对](alignment/v462_gripper_only_retrieval/paired_development.json) · [几何闭环进度](alignment/v466_projected_grasp_closedloop/README.md)

v462 前 100 个 Plus 通过全过程动作审核，原生 69/100、任务匹配 64/100、移位 67/100。任务匹配 1 胜 6 负，其中 4 负在传感器扰动。第六对匹配组仍在运行，移位组已正常结束。v466 的原生几何区域和同幅移位 clean 测试通过接口检查并提交两块 H100，作业 `7251857`、`7251858` 等待 PACE 用户并发额度。训练保持暂停。 [100 案逐例证据](alignment/v462_gripper_only_retrieval/paired_development_through_shard_5.json) · [几何 clean 作业](alignment/v466_projected_grasp_closedloop/submission.tsv)

v462 第四对通过真实动作审核，累计前 80 个 Plus 原生 53/80、任务匹配 49/80、移位 51/80。任务匹配相对原生 1 胜 5 负。v464 全部冻结推理及独立审核完成。抓取前 16 步，任务区域把平移误差 0.095932 降至 0.094730，移位为 0.096079。较早时点变化很小，固定状态数据暂未产生控制成功率。新 v466 复用该原生读出、同幅几何对照和已匹配起点，先测 clean 闭环。 [80 个 Plus 配对](alignment/v462_gripper_only_retrieval/paired_development_through_shard_4.json) · [几何动作诊断](alignment/v464_projected_grasp_attention/effects.json) · [直接 clean 入口](alignment/v466_projected_grasp_closedloop/README.md)

v465 在 71 条独立原始 clean 示范中逐帧验证了任务区域与闭爪时机。66 个真实闭爪时点位于区域内；49 条示范首次入区在闭爪前 8 步内，17 条提前 9–32 步，5 条从未在闭爪前或当步入区。保留区域软加权，未部署硬闭爪触发。v464 两批均取得 GPU，第 1 批已完成，第 0 批通过 clean 渲染阶段的精确核验。独立审核 `7251794` 已提交并等待第 0 批。 [闭爪时机](alignment/v465_geometry_close_timing/README.md) · [真实作业](alignment/v464_projected_grasp_attention/submission.tsv)

v462 前 60 个 Plus 已完成逐案动作审核。原生、任务匹配夹爪、等幅移位夹爪分别为 41/60、37/60、39/60，clean 各 20/20。匹配组相对原生 0 胜 4 负，其中 3 次发生在传感器扰动。全部 6 条成败分歧的执行回读都从单独一个夹爪命令开始。剩余配对继续按锁定协议。v464 第 1 批 `7251703` 真实完成，另半批等待并发 GPU 分钟额度。训练及其派发保持挂起。 [已审核配对](alignment/v462_gripper_only_retrieval/paired_development_through_shard_3.json) · [命令复核](alignment/v462_gripper_only_retrieval/outcome_readback_through_shard_3.json) · [几何推理](alignment/v464_projected_grasp_attention/README.md)

v464 已将 v463 的任务区域接入冻结原生动作读出。CPU 测试通过，三个条件复用一次视频特征和同一个动作种子。预锁 40 个背景案例的 80 个匹配状态和 20 个独立原始 clean 窗口，比较原生、任务区域和同幅移位区域。GPU 推理尚待 PACE 名额。[动作方案](alignment/v464_projected_grasp_attention/README.md) · [锁定清单](alignment/v464_projected_grasp_attention/plan.json)

v463 在 308 条原始 clean 参考和 71 条独立 clean 验证上完成首次闭爪位置测试。同任务位置误差中位数 2.44 cm，任务椭球覆盖 66/71。投影到外部相机后，旧背景开发案例两个时点均为 14/24，区域中位 9/196 格，同面积移位均为 0/24。仅用 clean 标定可复现上述覆盖。已实现软注意力输入，未新增训练或计分闭环。[几何与投影](alignment/v463_clean_grasp_target_prior/README.md)

v462 的两组各 20 个 clean 闭环全部完成，配对 CPU `7251088` 通过。匹配与移位均为 20/20，实际改变夹爪命令 8 和 3 条，各 18 个未触发回合完整复现原生动作。两个触发案例中，三组两两比较的首次实际分歧均只涉及夹爪。原版 LIBERO-Plus 开发评测的第一对同案分片 `7251202`、`7251211` 均已运行。训练保持挂起。[闭环汇总](alignment/v462_gripper_only_retrieval/paired_clean.json) · [首个执行差异](alignment/v462_gripper_only_retrieval/action_divergence_clean.json) · [协议和 Plus 作业](alignment/v462_gripper_only_retrieval/README.md)

v462 Plus 第一对分片和独立审核 `7251412` 均已完成。首批 20 个同案案例的原生与位置匹配均为 18/20，移位为 17/20。两组分歧从夹爪指令开始，唯一成败差异来自原生也能成功的背景案例。后续匹配分片 `7251347`、`7251361` 因相机起点哈希不一致退出，均零动作、零成绩。两个分片的重试 `7251374`、`7251490` 已入队，继续按名额补齐全部锁定案例。[首批结果](alignment/v462_gripper_only_retrieval/paired_development_through_shard_1.json) · [起点逐图复核](alignment/v462_gripper_only_retrieval/reset_allocation_readback.json) · [作业表](alignment/v462_gripper_only_retrieval/submission.tsv)

v462 全部六对 Plus 分片均已提交。第二、第三分片的两个移位对照已完成，匹配重试均通过相机检查并在计分。完整的新增同案结论仍以双边动作审核为准。[调度表](alignment/v462_gripper_only_retrieval/submission.tsv)

v459 的两个 H100 分片和独立 CPU 审核已完成。按实际指令纠正错任务参考后，两个背景时点的 DINOv3 匹配相似度中位差为 +0.144 和 +0.166。临近抓取平移 RMS 原生 0.09593，正确匹配 0.09452，移位 0.09272。较早时点的正确匹配升至 0.13749，原生 0.12336。20 个独立 clean 窗口和 80 段原生背景动作逐值复现。[完整复测](alignment/v459_instruction_matched_patch_retrieval/README.md)

v460 的锁定分解也已完成。临近抓取时两路检索共有动作变化降低平移误差，匹配与移位差分使误差升高。固定抓取时机只在 5/40 条较晚状态触发，平均误差上升。优化器更新和新增闭环计分为零。[分解结果](alignment/v460_correct_task_retrieval_contrast/README.md)

v461 在相同状态隔离夹爪。距抓取 16 步，23 个共同失败背景案例的原生夹爪分歧是 48/184，正确匹配 37/184，移位 41/184。既有 DINOv3 首帧阈值保留该信号并触发 2/20 个 clean 起点。v462 实现只替换夹爪的组件，160 段真实归档动作的位姿字节保持一致。暂无 H100 集成或新闭环结果，训练继续挂起。[夹爪复核](alignment/v461_retrieval_gripper_signal/README.md) · [组件验证](alignment/v462_gripper_only_retrieval/README.md)

v453 clean 作业 `7250425` 在首例相机哈希检查失败。物理状态、指令和 proprio 逐值一致，外部和腕部画面分别有 4,037 和 1,508 个像素变化。独立重核了原始数组和全部哈希。该作业属于基础设施失败，零策略动作、零计分。训练继续挂起。[起点复核](alignment/v453_envelope_direct/reset_failure_7250425.json)

已汇总与最新 clean 回归有关的配对证据。20k 无对齐 32-token checkpoint 保持原权重、动作归一化与重规划，只恢复 H17 原生 784 个 token，20 个匹配起点由 5/20 恢复至 20/20。动作头训练只更新 Q/V LoRA 与相关视觉模块，整套动作 DiT 未重新训练。此前已核对同权重推理、训练与动作实录。相关训练依然挂起。[32-token 证据链](alignment/clean_interface_diagnosis_20261118/clean_32_token_review_20261122.md)

v455 H100 重试 `7250499` 已完成并通过 CPU 审核。正确任务参考下较晚帧 DINOv3 在 clean 触发 2/20、背景 39/40，首帧参考在 clean 触发 14/20。v457 的只读边缘检测接口在 140 个归档起点逐案吻合，正常 0/20、背景 19/40。两批固定状态推理 `7250547`、`7250560` 已运行，v453 真实 clean `7250425` 等 GPU 额度。暂时没有新增闭环成功数或训练更新。[DINOv3 复核](alignment/v455_instruction_matched_familiarity/README.md) · [边缘接口](alignment/v457_edge_gate_runtime/README.md) · [背景作业](alignment/v452_envelope_ood_transfer/submission.tsv)

v458 在固定背景分片出结果前锁定 40 案的首帧判定与分组评估。保留 19 个触发、21 个未触发的案例，以及原生、局部残差修正、等幅方向三个条件。独立 CPU 审核 `7250585` 已提交，等待两个 GPU 分片完成。[固定状态配对计划](alignment/v458_gated_transfer_readback/README.md)

v458 已完成旧案例的检测覆盖复核。此前 14 套策略共同失败的 23 个背景案例中，DINOv3 全部触发，边缘分数触发 15 个。对 clean 的触发分别为 2/20 和 0/20。尚未产生新的闭环成功数。[逐案交集](alignment/v458_gated_transfer_readback/historical_gate_coverage.json)

v452 两批 GPU 与独立 CPU 核验均完成，80 段历史原生动作、物理状态及参考来源复现。较晚状态背景平移 RMS 从 0.09593 到 0.09413，等幅对照 0.09396。v458 按首帧检测修正时为 0.09455，较早状态略退化。没有看到超出等幅对照的稳定动作收益，暂不扩大该修正到 Plus 闭环。v453 的 clean 闭环模拟评测 `7250425` 仍待 PACE GPU 额度。新增训练与计分 rollout 为零。[背景复核](alignment/v452_envelope_ood_transfer/README.md) · [首帧分组](alignment/v458_gated_transfer_readback/README.md)

v456 已完成按任务指令匹配的双相机边缘检测。原始 clean 校准阈值在 20 个正常模拟起点零触发，背景 19/40、传感器 24/40、光照 4/40 触发，覆盖 23 个共同背景失败中的 15 个。没有改变任何策略动作。[边缘分数检查](alignment/v456_instruction_matched_edge_gate/README.md)

v455 按正确任务指令锁定 140 个旧起点的熟悉度复核，保持原始示范阈值和参考帧。首次 H100 `7250442` 在载入教师时零结果退出，按原协议重提 `7250499`。v453 闭环适配器已通过 CPU 检查。[熟悉度修正复核](alignment/v455_instruction_matched_familiarity/README.md) · [真实闭环](alignment/v453_envelope_direct/README.md)

v454 用实际指令确认评测任务编号与原示范顺序完全不同。v440 80 条背景检索、v442/v444 各 140 个模拟起点和 v450 20 个相机对照均用错参考任务。按指令修正后，外部和腕部正常模拟起点边缘相似度由 0.450/0.430 回升到 0.947/0.840。旧记录加注，v184/v398 原生闭环与 v449/v451 原训练数据内部验证保留。v452/v453 在启动之前已改为按指令匹配。[编号审计与相机复算](alignment/v454_task_identity_audit/README.md)

v451 完成 71 个 clean 原始示范。局部范围收缩平移 RMS 为 0.01619，原生为 0.01599，等幅对照为 0.01615。两组均保留所有原生夹爪命令。v453 已提交按指令修正的真实 clean 闭环分片 `7250425`，v452 同状态背景转移仍等提交余量，暂无新的计分结果。[局部支持验证](alignment/v451_clean_memory_envelope/README.md) · [背景分片](alignment/v452_envelope_ood_transfer/README.md) · [真实闭环协议](alignment/v453_envelope_direct/README.md)

v450 已核验 51 条原始 clean 示范首帧和 20 个正常模拟器起点。外部边缘相似度中位数从 0.951 降到 0.450，腕部从 0.879 降到 0.430。固定翻转、相机交换、RGB/BGR 和 ±8 像素平移没有一致修正该差距。零 Plus 输入、训练更新或 rollout。[相机诊断](alignment/v450_reset_camera_geometry/README.md)

v449 完成全部 71 个独立 clean 窗和配对审核。状态匹配检索平移 RMS 0.03243，低于稀疏 0.03711 和移位 0.03752，高于原生 0.01599。相对原生 68/71 变差，51 个新增独立窗全部退化，未进入 Plus 闭环。零策略更新。[完整结果](alignment/v449_state_matched_visual_retrieval/README.md)

v448 完成 308 条原始 clean 训练示范的参考覆盖检查，评估 71 条独立示范的 142 窗。把真实动作仅用于评分时，较宽本体近邻参考提高平移和夹爪的相容性，最近参考距离中位数从 0.280 降至 0.092。旧 DINO 的位置匹配中位仅 7.1% patch 落在原库本体最接近三条之外，新增状态覆盖比只缩小旧候选更有依据。零策略更新与零 rollout。[本体覆盖](alignment/v448_clean_pose_bank_support/README.md)

v447 已在历史匹配状态完成平移与夹爪组合复算。联合替换在 23 个背景共同失败案例中有 6 案两项同时改善，独立 clean 平移误差约翻倍。保守的一致性规则只触发两案，平均未改善。未新增训练或计分 rollout。[分量实验](alignment/v447_coupled_grasp_retrieval/README.md)

v446 科学复算已完成。23 个共同背景失败案例首段即有平移偏差，距抓取 32 步的中位误差 0.15235，闭爪分歧在更晚的窗口出现。固定起点平移校正使后两个时点各 29/40 案变差。只保留局部检索与近期方向一致的成分弱于当前修正；减半修正仍损害 clean，均未进入闭环。零新增训练或 rollout。[错误时点与修正对照](alignment/v446_background_action_onset/README.md)

v445 完成 14 套已执行策略的同案合并和 1,260 份物理起点及元数据复核。整回合事后选择上界为 Plus 81/120，背景 17/40。23 个共同背景失败中，参考策略有 18 个未把首目标移动 2 cm。旧同状态干净视觉特权修正在这些 23 案成功 18 个。直接 v398 仍为 clean 20/20、Plus 73/120。零新增训练或 rollout。[策略覆盖与失败阶段](alignment/v445_archived_policy_coverage/README.md)

v444 首帧对照已完成 H100 `7250130` 和独立审核 `7250137`。较晚帧库与首帧库都把 20 个正常模拟器起点和各 40 个扰动起点全部标为低相似度。单独校准参考阶段不足以解决误报。初次 CUDA 初始化零结果保留。[对照协议和结果](alignment/v444_start_phase_reference/README.md)

v443 从固定状态动作分别复算幅度和方向。距抓取 16 步的背景平移误差为原生 0.09593、只换幅度 0.09377、只换方向 0.09132、统一缩放 75% 为 0.11255。三项均损害独立 clean，未部署。零新增训练和 rollout。[幅度和方向对照](alignment/v443_retrieval_action_geometry/README.md)

v442 扩大熟悉度验证已完成 H100 与独立 CPU 验收。正常模拟器起点 20/20 和三类扰动各 40/40 全部触发，独立 clean 示范仅 4/102 窗触发。按冻结阈值回查两个策略得 Plus 64/120，事后最优上限 76/120，均为历史配对复算。新增训练和计分 rollout 为零。[分组与风险读数](alignment/v442_clean_familiarity_transfer/README.md) · [独立验收](alignment/v442_clean_familiarity_transfer/verified.json)

v441 CPU 复算完成。只使用正确与移位检索的共同动作变化，即可接近 v440 在 clean 的退化及临近抓取时的改善。只保留差分仍损害 clean。基于低局部相似度和原生闭爪计划的固定组合规则在 20 个 clean 窗和较早背景时点零触发，临近抓取时触发 11/40，全组平移误差仅下降约 0.6%。未新增闭环或训练。[分解、触发与逐案结果](alignment/v441_retrieval_control_contrast/README.md)

v440 两批冻结诊断与独立审核完成。接近抓取 16 步，局部匹配的平移误差从 0.09593 降至 0.08463，移位对照为 0.09270。距抓取 32 步时局部匹配使误差上升。独立 clean 从 0.01796 升至 0.03585，18/20 窗变差。全时刻混合未通过筛选，未启动闭环。新增训练更新为零，正式留出保持封存。[结果表](alignment/v440_clean_patch_memory_retrieval/README.md) · [独立逐案复核](alignment/v440_clean_patch_memory_retrieval/verified.json)

v440 的 CPU 路由断言与文件校验通过，已锁定 60 条原始 clean 训练示范、20 个独立 clean 验证窗口和 40 个旧背景案例各两个抓取时点。首批节点清单误申请两个节点，已取消。两项单节点作业随后在回放初始化时发现日志路径仍指向旧目录，未产出诊断结果。修正并验证路径后按同一协议重交 H100 `7249566`、`7249567` 与 CPU 审核 `7249568`，保留了原清单和失败日志。动作头沿用原生 784 个位置，只在当前槽比较局部匹配和移位检索。权重冻结，训练仍挂起，尚无新闭环结果。[本轮协议](alignment/v440_clean_patch_memory_retrieval/README.md) · [冻结清单](alignment/v440_clean_patch_memory_retrieval/plan.json) · [恢复作业表](alignment/v440_clean_patch_memory_retrieval/renderer_recovery.tsv)

v439 冻结的原始 clean 阶段检索全部完成，308 条训练示范 3,079 窗进入参考库，71 条独立验证示范 844 窗。独立验证开爪到闭爪 AUROC 为当前 0.833、时间变化 0.793、组合 0.791、本体 0.814；组合五票正确 21/216、过早 6/329。规则无新增闭环评测。CUDA 零结果分片已恢复，CPU 只复算存量特征，训练保持暂停。[独立评分](alignment/v439_clean_grasp_phase_retrieval/verified.json) · [时机复算](alignment/v439_clean_grasp_phase_retrieval/open_to_close_readback.json)

v436 全 140 个新回合完成独立审计，clean 20/20、Plus 73/120，逐案同 v398。五例实际接管八次，零救回。v438 的 40 个背景案例、两个抓取阶段和独立审计已完毕。两视角的 DINOv3 边缘强度时间变化优于 v2，尤其腕部方向余弦中位为 0.908 对 0.671，背景漂移比为 0.363 对 0.603。该结果是教师度量，不产生新闭环成绩。训练保持暂停。[冻结接管全量结果](alignment/v436_grasp_handoff_direct/verified_140.json) · [阶段教师对比](alignment/v438_grasp_phase_teacher_transfer/verified.json)

旧背景回放的闭爪时机复算完成。距抓取 16 步、同状态的 40 个八步规划中，原策略对共同 clean 参考有 43 条过早、16 条错过。只恢复两视角当前 token 后为 11／5，恢复未来为 29／6。同预算原生 42／18，DINOv2 26／25，DINOv3 30／23。简单延迟只减少四条 Plus 分歧，却新增两条 clean 错过，未部署。v436 六个 Plus 分片保持运行，已观察到真实接管。训练仍暂停。[时机分解](alignment/v437_clean_grasp_observation_timing/README.md) · [冻结闭环作业](alignment/v436_grasp_handoff_direct/submission.tsv)

v436 clean 20/20 与 v398 逐案动作一致，305 次额外预测无接管，六个 Plus H100 分片全部实际启动。v437 完成 142 个 clean 窗的八种观察组合与独立验收。闭爪窗前四步正确为原生 71/71、本体滞后 71/71、外部滞后 1/71、腕部滞后 0/71。结果用于定位两视角当前信息的角色，训练继续暂停。[直接 clean 结果](alignment/v436_grasp_handoff_direct/verified_020.json) · [观察时机结果](alignment/v437_clean_grasp_observation_timing/verified.json)

v436 前两条 clean 轨迹通过首起点与动作哈希复核，实际命令与 v398 逐字节相同，两案皆成功，分别运行了 16 和 15 次额外预测且零接管。全部 clean 仍在执行。另锁定 v437 原始 clean 71 条独立示范的 142 个窗，冻结检验外部、腕部、本体单路或组合滞后八步时的闭爪误差。两个 H100 与 CPU 独立验收均已提交，训练保持暂停。[作业](alignment/v436_grasp_handoff_direct/submission.tsv) · [观察时机协议](alignment/v437_clean_grasp_observation_timing/README.md)

v435 已核验 212 个独立原始 clean 窗，固定接管规则零触发。主策略在 71/71 个闭爪窗预测了正确时机，v119 为 68/71；两种替换与 v184 逐值一致。v436 直接闭环保持规则不变，固定 20 clean 和 120 Plus 开发案例。clean H100 7248964 已开始，独立审核后释放全部 Plus 分片。训练继续暂停。[冻结 clean 结果](alignment/v435_frozen_grasp_agreement/verified.json) · [直接闭环作业](alignment/v436_grasp_handoff_direct/submission.tsv)

运动提示的全部 280 条新回合与 12,318 个动作块完成独立核验。历史基线、真实提示、错位提示 clean 均 20/20，Plus 分别 73/120、65/120、70/120。真实提示相对 v398 两胜十负，固定配方无闭环收益。v434 的 24 个背景难例完整验收，特权恢复平移 5/24、加夹爪 15/24、加旋转 9/24、完整视觉 19/24。新 v435 仅用既有两套冻结权重，在原始 clean 的 212 个独立常规和闭爪事件窗口核查指令转移。H100 已启动，训练继续暂停。[全量直接评测](alignment/v433_motion_readout_development/verified_280.json) · [完整机制诊断](alignment/v434_background_gripper_and_rotation/paired_summary.json) · [冻结筛查](alignment/v435_frozen_grasp_agreement/submission.tsv)

四个已验收的配对 Plus 分片涵盖 80 案，v398 58/80、真实运动 51/80、错位 54/80。夹爪机制诊断前三组 18 案，平移 4/18、加夹爪 11/18、加旋转 8/18、全量视觉 14/18。最后诊断分片在起点校验退出且无执行动作，已按同条件重提交并实际运行。两套完整结果仍待验收，训练暂停。[Plus 80 案](alignment/v433_motion_readout_development/partial_verified_plus_080.json) · [夹爪 18 案](alignment/v434_background_gripper_and_rotation/partial_verified_018.json)

## 2026-11-22 检验真实历史观察能否给动作注意力提供局部线索

v434 前两组 12 案已复算 1,055 个动作块。仅平移 4/12、加夹爪 7/12、加旋转 5/12、完整视觉 9/12。v433 同状态分解发现第 64 步真实运动提示沿所需平移方向的修正中位为 0.33%，两个时刻的 192 条夹爪指令均不变。全量评测的剩余 GPU 分片均已启动，最终配对汇总重接。训练继续暂停。[夹爪 12 案](alignment/v434_background_gripper_and_rotation/partial_verified_012.json) · [运动命令分解](alignment/v433_motion_readout_development/correction_direction.json)

v433 复用 48 个已归档状态，在实际 Plus 固定相机几何下检查目标中心。第 64 步运动提示仅落在 3/24 个目标中心邻域，第 192 步 1/18 个已触发状态。两时点 8 步间目标投影位移中位数为 0。v434 第一组 6 案已独立核验，恢复平移加夹爪为 3/6，恢复平移加旋转为 2/6，旧平移 2/6，旧完整恢复 5/6。均为开发诊断，训练继续暂停。[运动提示几何](alignment/v433_motion_readout_development/target_coverage.json) · [夹爪分片](alignment/v434_background_gripper_and_rotation/partial_verified_006.json)

两组前两个完整 Plus 分片独立验收通过。固定 40 案 v398 29/40、真实运动提示 22/40、空间错位 26/40。真实提示相对 v398 无新增成功、七例退化，尚不代表完整 120 案。夹爪／旋转诊断全部四个 H100 分片及 CPU 审计已提交，首个分片已实际执行。另行 CPU 无渲染旧路径复算有一条比归档早一步终止，未计为严格物理配对。训练保持暂停。[Plus 分片结果](alignment/v433_motion_readout_development/partial_verified_plus_040.json) · [机制诊断](alignment/v434_background_gripper_and_rotation/README.md)

Plus 评测有四次首回合前的基础设施退出，两次 CUDA 初始化、两次起点像素不一致。仅重提这四个零结果分片，合并审计更新为 7248422。原始日志、像素约束和其他八项调度均保留。另复算旧背景视觉恢复命令，完整视觉有用且单改平移无效的 14 案中，12 案的头 64 条平移修复路径命令出现 clean／Plus 夹爪分歧。旧记录只说明候选机制，已锁定分离夹爪和旋转的特权诊断。训练保持暂停。[Plus 恢复](alignment/v433_motion_readout_development/cuda_recovery_20261122.tsv) · [旧轨迹命令复算](alignment/v433_motion_readout_development/recovery_command_readback.json) · [新诊断规则](alignment/v434_background_gripper_and_rotation/README.md)

v433 的 40 条 clean 回合和独立审计已完成。真实图、错位图和既有 v398 各为 20/20。真实与错位在 20/20 案改变了实际动作，首次不同动作的中位索引为 8，且均出自当前和历史原图相同的规划块。已核验 1,266 个完整动作块。十二个 Plus 分片已过 clean 前置审核并开始调度，完整结果待验收。训练仍暂停。[Clean 逐案](alignment/v433_motion_readout_development/verified_040.json) · [空间对照的动作复核](alignment/v433_motion_readout_development/trace_contrast_040.json)

新增 v432 外部相机过去八步局部运动图，仅在外部当前组内改变动作注意力分配，保持相机组总量和两路原图。原始 clean 308 示范统计完成，71 条独立示范的 284 帧对中 281 有局部活动。CPU 锁 7248018 通过总量与错位等量对照检查。四个固定背景诊断分片与 142 窗 clean 动作分片已提交。训练与正式留出评测未动。[算法和作业](alignment/v432_causal_motion_attention/README.md)

48 个冻结背景动作对照及 142 个独立 clean 窗均已完成。第 64 步平移误差原生 0.150748、真实图 0.150127、错位图 0.150696，真实图比错位图好 17/24。第 192 步两者差异很小。独立 clean 的真实图平移 MAE 增约 0.96%，旋转降约 0.54%。以 v398 为共同对照的真实图／错位图直接开发评测已提交，每组固定 20 clean＋120 Plus，不用任何外露数据拟合。[动作验收](alignment/v432_causal_motion_attention/verified.json) · [闭环提交](alignment/v433_motion_readout_development/submission.tsv)

## 2026-11-22 完成后期频谱版闭环及等量前景保护对照

v430 完整 clean 20/20，Plus 67/120 对 v398 的 73/120，零胜六负。光照 35/40、背景 14/40、传感器 18/40，对照 36、14、23。核验 6,168 个完整动作块和 280 份命令数组；110 条 Plus 改变动作，36 条背景动作改变且背景成败完全不变。v431 的 48 个同状态对照完成；第 64 步 DINOv2 掩码的平移误差 0.160070，大于同量位置掩码 0.147867 和原生 0.150748；第 192 步其平移误差 0.153785，与未加掩码的 0.153800 接近，旋转略低。没有推进掩码版到闭环。近期这些已验收方案在对应案例上未救回历史 38 个共同失败，最佳直接仍 73/120，训练保持暂停。[闭环配对](alignment/v430_late_spectrum_routing/verified_140.json) · [动作复核](alignment/v430_late_spectrum_routing/action_impact.json) · [保护对照](alignment/v431_protected_wrist_spectrum/verified.json) · [历史覆盖](alignment/reports/native784_coverage_after_spectrum_20261122.json)

## 2026-11-22 检验持续的粗频谱对齐能否改善背景下的动作

仅原始 clean 估计每相机和任务的粗频带幅度范围，保留相位。CPU `7247382` 完成 228 条拟合、80 条标定、71 条独立验证，568 个独立相机帧中 22 个触发。已锁定和提交固定 140 起点及 24 个背景难例的第 64／192 步冻结动作对照。无新增训练或直接闭环成绩。[方法和锁](alignment/v429_phase_preserving_spectrum/README.md) · [作业](alignment/v429_phase_preserving_spectrum/submission.tsv)

已完成 48 个同状态动作对照。两路校正第 64 步平移／旋转误差 0.150748／0.040774 → 0.154983／0.042817，第 192 步 0.163269／0.033261 → 0.153800／0.032353。持续版未通过早期门槛。142 个独立 clean 窗前四步动作 MAE 0.0119825 → 0.0120335。第 192 步起才开启的候选冻结 v398 路由，clean `7247602` 实测 20/20，5 条轨迹改图并改变动作，631 个动作块独立复算通过。固定 120 个原版 Plus 的六个直接分片均已实际获得 H100，完整结果待验收。零动作启动错误的两个依赖链均保留，修复后使用同一设定。[动作证据](alignment/v429_phase_preserving_spectrum/verified.json) · [真实 clean 配对](alignment/v430_late_spectrum_routing/verified_020.json) · [新闭环作业](alignment/v430_late_spectrum_routing/submission.tsv)

v431 新增腕部前景保护频谱版，复用只用原始 clean 拟合的 DINOv2 读出，并以保留同样数量实际编辑像素的位置读出为对照。锁定和四个实际同状态 H100 分片已提交，复算两时点 48 个既有物理观察。训练保持暂停。[方法和作业](alignment/v431_protected_wrist_spectrum/README.md)

## 2026-11-22 完成平移版传感器评测与背景视觉恢复时长诊断

只改平移版实际 clean 20/20，原版 Plus 的固定传感器开发子集 19/40，对照 v184 和 v398 均为 23/40。一胜五负，32 条传感器回合的动作有改变，首次改动中位第 36 步，2,561 个完整动作块核验通过。不向完整 Plus 扩测试此版。[逐案结果](alignment/v427_periodic_translation/verified_060.json) · [五类扰动](alignment/v427_periodic_translation/sensor_by_family.json)

背景时长诊断从第 64 步开始恢复两路画面。第 128 步撤回为 1/24，第 256 步撤回为 13/24，其中 7 条提前终止复用，从第 64 步持续恢复的历史对照为 19/24。第 256 步撤回丢掉的 6 个成功案例均已有持续闭爪指令。画面来自特权 clean 双胞胎，诊断不计入直接评分。训练仍暂停，直接最佳仍为 73/120。[持续时间逐案](alignment/v428_visual_recovery_duration/verified.json) · [闭爪命令核验](alignment/v428_visual_recovery_duration/release_gripper_commands.json)

## 2026-11-22 检验局部周期纹理能否在抓取前识别并修正

原始 clean 308 条示范校准相机和任务阈值，71 条独立示范的 568 个相机帧中 2 个超界。固定 140 个已归档起点实测 0/20 clean、1/40 光照、2/40 背景、6/40 传感器有像素校正，均改外部相机。首次任务索引断言错误已按指令映射修复。H100 `7246897` 和 CPU `7246898` 完成九例原生动作逐值复现。两个背景案例的平移与旋转均更偏，六个传感器案例中五个平移改善、六个旋转退化。只平移候选单列，原全动作滤波没有闭环分数。训练继续暂停。[方法与作业](alignment/v426_periodic_context_guard/README.md) · [实际动作核验](alignment/v426_periodic_context_guard/verified_actions.json)

v427 已锁定只采用校正预测的平移，保留同一实际状态的原生旋转与夹爪。真实 clean `7247000` 和审计 `7247001` 完成 20/20，6 条轨迹的 7 个块改变平移。独立复算 633 个完整块通过。两个传感器分片 `7247002`／`7247004` 已实际获配 H100，覆盖全部 40 个既有传感器开发案例，分数单列。训练保持暂停。[运行协议和依赖](alignment/v427_periodic_translation/README.md)

独立背景机制测试已锁定。复用 24 个历史难例和连续视觉恢复的已验收动作，在第 128 或 256 步撤回两路 clean 参考后继续执行于原背景模拟器，七条提前正常终止的回合复用。H100 `7247164`–`7247167` 已提交。特权诊断与直接 Plus 分数分开，新优化器更新为零。[恢复时长协议与作业](alignment/v428_visual_recovery_duration/README.md)

## 2026-11-22 完成原始 clean 轨迹判据的冻结策略回退评测

全量 140 条开发回合和独立审计 `7246528`、`7246771` 已完成。clean 20/20，Plus 72/120，光照 36/40、背景 13/40、传感器 23/40。相对 v184 逐案零胜零负，v398 仍最好，为 73/120。23 次切换全部在 v184 的 48 个 Plus 失败案例中，最早第 80 步，中位第 328 步，23 次均改变首条切换动作，零救回。6,057 个全动作块与传输日志逐块吻合。本版不再扩展，训练仍暂停。[全量配对](alignment/v425_clean_trajectory_switch/verified_140.json) · [动作与时间](alignment/v425_clean_trajectory_switch/mechanism.json)

CPU 作业 `7246319` 完成 308 条原始训练示范的任务内划分，228 条用于图库、80 条用于标定，得到 57,673 个三状态窗口。71 条独立 clean 示范中 7 条达到回退条件。最初的 Python 3.10 哈希兼容性失败保留在 `7246310`，修复后按相同规则重跑。新策略从冻结 v184 开始，最近两次重规划的轨迹支持度连续低于阈值时切换到冻结 v119。固定 20 clean＋120 Plus 开发案例做直接比较，阈值不读取 Plus。训练和正式留出仍暂停。[规则和输入范围](alignment/v425_clean_trajectory_switch/README.md) · [实际标定](alignment/v425_clean_trajectory_switch/calibration.json)

首个 clean 作业 `7246421` 在适配器初始化时误读旧目录，零有效案例。只修复策略继承并保留失败记录。恢复作业 `7246514` 和执行审计 `7246515` 已提交，六个 Plus 分片在执行审计通过后启动，不根据 clean 分数调整清单。[失败日志](alignment/v425_clean_trajectory_switch/gpu-7246421.log) · [新调度记录](alignment/v425_clean_trajectory_switch/plus_submission.tsv)

恢复作业 `7246514` 完成，clean 20/20。独立 CPU 复算 648 次判据及模型实际视频种子，没有触发切换，5,117 条执行命令与原生 v184 逐值一致。Plus 结果仍分开记录。[完成记录](alignment/v425_clean_trajectory_switch/development/clean_trajectory_switch/shard0/GPU_7246514/status.json)

## 2026-11-22 检验桌面以上的深度线索能否帮助定位及动作

原始 clean 标定、当前腕部冻结 DA3 与 DINOv2 的独立核验 `7246182` 已完成。47 个原始 clean 窗外观定位误差 17.37 像素，加入高度升至 37.15；36 个 Plus 背景匹配观测从 32.33 升至 41.02。纯高度误差分别 127.26、115.41。已修正零测量的加载版本计数问题，并在已知设备像素差后换节点逐值复现原归档。冻结 v184 的 47 窗动作核验 `7246165` 显示加入高度相对纯外观改变 29 个动作块，相对原生的前四步误差 0.011185→0.011311。本版未进入闭环评分，直接最佳维持 73/120，未增加训练或正式评测。[几何逐案](alignment/v423_depth_target_readout/verified.json) · [真实动作核验](alignment/v424_depth_action_qualification/verified.json)

## 2026-11-22 用原始 clean 示范测试目标与易混淆图块的对比读出

复用 148 条原始 clean 训练示范的 321 窗 DINOv2 特征。按训练示范五折固定系数 0.25。独立 24 示范 47 窗的定位误差，旧图库 17.37 像素，易混淆负样本 26.87，普通负样本 27.17。`7246021` 全量独立核验 40 个成对背景观察，其中 36 个可评分，另 4 个缺该任务的模板。Plus 定位误差三组依次为 32.33、30.71、30.78 像素，加易混淆负样本对旧图库差值区间 −6.18 至 +2.22 像素。首个 Plus 作业在零案例时缺渲染依赖，恢复后照原清单完成。新读出未接入策略。v421 全量独立验收为 clean 18/20、Plus 55/120，光照 26/40、背景 11/40、传感器 18/40，对原生八步零胜 17 负。直接最佳仍为 73/120，训练保持暂停。[v422 同状态结果](alignment/v422_contrastive_target_gallery/verified_transfer.json) · [v421 真实完整结果](alignment/v421_time_aligned_action_noise/paired_final.json)

## 2026-11-22 把四步重规划的动作噪声按物理时间对齐

四步独立中点种子 v420 逐案验收全部 140 条回合，clean 20/20、Plus 60/120。八步原生 72/120；四步 v289 同周期种子 56/120；v290 clean 校准融合 60/120。v420 对八步 1 胜 13 负，对 v289 11 胜 7 负，24 个背景难例零恢复。新 v421 在中点只复用上一预测中对应相同物理时刻的四个初始动作噪声槽，保留 v420 视频种子、新画面和完整八步预测。独立验证 clean 18/20，保留两次真实 520 步超时，20 个首个完整计划与 v420 逐值一致，726 次中点对齐逐槽通过。六个固定 Plus 分片已解除依赖。无新增训练、拟合、正式留出或团队盘写入。[全量逐案对照](alignment/v421_time_aligned_action_noise/paired_independent_midpoint.json) · [v421 独立 clean](alignment/v421_time_aligned_action_noise/verified_clean.json)

## 2026-11-22 背景动作分量诊断及四步反馈直接评测

原生 v184 的 24 个旧背景难例，第 64 步起只换干净画面策略的平移，实际 5/24，仅换旋转及夹爪 0/24。此前完整两路画面恢复 19/24，其中 14 个两种分量各自都未恢复。四片 `7245358`–`7245361` 与独立验收 `7245362` 已完成。另一实验保持同权重和动作预测 8 步，实际执行 4 步，原版 Plus 环境及 520 步时限不变。clean 实测及独立验收 `7245449` 确认 20/20，与八步对照同分。六个 Plus 分片 `7245435`–`7245440` 已实际启动。两项无新增训练或正式留出结果。[动作拆分逐案](alignment/v419_background_command_components/mechanism_summary.json) · [四步 clean 独立验收](alignment/v420_four_step_feedback/verified_clean.json)

## 2026-11-22 双相机背景校正的冻结动作对照

四个 H100 分片 `7245237`–`7245240` 完成同一原生 v184 在 24 个旧背景难例的第 64、192 步的共 48 个状态。独立审计 `7245328` 逐值复现 96 个已归档原图和干净画面动作块。初版 CPU 审计误转 float32 后失败，修正读回精度，未重跑 GPU。第 64 步双相机校正将对干净画面动作的平移 RMS 从 0.15075 提高至 0.15997，10 改善、14 退化，旋转误差增加 26.7%。第 192 步平均平移误差降低 0.7%，夹爪指令分歧增加。142 个隔离 clean 窗的存量核对显示腕部零触发。没有给这组校正追加闭环，当前直接最好 73/120 Plus、20/20 clean。新增训练、正式留出和团队盘写入均为零。[实际动作及独立核验](alignment/v418_two_view_clean_atlas/verified.json) · [方案和运行记录](alignment/v418_two_view_clean_atlas/README.md)

## 2026-11-22 按要求暂停加训并复核 32-token 的 clean 退化

用 CPU 从原评测的元数据、初始状态和动作日志复核 20 个配对起点及 3,753 个动作块。无对齐、当前 V-JEPA2 对齐和未来 V-JEPA2 对齐的 32-token 组各为 5/20、12/20、10/20。无对齐 20k 同一权重恢复 H17 原生 784 后为 20/20，15 案败转胜，历史 warm 基线也为 20/20。已有训练日志与推理检查把主要问题定位到视觉输入整条替换路径与原动作头的配合。暂停期间继续以原生接口作对照。新提交的 v417 试跑和依赖作业 `7245126`–`7245130` 已取消，未产出训练日志或 checkpoint。既有 `7238640` 仍挂起。[接口、训练与推理复核](alignment/clean_interface_diagnosis_20261118/clean_32_token_review_20261122.md) · [逐案配对](alignment/v69_native_regression/paired_clean_results.csv) · [试跑取消日志](alignment/v417_clean_masked_video_distillation/gpu-7245126.log)

## 2026-11-22 24 个背景难例完成视觉恢复诊断，原始 clean 三维拟合已核验

CPU 总审核 `7244892` 完成全部 72 个诊断分支，原始 v184 全部超时。在第 64 步恢复腕部 15/24、恢复两路 19/24，第 192 步恢复两路 11/24；限制成相同 328 步恢复窗口，早期两路仍 16/24，对晚期 11/24。总计核查 29,143 个配对物理步和 2,700 个实际视频种子。诊断中的干净图像来自同物理的第二模拟器，仅用于机制判断。独立 CPU 的三维 atlas 拟合用 1,134 个原始训练帧、276 条示范，246 个隔离帧上的非桌面验证覆盖中位数 0%，不进入策略部署。跨场景权重全量仍 63/120，对照 65/120，已完成的直接最佳 73/120。本轮没有新增优化器更新或正式留出评分，5,000 步仍挂起。[相同时间比较](alignment/v415_visual_recovery_bound/comparison.json) · [纯 clean atlas](alignment/v416_clean_wrist_static_volume/verified.json) · [直接对齐结果](alignment/v414_saved_scene_alignment/development/paired.json)

## 2026-11-22 两例同物理视觉恢复通过，扩至 24 个背景难例

诊断试跑及独立核验 `7244810`／`7244811` 完成。相同 v184 两个原 520 步背景失败起点，第 64 步恢复腕部、第 64 步恢复两路、第 192 步恢复两路，三个条件分别均 2/2。每个开关点未编辑的动作逐值复现归档，控制仍在原 Plus 物理环境执行。余下 22 案 `7244888`–`7244891` 已实际运行，独立总审核 `7244892` 等待完成。纯 clean 三维场景 atlas 的投影 CPU 夹具已通过，实际拟合 `7244920`。诊断特权画面不进入训练、新策略数据或直接评分。旧 5,000 步仍挂起。[试跑证据](alignment/v415_visual_recovery_bound/verified_pilot.json) · [扩展调度](alignment/v415_visual_recovery_bound/full_submission.tsv) · [三维场景 atlas](alignment/v416_clean_wrist_static_volume/README.md)

## 2026-11-22 完成跨场景同案对照，启动失败轨迹上的视觉恢复诊断

跨场景／同场景 10,750 步保存点各完整核验 140 条实际回合，clean 20/20 与 19/20，Plus 63/120 与 65/120。原生 v184 72/120；跨场景对同场景三胜五负，描述区间 −5.0 至 +1.67 个百分点。两组均未恢复 38 个历史共同失败；28 条独立 clean 轨迹的读出余量差异也很小，区间跨零。保留共同的提前终止保存点，不以此结果声称训练充分。新诊断按 24 条背景难例和 64／192 步固定分支，重现失败路径并提供同物理 clean 画面；H100 `7244810` 已实际获分配，结果与直接 Plus 分数严格分开。没有新增优化器更新，5,000 步仍挂起。[跨场景完整逐案](alignment/v414_saved_scene_alignment/verified_prefix_140_140.json) · [新诊断与锁](alignment/v415_visual_recovery_bound/README.md)

## 2026-11-22 首次闭爪版全量 70/120，旧跨场景权重开始 Plus 同案对照

首次闭爪版 clean 20/20，Plus 70/120。v184 同案 20/20、72/120，开爪后恢复修正的上一版 68/120，纹理路由 73/120。当前光照 35/40、背景 12/40、传感器 23/40。与开爪恢复版相比三胜一负，56 个回合逐动作确认第一次分歧均在首次被屏蔽编辑的重规划之后或同一重规划，其余 84 个完整动作数组一致。已独立读回 6,194 个实际重规划种子。两个已保存的跨／同场景 10,750 点真实 clean 20/20 与 19/20，Plus 已逐案完成部分并继续运行。旧 5,000 步继续挂起，正式留出仍未使用。[完整闭爪对比](alignment/v413_first_close_wrist_atlas/paired_reopening_prefix_140.json) · [跨场景实际 clean](alignment/v414_saved_scene_alignment/verified_prefix_020_020.json) · [跨场景调度](alignment/v414_saved_scene_alignment/development/dispatch.json)

## 2026-11-22 首次闭爪版 clean 20/20，开始固定 Plus

首次闭爪版 `7244401` 已完成 20 个真实 clean，始态、全部已执行动作和种子分别与 v184 和开爪重启版逐案匹配。初版 H100 零动作的渲染差异已保留。六个 Plus 分片 `7244546`–`7244551` 已下发。同场景 10,750 步权重 clean 19/20，跨场景 clean 仍运行。两个权重 CPU 核实各 750 次新增更新覆盖 308 条原始 clean 示范，187 次相同辅助查询。新训练优化器更新为零，5,000 步继续挂起。[首次闭爪实际核验](alignment/v413_first_close_wrist_atlas/verified_prefix_020.json) · [Plus 调度](alignment/v413_first_close_wrist_atlas/development/dispatch.json) · [对齐权重配对](alignment/v414_saved_scene_alignment/development/dispatch.json)

## 2026-11-22 首次闭爪版启动，锁定旧跨场景配对保存点

首次持续闭爪后全回合保持原图，只读已经执行的夹爪命令。4,096 组命令夹具与 40 条归档回读通过，CPU `7244347` 锁定，真实 clean `7244361` 已获 H100。直接评测固定原 20 clean 和 120 Plus，独立 `7244349` 等控制器。跨场景及同场景对齐使用旧两个 10,750 步端点，仅当原清单、相同 750 次 clean 更新和检查点身份吻合后直接比较同案，验收和控制器 `7244382`、`7244383` 已提交。原 5,000 步继续挂起。两套均无新训练或正式留出评分。[首次闭爪](alignment/v413_first_close_wrist_atlas/README.md) · [旧权重配对](alignment/v414_saved_scene_alignment/README.md)

## 2026-11-22 腕部场景分区与夹爪阶段物理核验全部完成

两张 H100 和独立审计 `7244241` 完成原 40 个背景案例的 80 个同状态动作窗，三个归档动作对照全部逐值复现。距原 clean 抓取前 16／32 步，原输入前四步平移 RMS 中位数 0.07096／0.11082，桌面 0.06109／0.07610，其余非目标区域 0.05462／0.07910，完整非目标区域 0.03954／0.05469。地板和墙面几乎不改变动作。物理审计 `7244238` 复现实际 40 回合；阶段版对 v184 的三例背景退化都已双指接触并移动目标，随后仍各有 46、47、44 次改图，唯一背景恢复在接触前已停止改图。像素对照使用仅供诊断的配对 clean 渲染与模拟器分割。新增训练及正式留出评分均为零，5,000 步续训依然挂起。[分区真实动作](alignment/v411_wrist_scene_partition/verified.json) · [阶段实际轨迹及编辑时序](alignment/v412_phase_physical_replay/editing_relative_to_physical_stages.json)

## 2026-11-22 夹爪阶段版 20/20 clean、68/120 Plus，启动腕部场景分区对照

夹爪阶段版所有分片和独立审计 `7243988` 已完成。原生 v184 同案为 20/20、72/120。光照 34/40 对 36/40，背景 11/40 对 13/40，传感器均 23/40。两胜六负，未恢复 38 个历史共同失败。实际 Plus 中 1,519 次重规划执行闭爪期原图回退，1,593 次修改腕部输入。冻结诊断区分准确恢复桌面、地板和墙面、其余非目标区域三种同状态操作。初始两个作业在动作推理前失败，已保留日志、代码和计划。重新运行 `7244187`、`7244188` 保留原案例、视觉权重和指标，尚无分区动作结果。5,000 步继续挂起。[阶段逐案比较](alignment/v410_gripper_phase_atlas/complete_policy_comparison.json) · [物理命令核验](alignment/v410_gripper_phase_atlas/verified_phase.json) · [分区恢复](alignment/v411_wrist_scene_partition/README.md)

## 2026-11-22 局部腕部版完成 71/120，阶段版 clean 20/20

局部版 140 真实回合已逐案核验。Plus 为 71/120，原生 v184 为 72/120，整图门控 66/120，纹理路由 73/120。局部版两胜三负，没有救回 38 个历史共同失败。背景 14/40 对原生 13/40，光照 34/40 对 36/40，传感器各 23/40。2,083 个 Plus 区块实际用了同种子两次视频前向。仅夹爪命令开启阶段版实际 clean 20/20，独立 648 个实际种子检查和 303 个闭爪期回退匹配，六个 Plus 分片已经提交。原 5,000 步保持挂起。[局部版完整比较](alignment/v409_gated_wrist_local_memory/complete_policy_comparison.json) · [阶段版真实 clean](alignment/v410_gripper_phase_atlas/verified_phase_prefix_020.json) · [阶段版调度](alignment/v410_gripper_phase_atlas/development/dispatch.json)

## 2026-11-22 局部版 Plus 已核验 72 案，夹爪阶段版开始真实 clean

局部版在完成的同一 72 个 Plus 中与 v184 同为 44/72，整图门控在这 72 案为 38/72。实际两次条件前向的种子独立匹配，48 案实际触发了局部修正。阶段控制的 `7244004` 已获得 H100 并进入固定 20 clean，原 5,000 步仍挂起。[双种子逐案](alignment/v409_gated_wrist_local_memory/verified_dual_seed_prefix_092.json) · [阶段版调度](alignment/v410_gripper_phase_atlas/development/dispatch.json)

## 2026-11-22 局部腕部记忆已核验 51 个 Plus，提交夹爪命令阶段对照

局部版实际 31/51 对 v184 31/51，一胜一负。独立检查继续按案核验所有实际视频种子。整图门控四条翻负背景轨迹在目标移动后实际触发修正 133 次。只读过去夹爪命令的固定阶段状态在归档动作上会屏蔽其中 88 次，但对新闭环结果不作推断。真实阶段版锁定 `7243986`、直接控制器 `7243987` 和独立核验 `7243988` 已登记，原 5,000 步仍挂起。[局部 Plus 子集](alignment/v409_gated_wrist_local_memory/verified_actual_prefix_071.json) · [阶段规则和调度](alignment/v410_gripper_phase_atlas/README.md)

## 2026-11-22 40 条背景物理轨迹全部复现，四个翻负案例均移动了目标

CPU `7243760`／`7243761` 与独立 `7243762` 完成，40 个真实整图门控 Plus 背景回合的初态、步数、终止均与原评分一致。按目标阶段，相比 v184，无目标接触的失败 12→16，接触但未移动 2 cm 的失败 9→4，已移动仍失败 6→9，成功 13→11。四个由成功转为失败的背景回合均移动了目标，两个救回中一例由接触无移动变成真实移动并成功。局部腕部版六个固定 Plus 分片实际运行中，还无全量新成绩。原 5,000 步保持挂起。[完整物理阶段](alignment/v408_gated_atlas_failure_stages/verified.json)

## 2026-11-22 局部腕部记忆真实 clean 20/20，固定 Plus 已启动

局部背景记忆门控 `7243827` 实际完成 20/20，零图像触发，20 条完整命令和 648 个实际视频种子与 v184 逐值一致。控制器 `7243821` 下发 `7243895`–`7243900`，最后一片在保持原作业号、情景和种子的情况下转到有余量的已验证节点。还无新的 Plus 完整成绩。旧 5,000 步续训继续挂起。[真实 clean 结果](alignment/v409_gated_wrist_local_memory/verified_actual_prefix_020.json) · [Plus 真实调度](alignment/v409_gated_wrist_local_memory/development/dispatch.json)

## 2026-11-22 门控腕部 RGB 直接 Plus 完成，66/120 对 72/120

全部 140 个开发回合已经过独立逐案动作和 6,453 个实际种子的检查。clean 20/20 持平，Plus 66/120 对 v184 72/120；光照 32/40 对 36/40，背景 11/40 对 13/40，传感器均 23/40。三胜九负，未触发的 43 个 Plus 完整命令逐值相同，38 个历史共同失败为零恢复。局部腕部只写入版 `7243827` 已获分配执行固定 20 clean。旧 5,000 步未释放。[完整真实逐案](alignment/v406_texture_activated_wrist_atlas/verified_actual_prefix_140.json) · [触发和成败](alignment/v406_texture_activated_wrist_atlas/trigger_analysis_140.json) · [新的局部闭环](alignment/v409_gated_wrist_local_memory/development/dispatch.json)

## 2026-11-22 腕部局部读入对照验收完成，开始直接对比

两台 H100 和 CPU `7243723` 完成 80 个原同物理状态，原动作和实际触发后的整图动作逐值复现。只写背景被改色腕部格的首四步平移误差中位数在抓取前 16／32 步为 0.06931／0.11014，原生 0.07096／0.11082。各方法任务配对区间跨零。锁定同一 clean 激活阈值和局部背景格读入，实际控制器 `7243821` 在 `7243820` 验收后按 20 clean、120 Plus 固定清单执行；无新增参数更新。[局部记忆完整对照](alignment/v407_wrist_atlas_memory_partition/verified.json) · [直接配方调度](alignment/v409_gated_wrist_local_memory/submission.tsv)

## 2026-11-22 门控腕部图谱 Plus 已核验 83 案，启动写入位置对照

完整 20 clean 同案逐值不变。已验收 83 个 Plus 中，v406 45/83，v184 50/83，两胜七负。56 个发生修正的回合均确实改变动作，未触发的 27 个回合动作和成败逐值相同。末片由满载节点移到同型已验证 H100，原作业号保留。固定 v407 的三种腕部读入正在 H100 `7243721`／`7243722` 运行，相同图像修正下分别迁入整片当前腕部、改色背景格和 DINO 保护格的特征。独立物理重放 v408 只读之后完成的 40 个背景动作轨迹。旧 5,000 步续训未释放。[目前真实分数](alignment/v406_texture_activated_wrist_atlas/verified_actual_prefix_103.json) · [触发分析](alignment/v406_texture_activated_wrist_atlas/trigger_analysis_103.json) · [新腕部记忆对照](alignment/v407_wrist_atlas_memory_partition/README.md) · [物理分段](alignment/v408_gated_atlas_failure_stages/README.md)

## 2026-11-22 只由 clean 校准的腕部触发版真实 clean 20/20

H100 `7243571` 正常结束。20 个真实 clean 全成功且零图像触发，逐条完整动作和 648 个实际视频种子跟 v184 相同。控制器 `7243564` 已按原清单提交固定 Plus 的六片 `7243660`–`7243665`，开发 Plus 新成绩未完成。未更新策略权重，原冻结与发布接口保持，旧 5,000 步作业继续 `JobHeldUser`。[真实 clean 独立核验](alignment/v406_texture_activated_wrist_atlas/verified_actual_prefix_020.json) · [Plus 提交](alignment/v406_texture_activated_wrist_atlas/development/dispatch.json)

## 2026-11-22 只由 clean 校准的腕部触发版开始真实 clean 评分

固定阈值 24,659，原 142 个独立窗在回读中全部恢复原生动作。80 个原背景固定观察中触发 61 次，两抓取前时点任务配对区间均跨零。首次控制器未提供继承评测接口的候选注册常量，零回合；保留源码、计划与日志后只补接口。CPU 锁定 `7243563` 正常结束，提交 `7243571` 已实际获得 H100 执行固定 20 clean。若达固定门槛，控制器 `7243564` 再提交 120 个 Plus，现无新闭环结果。原 5,000 步继续保持挂起。[配对回读](alignment/v406_texture_activated_wrist_atlas/background_action_readback.json) · [真实闭环调度](alignment/v406_texture_activated_wrist_atlas/development/dispatch.json)

## 2026-11-22 目标保护在实际背景像素上通过，无条件修正 clean 退化

原来 40 个暴露背景案例的 80 个同物理观察全部通过独立审计。DINO 保护在 350,852 个注册目标像素中改动零，位置对照改动 248 个。与同状态 clean 相比，两个抓取前时点的动作变化区间跨零。无条件修正于 142 个真实 clean 动作窗把完整／首四步误差升高 +22.8%／+27.4%，未提交任何 rollout，另补录了控制器拒收记录的 plan 字段错误。新门控只从 277 条原始训练示范的 1,353 个窗校准，H100 `7243496` 正常完成，训练最大 23,348 像素，固定阈值 24,659；CPU 锁定和直接控制器续接。旧 5,000 步仍挂起。[背景动作](alignment/v404_dino_protected_atlas/verified.json) · [无条件 clean 结果](alignment/v405_dino_atlas_closedloop/verified.json) · [新门控实际调度](alignment/v406_texture_activated_wrist_atlas/submission.tsv)

## 2026-11-22 冻结 DINOv2 前景保护在独立 clean 上完成

光靠坐标的保护与加 DINOv2 的保护，在隔离 810 帧上分别保留整张腕部图像的 15.6% 和 41.9% 供台面修正，可能触及物体标注格的帧 40→2。读出只用 204 条原始 clean 示范拟合、另 73 条同属训练划分的示范定阈值，冻结 Cosmos 与动作策略。两块 H100 `7243315`／`7243316` 已获分配，在 80 个原物理状态的背景观察实测目标像素与动作。已另锁定单个视觉版本，H100 `7243339` 对 142 个 clean 动作窗实测，随后由 `7243340` 按已有门槛执行 20 clean 及固定 120 Plus 开发闭环。纹理路由最终 Slurm 独立审计 `7242736` 已完成，核实 140 条真实轨迹和 6,101 个实际种子。5,000 步仍挂起。[前景核验](alignment/v403_wrist_foreground_protection/verified.json) · [背景动作对照](alignment/v404_dino_protected_atlas/submission.tsv) · [新策略真实调度](alignment/v405_dino_atlas_closedloop/submission.tsv) · [旧路由终审](alignment/v398_texture_rank_routing/verified_direct.json)

## 2026-11-22 纹理路由完成 140 个真实闭环

六片 Plus 和控制器完成，20 clean／120 Plus 独立复算为 20/20 与 73/120。v184 同案 20/20 与 72/120。光照 36/40 和传感器 23/40 持平，背景由 13/40 到 14/40。一胜零负，38 个历史共同失败中没有恢复。两份已有权重逐案复现了 140 条完整执行动作，核验 6,101 个实际重规划视频种子。5,000 步续训 `7238640` 保持挂起，未新增优化器更新。成绩是已暴露开发子集。[完整真实闭环证据](alignment/v398_texture_rank_routing/verified_actual_prefix_140.json)

## 2026-11-22 扩大背景覆盖的逐帧尺度未通过遮挡检查

第一次 H100 `7243089` 在冻结模型转入 CUDA 时失败，零测量。已保留日志，恢复 `7243116` 按同一代码、权重与 810 个已锁定原始 clean 帧正常完成。独立复算固定尺度的整图通过面积中位数为 0.98%，候选越过标注网格 322/810；逐帧尺度为 50.25% 与 713/810。以上为 14×14 前景网格的保守误修改检查。两条都未接入策略。纹理路由两个剩余 Plus 分片继续，原 5,000 步仍挂起。[同协议恢复与实际结果](alignment/v402_wrist_surface_consensus/verified.json)

## 2026-11-22 原始腕部台面图谱完成，逐帧遮挡对照提交

CPU `7243033` 用 276 条原始 clean 示范完成腕部台面图谱。同一 246 个隔离帧覆盖中位数 9.5%→64.7%，25,436 个已确认台面网格中心的逐帧颜色 MAE 中位数 2.81/255。投影与物体所在网格重叠 103→238 帧。逐帧深度校准的真实 H100 固定对照 `7243089` 已提交，按原始 810 个带标注 clean 帧复核误修改与可用覆盖。纹理路由实际已核验 84 个 Plus，60/84 对 59/84，新增一例背景成功，无丢失。最后两片使用保留的作业号并已获实际节点，5,000 步续训仍挂起。[图谱结果](alignment/v401_wrist_surface_atlas/verified.json) · [逐帧深度对照](alignment/v402_wrist_surface_consensus/README.md) · [实际 Plus 子集](alignment/v398_texture_rank_routing/verified_actual_prefix_104.json)

## 2026-11-22 DA3 冻结验证完成，腕部原图图谱进入 CPU 检查

冻结深度作业 `7242975` 和独立审计 `7242976` 正常结束。只从 20 条原始 clean 训练示范拟合尺度 0.81635，246 个物理验证窗的深度 MAE 中位数 9.63→8.28 cm。固定深度门在 810 个标注窗使重叠帧 374→92，同时只保留 16.0% 的原背景区域，因此没有进入策略。腕部实拍台面图谱 `7243033` 用 276 条原始 clean 示范的 1,134 个已配准帧，测量覆盖和颜色误差，零策略训练。真实纹理路由 69 个配对 Plus 为 49/69 对 48/69，一胜零负。两个未开始的分片因原指定节点满载改到已验证同型 H100，保留原作业号与评测锁。[深度结果](alignment/v400_rgb_occlusion_guard/verified.json) · [腕部图谱](alignment/v401_wrist_surface_atlas/README.md) · [Plus 实际逐案](alignment/v398_texture_rank_routing/verified_actual_prefix_089.json) · [Slurm 节点调整](alignment/v398_texture_rank_routing/pending_node_relocation_20261122.txt)

## 2026-11-22 纹理路由实测救回一个背景案，冻结深度检查提交

纹理路由已有 10 个可独立核验的真实 Plus，候选 8/10、同案 v184 7/10。`plus_t05_c1_v0_i07` 由败转胜，加载预定 v119 并逐值复现原归档完整执行动作。对十案核验 371 个实际视频种子，未见退化，整套 Plus 仍在运行。DA3 冻结检查读取当前腕部 RGB，桌面几何来自实际本体位姿。预锁从 20 条原始 clean 训练示范拟合单一尺度，另使用 246 个隔离米制深度窗和 810 个独立标注窗。CPU 测试已通过，锁定 `7242974`、H100 `7242975` 及 CPU 审计 `7242976` 已提交，无新优化器更新。[十案真实配对](alignment/v398_texture_rank_routing/verified_actual_prefix_030.json) · [RGB 深度范围与作业](alignment/v400_rgb_occlusion_guard/README.md)

## 2026-11-22 纹理路由通过真实 clean 门槛

真实闭环 `7242855` 完成 20/20，20 条完整动作轨迹与 v184 逐值相同，648 个实际逐块视频种子核验通过。控制器 `7242735` 已提交固定 120 个 Plus 开发案例的六个分片 `7242932`–`7242937`。最终独立验收 `7242736` 仍依赖控制器完成。历史两权重的事后成功并集为 76/120，四个额外成功都来自背景，冻结纹理路由只选中其中一个。以上并集和 73/120 回读均与新增真实 Plus 成绩区分。原 5,000 步续训保持挂起。[实际 clean 逐案](alignment/v398_texture_rank_routing/verified_clean20.json) · [路由调度](alignment/v398_texture_rank_routing/development/dispatch.json) · [历史互补性](alignment/v398_texture_rank_routing/fixed_pair_diversity.json)

## 2026-11-22 背景像素配对完成，纹理路由进入真实 clean 闭环

背景像素实验两片 H100 和独立 CPU 全部通过。固定 40 个背景案例共 80 个抓取前同物理状态，恢复腕部目标之外的画面将首四步平移误差中位数从 0.07096／0.11082 降到 0.03954／0.05469。在 24 个历史共同失败中分别改善 20／23 个。目标轮廓单独恢复的实际改色很少，证据不能用于推断同等力度的目标与周围图像作用。相配 clean 像素只用于诊断。CPU 腕部桌面重投影检查实测独立 clean 810 个标注窗有 374 个与目标或容器格重叠，按协议未对相机应用。纹理路由已用真实 H100 核验两个权重、IPC 与 142 个 clean 验证窗，实际 20 个 clean 闭环由 `7242855` 执行。历史路由回读为 73/120 对 72/120，直接 Plus 结果仍待。原 5,000 步续训保持挂起，无新增优化器更新。[背景对照](alignment/v397_target_context_rgb/verified.json) · [几何检查](alignment/v399_wrist_plane_support/verified.json) · [真实路由调度](alignment/v398_texture_rank_routing/development/dispatch.json)

## 2026-11-22 复算 32-token 首个实际执行动作块

按原评测锁核对 88 份源码文件和六组 120 条存量 clean 轨迹。同一个无对齐 20k checkpoint，视觉读入切回原生 784 后，clean 由 5/20 恢复至 20/20。与同权重 784 相比，32 路首条平移、旋转命令的 RMS 差分别为历史 warm 参照的约 2.5、3.6 倍（跨案例中位数），首八步夹爪命令一致。首段平移差异在 32 路成功和失败案例中都出现，不能单独定位哪个动作导致超时。Slurm 已确认 5,000 步续训 `7238640` 仍为 `JobHeldUser`，本次仅 CPU 复算，无新增训练或评测。[接口与训练排查](alignment/clean_interface_diagnosis_20261118/clean_32_token_review_20261122.md) · [逐案首块动作数据](alignment/clean_interface_diagnosis_20261118/first_block_outcome_readback_20261122.json)

## 2026-11-22 开始背景目标像素对照和 clean 纹理路由校准

固定历史 40 个背景案例，在抓取前 16／32 步比较腕部真目标像素、等量邻域背景、完整背景与整个相机的作用。CPU 7242599 与两个 H100 7242600／7242601 已提交，沿用已归档物理状态与两路真实原动作。此处的匹配 clean 图像只有机制作用，不参与训练或正式评测。另一个纹理路由选择冻结 v184 或现有 v119，规则只从原 308 条 clean 示范校准。CPU 7242652 已运行，配对归档回读 7242653 等待数据。旧 5,000 步实验继续挂起。[目标像素对照](alignment/v397_target_context_rgb/README.md) · [clean 路由](alignment/v398_texture_rank_routing/README.md)

## 2026-11-22 两种未来噪声配对完成全部 Plus，未超过 v184

正负配对和独立双采样均完成 20/20 clean，固定 120 个 Plus 分别为 67/120 和 70/120，v184 同案为 72/120。各自新增／丢失 4／9 与 6／8 个成功。独立双采样传感器 24/40 对 23/40，背景 10/40 对 13/40。CPU 7242195 与完整汇总 7242431 均正常结束，独立核验两套 140 条轨迹及 12,514 个实际逐块视频种子。连同三种相机修正版，仍未恢复历史 38 个共同失败。原 5,000 步续训保持挂起，无新增优化器更新或正式留出读取。[完整同案](alignment/v394_future_noise_symmetry/paired_full_development_7242431.json) · [共同失败覆盖](alignment/reports/native784_coverage_after_camera_and_noise_20261122.json)

## 2026-11-22 结构门控与直接三帧中位数的动作验证完成

两块带匹配状态的 H100 与独立 CPU 7242358 均结束，逐值复现 40 个传感器案例的 160 个原受扰动作及同状态误差。直接三帧中位数的平移误差变化为 −1.99%，结构门控为 +2.01%，两区间均跨零。对应的独立 clean 首四步动作 MAE 为 +31.46% 和 +2.04%，所有 142 个原生参考误差逐值吻合。结构门控在 14 个雾案例中的平移误差也增加。该两组滤波仅用于诊断，未新增训练或闭环计分。同时两种未来噪声配对已核验同案 Plus 共 105 条，v184 67/105，正负配对 62/105，独立双采样 64/105。最后两片在跑，自动全量合并仍待实际完成。[同状态动作](alignment/v396_structural_sensor_history/paired_sensor_actions_20261122.json) · [独立 clean](alignment/v396_structural_sensor_history/clean_action_independent_20261122.json) · [105 个真实 Plus 案](alignment/v394_future_noise_symmetry/paired_development_20261122T181505Z.json)

## 2026-11-22 双采样已验收 78 个共同 Plus 案，结构门控开始真实动作测量

真实同案 Plus 当前为 v184 51/78、正负配对 46/78、独立双采样 48/78，覆盖的 20 个历史共同失败均未恢复。最后两个待评分分片已经获得 H100。CPU 7242431 等完整种子核验后统一合并。结构传感器门控对原始 clean 验证的 71 条示范、142 窗像素检测已完成，当前像素 RMSE 中位 1.652 对直接三帧中位的 9.856。两个 20 案同状态诊断以及 142 窗冻结 clean 动作比较均已启动。原 5,000 步训练保持挂起，新增步骤为零。[当前真实对照](alignment/v394_future_noise_symmetry/paired_development_20261122T180607Z.json) · [结构门控进度](alignment/v396_structural_sensor_history/README.md)

## 2026-11-22 双采样 Plus 已真实计分，结构门控传感器诊断已提交

两种未来噪声配对的固定 Plus 已产生实际 rollout，控制器 7242195 按各自 clean 门槛接续 12 个分片。新增结构门控用归一化的局部方向梯度判定运动，对照为当前画面及直接三帧中位数。冻结相同 40 个传感器案例、160 个已归档时点，要求原保存的像素与原始受扰动作都逐值复现。CPU 数值试验已通过，锁定 7242355、H100 7242356／7242357 和独立审核 7242358 已提交。该诊断不计分且不更新权重。原五千步续训仍挂起。[噪声配对实际作业](alignment/v394_future_noise_symmetry/development/dispatch.json) · [结构门控与提交](alignment/v396_structural_sensor_history/README.md)

## 2026-11-22 两种未来噪声配对真实 clean 均为 20/20，固定 Plus 已提交

H100 7242161、7242162 正常结束。正负配对、独立双采样和 v184 同案各为 20/20。独立实际视频种子分别核验 654、651 个。逐次完整策略中位耗时为 0.4531、0.4538 秒，归档原生为 0.2572 秒，分属不同 H100 分配。逐组独立通过 clean 门槛后，CPU 7242195 已提交固定开发评测的 12 个 GPU 分片 7242297–7242308，目前都在排队且没有 Plus 计分。旧 5,000 步续训 7238640 仍挂起，新增优化器更新为零。[真实 clean 准入](alignment/v394_future_noise_symmetry/clean_gate_per_arm.json) · [实际 Plus 调度](alignment/v394_future_noise_symmetry/development/dispatch.json)

## 2026-11-22 传感器时间门控未降低同状态动作误差

H100 7242169 正常完成，在全部 40 个传感器案例的 160 个实际规划点逐值复现原受扰动作。时间门控改变 145 个外置图像及 143 个动作块。相对于同一步原始未扰动图像产生的动作，首四步平移和旋转误差变化为 +0.28% 和 +0.20%，任务重采样区间均跨零。两个条件均无夹爪差异。本门控没有新闭环计分或模型更新，三帧直接中位数的效果仍限图像层。[同状态配对复算](alignment/v395_causal_sensor_history/action_paired_verified_20261122.json)

## 2026-11-22 相机修正版完整评测结束，传感器同状态图像已验收

修复后定向、静态、几何分别为 Plus 65/120、66/120、68/120，v184 同案为 72/120，四组 clean 均 20/20。修正版背景 11、11、13／40，v184 为 13/40。三个候选均未救回历史 38 个共同失败。三个独立审计和汇总 7242065 均完成，核验 420 条候选轨迹及 18,901 个实际逐块视频种子。旧版与修正版 280 个首动作块逐值一致，完整轨迹动作均改变。传感器因果重放的四个分片和 CPU 7242148 已完成 40 个精确起点及 160 个配对图像。纯三帧中位数降低运动模糊与雾的图像误差，但当前门控条件几乎抵消变化。H100 7242169 已启动，在同场景检查这些改动是否到达动作。无新增优化器更新，正式留出未动。[相机完整](alignment/v393_camera_seed_contract/verified_full_development_7242065.json) · [种子前后配对](alignment/v393_camera_seed_contract/seed_correction_old_vs_new_20261122.json) · [传感器重放](alignment/v395_causal_sensor_history/verified.json)

## 2026-11-22 对称未来噪声通过真实 clean 离线验证，传感器因果重放开始

冻结 H100 7242002 与 CPU 7242003 均完成。真实原生动作逐值复现，原观察 latent 保留，两种双采样均通过 IPC。142 窗、71 条独立示范的首四步连续动作 MAE 相对原生下降 1.70%／0.68%。两种等开销配方的差区间仍跨零。真实 clean 7242161 和 7242162 已启动。旧通用调度器只验证第一组 clean 准入，已在任何 Plus 下发前停止，两个 GPU 原样执行。新 CPU 7242195 逐组独立审核实际视频种子和至少 19/20，再分别接续 Plus。无新增更新。[离线误差与实测](alignment/v394_future_noise_symmetry/README.md) · [各自准入调度](alignment/v394_future_noise_symmetry/per_arm_submission.tsv)

新的传感器方向仅重放已有指令前 32 步。固定全部 40 个 Plus 传感器案例，在同一个模拟器观测中收集 wrapper 处理前后两路图像，以当前与过去两帧对比误差和动作。首个 10 案片 7242143 已全部严格复现开局并完成 40 个图像配对，三片继续。冻结动作测试 7242169 等全部独立核验。过程无策略训练或新计分回合。[实际重放](alignment/v395_causal_sensor_history/README.md)

## 2026-11-22 修正版 Plus 的 97 个共同案例已独立核验

共同 97 个 Plus 案例中，原生 v184 为 66/97，定向、静态、几何为 60/97、61/97、62/97。三组相对原生分别改善／退化 3／9、3／8、2／6 案。即使其余 23 案全部成功，各组总成功上界也为 83、84、85／120，三组 clean 均为 20/20。全部 Plus 完成后，CPU 7242065 等待三个逐案审计再统一出表。本轮未动原 32-token 权重或续训，新增 H100 7242002 只做冻结验证且仍等 Slurm 优先级。[共同子集和上界](alignment/v393_camera_seed_contract/paired_partial_20261122T172050Z.json) · [完整结果合并作业](alignment/v393_camera_seed_contract/final_compare_submission.tsv)

## 2026-11-22 修正种子后三组 clean 均为 20/20，冻结噪声配对已锁定

三种相机注意力修正配方均已完成 20 个固定 clean 案，均为 20/20，原生同案为 20/20。三个评分作业正常退出，实际传给视频生成器的逐块种子通过独立核验。三组原清单的 120 Plus 均已提交，最终分数仍待。新增冻结候选只对同一观察构造两条未来噪声表示，在同一动作去噪轨迹逐步平均速度。正负噪声和等开销独立抽样为配对对照。CPU fixture 与锁定作业 7242001 已完成，H100 7242002 及独立审计已提交。没有新增训练，原 5,000 步仍挂起。[定向核验](alignment/v393_camera_seed_contract/external_to_current_wrist/readback_20261122T170806Z.json) · [静态核验](alignment/v393_camera_seed_contract/static_external_keys/readback_20261122T170806Z.json) · [几何核验](alignment/v393_camera_seed_contract/calibrated_video_links/readback_20261122T170806Z.json) · [冻结候选](alignment/v394_future_noise_symmetry/README.md)

## 2026-11-22 复核 32-token 推理源码和首段动作方向

同一无对齐 20k checkpoint 恢复原生 784 后，20 个固定 clean 案由 5/20 到 20/20。复核 88 份锁定源码文件哈希，学习 32 与恢复 784 共用实际递增的重规划种子路径。重新读取六组 120 条已执行动作，首段平移方向相对同权重 784 的余弦中位数为 0.771，历史 warm 784 相对同一参照为 0.991。逐案拟合幅度后，学习 32 平移命令仍保留中位 73.7% 的平方差。首段夹爪命令一致。待启动 5,000 步训练 7238640 保持挂起，本次零新增优化器更新、GPU 作业和 rollout。[完整对照](alignment/clean_interface_diagnosis_20261118/clean_32_token_review_20261122.md) · [新复算原始指标](alignment/clean_interface_diagnosis_20261118/action_direction_readback_20261122.csv)

## 2026-11-22 三个修正配方均完成首批真实 clean，已验收 193 个实际视频种子

定向、静态和几何三个新分片均已各完成并独立验收 2/2 个真实 clean，分别核验 64、64、65 个实际视频种子与原生规则及执行命令。其余 clean 正在评分。旧静态完整 66/120 为固定视频噪声的历史结果；待同协议复测。新几何已完成 48 个抓取前配对和包含视频编码的同机计时。零新增训练，旧 5000 步仍挂起。[修复与真实作业](alignment/v393_camera_seed_contract/README.md) · [几何阶段审计](alignment/v392_geometry_video_links/GPU_7241736/paired_probe_verified.json)

## 2026-11-22 真实 IPC 更正通过，三个相机注意力原配方重测

首批更正作业在 IPC 零动作时递归退出，已归档源码和失败回执。恢复使用固定计时基类引用，真实 H100 `7241791` 逐值核验实际视频种子递增、IPC 物理动作和所有三种干预的手动对照。三个恢复 clean `7241821`–`7241823` 已启动。几何 48 个抓取前同状态诊断已完成，正确对应在两个阶段都仅 11/24 优于等权重错位控制。无新增训练。[真实 IPC](alignment/v393_camera_seed_contract/GPU_7241791/seed_verified.json) · [几何阶段独立核验](alignment/v392_geometry_video_links/GPU_7241736/paired_probe_verified.json) · [恢复调度](alignment/v393_camera_seed_contract/ipc_recovery_submission.tsv)

## 2026-11-22 真实复现并更正相机注意力闭环的视频种子协议

旧 v390/v391 的视频前向实际固定回合首种子，历史日志记录的是计划值。旧结果 60/120 和 66/120 原样保留，不能单独归因于注意力干预。H100 7241739 真实复现旧视频种子 [7,7,7,7]，后三个动作块与原生不同；更正后真实 [7,8,9,10]，重置及八个关闭干预动作逐值匹配原生，十二个有干预动作逐值匹配直接参考。v392 旧控制器评分前保持挂起。三组修正版 `7241748`、`7241753`、`7241754` 已提交真实 clean 首片，Plus 按原准入继续。不新增训练，5000 步仍挂起。[缺陷与更正](alignment/v393_camera_seed_contract/README.md) · [真实 H100 结果](alignment/v393_camera_seed_contract/GPU_7241739/seed_verified.json)

## 2026-11-22 原始 clean 双相机几何对应通过，静态键已有 35 个 Plus 回合

几何连边新分支 v392 用原始 clean 台面、相机和当前机械臂姿态生成双视角位置约束。CPU 7241681 在 24 条隔离 clean 示范的 47 窗全部覆盖标注真配对，错位 0/47；H100 7241682 已运行 142 窗冻结动作验证。静态键已核验 35 个实际 Plus 为 21/35 对同案原生 22/35。静态键 Plus 第 4 分片首次渲染不匹配，零动作时自动恢复为 7241674，评测配置未变。五千步续训继续挂起。[几何实验](alignment/v392_geometry_video_links/README.md) · [静态键前缀](alignment/v391_static_key_attention/rollout_snapshot_20261122T163627Z.json) · [当前实际调度](alignment/v391_static_key_attention/development/dispatch.json)

## 2026-11-22 静态键真实 clean 20/20，固定 Plus 已提交

静态键恢复作业 `7241633` 完成 clean 20/20，原生同案 20/20，20 条首段和完整动作均逐案验收有变化。真实 Plus 分片 `7241658`–`7241663` 已提交。48 个同状态背景动作诊断 `7241627` 完成，24 案／阶段的静态键首次／二次抓取前平移 RMS 中位 0.06808／0.07917，原生 0.06726／0.07890，未显示一致降低。定向注意力完整为 60/120，参照原生 72/120。无新增策略训练。[静态键真实 clean](alignment/v391_static_key_attention/verified_clean20_20261122.json) · [实际 Plus 作业](alignment/v391_static_key_attention/development/dispatch.json) · [阶段诊断](alignment/v391_static_key_attention/GPU_7241627/completed_background_probe.json)

## 2026-11-22 定向注意力完整 Plus 60/120，静态键真实 clean 与阶段诊断运行

v390 完整 140 案评分和独立动作核验均通过。clean 与原生同为 20/20，Plus 60/120 对同案原生 72/120，两胜十四负。光照 29/40 对 36/40，背景 11/40 对 13/40，传感器 20/40 对 23/40。五条已完成相机干预均没有恢复历史共同失败 38 案。v391 的 80% 静态键设置离线动作误差 +0.046%／+0.290%。首次 clean 双视角渲染起点不匹配时零动作退出，自动恢复 `7241633` 已实际计分。固定同状态阶段诊断 `7241627` 已实际渲染。原五千步续训仍挂起。[定向完整结果](alignment/v390_directional_camera_attention/closedloop_audit_7241540.json) · [五条相机方法](alignment/v391_static_key_attention/camera_interventions_complete_20261122.json) · [静态键报告](alignment/v391_static_key_attention/README.md)

## 2026-11-22 静态背景键定向抑制开始 H100，v390 已复核 30 个 Plus

v390 30 个已经结束的固定 Plus 是候选 17/30、同案原生 21/30，四负零胜。此为在途子集。静态键方案 CPU `7241582` 已通过，十任务在外部各识别 20–57 个原始 clean 静态 key，初始 H100 `7241583` 已获分配，无策略新增更新。计划复用 48 个固定抓取前物理状态对照两条注意力策略。原五千步仍挂起。[v390 实际进度](alignment/v390_directional_camera_attention/rollout_snapshot_20261122T161317Z.json) · [新试验](alignment/v391_static_key_attention/README.md)

## 2026-11-22 方向注意力真实 clean 20/20，固定 Plus 已提交

恢复控制器的真实 clean `7241504` 正常完成，候选和原生均 20/20。与原生同起点的 20 个首段动作和 20 条完整执行动作数组都改变，全部指令经哈希独立校验。六个固定 Plus 分片 `7241559`–`7241564` 已提交，正式留出仍保留。五千步续训保持挂起。真实色偏与原生完整比较仍为 69/120 对 72/120。[定向注意力闭环 clean](alignment/v390_directional_camera_attention/verified_clean20_20261122.json) · [实际 Plus 作业](alignment/v390_directional_camera_attention/development/dispatch.json)

## 2026-11-22 色偏完整 Plus 69/120，方向注意力已验收机制与首批真实 clean

色偏 clean 20/20，Plus 69/120 对同案原生 72/120（一胜四负）。光照 35/40 对 36/40、背景 10/40 对 13/40、传感器 24/40 对 23/40，历史共同失败 0/38。方向注意力 50% 设置同状态传感器机制已全完成，腕部当前 20/20 对减小扰动差异，首四步平移差异中位数降 6.34%。真实 clean 作业已独立验收 11/11，物理初态、配方、种子、执行动作哈希逐项匹配；其余 clean 在跑，Plus 尚未提交。新增策略训练为零。[四色校正对比](alignment/v389_clean_color_cast/four_filters_complete_20261122.json) · [定向注意力机制](alignment/v390_directional_camera_attention/sensor_independent_audit_20261122.json) · [已核验真实 clean](alignment/v390_directional_camera_attention/rollout_snapshot_20261122T160313Z.json)

## 2026-11-22 定向相机注意力通过冻结 clean 验证，真实闭环提交

H100 `7241452` 和独立 CPU `7241453` 均完成。真实动作对照 142 窗逐窗复现原生。预锁定选择 50% 外部到当前腕部边降权，完整动作误差 +0.648%、前四步 +0.806%，142 个窗实际动作改变。首次闭环控制器在读路径类型时停止，零评分；已保留并修复，`7241501` 提交固定 clean `7241504`。锁定 20 对同状态传感器机制 `7241495` 已运行。色偏分支的已验收 67 个 Plus 为 40/67，对同案原生 42/67。训练继续挂起。[定向注意力](alignment/v390_directional_camera_attention/README.md) · [真实闭环提交](alignment/v390_directional_camera_attention/development/dispatch.json) · [色偏部分结果](alignment/v389_clean_color_cast/activation_snapshot_20261122T155437Z.json)

## 2026-11-22 色偏 clean 20/20，背景阶段验收完成，定向注意力开始冻结验证

色偏真实 clean `7241397` 全部成功，20 条完整实际动作与原生逐值相等，零像素触发。六个 Plus 分片 `7241437`–`7241442` 均实际分配。40 个背景重放独立通过，原生 27 个失败中 21 个未移动任何目标 2 cm；多尺度和锐度分别失去的 5 个和 3 个原生成功例都至少已抓住并移动一个目标。新分支只降权两层 Cosmos 自注意力里外部位置到当前腕部位置的连接，实际 H100 `7241452` 已分配先验证固定 142 个 clean 窗。没有新增策略更新，续训作业继续挂起。[色偏真实 clean](alignment/v389_clean_color_cast/verified_clean20_20261122.json) · [物理阶段](alignment/v389_clean_color_cast/background_replay/verified.json) · [新试验](alignment/v390_directional_camera_attention/README.md)

## 2026-11-22 三种冻结图像校正均完成固定开发评测

原生、盲式降噪、多尺度亮度、锐度恢复的 clean 都是 20/20，Plus 分别为 72/120、72/120、64/120、66/120。三种校正均未恢复原有 38 个历史共同失败案例。多尺度和锐度已评分动作、原生逐案和像素触发均独立配对。色偏分支的 142 个隔离 clean 窗全部保留原图及实际动作，干净闭环 `7241397` 已实际分配。40 个背景案例的物理重放 `7241331`–`7241333` 已解除闭环依赖。5,000 步续训仍挂起。[三方法比较](alignment/v389_clean_color_cast/three_filters_complete_20261122.json) · [像素与成败](alignment/v389_clean_color_cast/pixels_and_control_complete_20261122.json) · [色偏开发调度](alignment/v389_clean_color_cast/development/dispatch.json)

## 2026-11-22 多尺度亮度校正完整 Plus 64/120，色偏分支完成 clean 校准

同一固定开发清单，原生 v184 与多尺度版 clean 均 20/20；Plus 原生 72/120、多尺度 64/120（两胜十负）。背景 13/40 对 8/40，光照同为 36/40，传感器 23/40 对 20/40。27 个多尺度首帧背景像素更接近同物理状态 clean，仍有三个案例退化。锐度恢复 clean 20/20，已验收 93 个 Plus 为 54/93，对同案原生 58/93，六个分片已实际分配。新增色偏分支用 308 条原始 clean 训练示范结束校准，冻结动作验证已分配。锁定色偏校正对 26/40 个归档背景起点减少色度误差，闭环分数待测。完整背景物理重放已登记，5,000 步续训仍挂起。[多尺度逐案](alignment/v387_multiscale_luminance/complete_activation_20261122.json) · [锐度恢复在途验收](alignment/v388_clean_edge_restoration/activation_snapshot_20261122T153123Z.json) · [色偏与重放](alignment/v389_clean_color_cast/README.md)

## 2026-11-22 多尺度亮度校正真实 clean 20/20，Plus 开始分配

多尺度校正真实 clean `7241162` 正常结束，20/20 对同案原生 20/20，20 个首动作块逐值一致，所有轨迹后续实际触发校正和动作变化。Plus `7241251`–`7241256` 已提交。锐度恢复冻结 H100 和 CPU 验收通过，真实 clean `7241239` 已计分；其固定扰动起点中传感器 40/40、背景 33/40 实际改图，尚无完整闭环结论。所有校准只用原始 clean，续训仍挂起。 [多尺度真实 clean](alignment/v387_multiscale_luminance/verified_clean20_20261122.json) · [锐度恢复固定诊断](alignment/v388_clean_edge_restoration/initial_diagnostic.json)

## 2026-11-22 第一版降噪完成全部 Plus，另外两种分支开始验收

第一版降噪与冻结原生同案 clean 20/20，Plus 72/120；光照 36/40、背景 13/40、传感器 23/40 分项均相同。16 条 Plus 轨迹实际修正，同一传感器设置一胜一负，38 个历史共同失败无恢复。多尺度亮度校正 H100 验证完成，真实 clean `7241162` 进行。盲式锐度恢复 `7241165` 完成 308 条原始 clean 示范校准，冻结 H100 `7241166` 正常运行。固定诊断发现模糊模型可解释传感器像素差异中位数约 54%，用作独立锐度恢复对照的依据。5,000 步续训保持挂起。[第一版完整](alignment/v386_clean_sensor_calibration/complete_activation_20261122.json) · [多尺度方法](alignment/v387_multiscale_luminance/README.md) · [锐度恢复](alignment/v388_clean_edge_restoration/README.md)

## 2026-11-22 多尺度亮度校正完成原始 clean 校准

新分支扩展到四个空间频带，只收缩外部图像三个通道共同的异常细节，逐像素保持颜色差。实际原始 clean 校准 `7241107` 覆盖 308 条示范／1,232 窗，冻结动作验证、固定像素诊断和直接评测均已排定。第一版降噪已独立复算 27 个真实 Plus，17/27 对原生同案 17/27，4 条轨迹触发。第 4 分片 `7241083` 尚未执行时从满载节点移至同协议合格节点，现已运行，清单未变。未新增策略优化，5,000 步保持挂起。[新方法](alignment/v387_multiscale_luminance/README.md) · [首批真实配对](alignment/v386_clean_sensor_calibration/activation_snapshot_20261122T145931Z.json)

## 2026-11-22 输入噪声校正完成 20/20 clean，Plus 开始分配

新降噪只用 308 条原始 clean 示范估计上限。142 个留出窗无实际修改，固定真实 clean 20/20。20 个首动作块逐值与原生一致，19 条完整动作序列一致，另一条在中途修正 27 个像素并成功。6 个固定 Plus 分片 `7241080`–`7241085` 已提交，初始已分配三个。历史 40 个传感器扰动起点只触发 6 个，主要像素变化不集中在本方法测量的最细尺度，不据此改已锁定方法。5,000 步保持挂起。[真实 clean 逐案](alignment/v386_clean_sensor_calibration/clean_snapshot_20261122T145245Z.json) · [实际 Plus 调度](alignment/v386_clean_sensor_calibration/development/dispatch.json)

## 2026-11-22 联合子空间的 240 个 Plus 真实回合全部完成

固定开发子集上原生 v184／动作敏感／等秩方差组为 clean 20/20、19/20、20/20，Plus 72/120、67/120、69/120。动作敏感相对原生三胜八负，方差三胜六负。两组均未恢复 38 个历史共同失败例。20 clean/120 Plus 每组与相同固定顺序及真实动作哈希交叉验收。新传感器降噪在 142 个独立 clean 窗逐值保持输入及动作，真实 clean `7241039` 已完成首批回合。5,000 步续训仍挂起。[联合子空间完整结果](alignment/v385_action_memory_subspace/complete_comparison_20261122.json) · [难例对照](alignment/v385_action_memory_subspace/common_failures_20261122.json) · [新降噪验证](alignment/v386_clean_sensor_calibration/independent_clean_20261122.json)

## 2026-11-22 原始 clean 传感器校准已开始，联合子空间继续评分

新分支在外部相机编码前识别连续噪声和孤立异常，触发上限只用 308 条原始 clean 示范估计与校准，未触发时原图直接进入原生 v184。CPU `7240993` 校准已运行，固定 clean 验证、独立审核、固定起点反馈和真实闭环控制器按依赖排定。联合子空间两个 Plus 分支仍按固定清单执行。策略新增优化更新为零，5,000 步续训保持挂起。[方法与实际作业](alignment/v386_clean_sensor_calibration/README.md)

## 2026-11-22 联合子空间两组 clean 完成，Plus 开始计分

动作敏感组实际 clean 19/20，等秩方差与原生 v184 均 20/20。唯一退化的开炉放摩卡壶案在索引 16 首次动作分歧并在 520 步超时，CPU `7240962` 重放既有命令定位阶段。两组均通过真实 clean 条件，12 个固定 Plus 分片 `7240928`–`7240939` 已排定。48 个同状态背景读出未显示动作敏感版改善，FP32 等量干预在 BF16 实际改动上未匹配，保留限制。5,000 步续训仍挂起。[真实 clean 逐案](alignment/v385_action_memory_subspace/verified_clean20_both_20261122.json) · [背景同状态结果](alignment/v385_action_memory_subspace/independent_stage_20261122.json)

真实物理回放 `7240962` 正常完成。三组均打开炉灶并稳定双指接触摩卡壶。原生和方差完成放置，摩卡壶最大位移 24.45 cm。动作敏感组最大位移 6.07 cm，未满足放置谓词，定位到抓持后。[真实失败阶段](alignment/v385_action_memory_subspace/CPU_7240962_clean_failure/completed.json)

## 2026-11-22 联合动作和方差对照完成离线验收，真实 clean 已启动

冻结 H100 `7240824` 与独立 CPU `7240825` 完成，308 条原始 clean 示范／1,232 窗，两个方向基资产共 411 MB。动作敏感组和方差组的 142 窗前四步 MAE 相对原生增加 0.072% 和 0.012%，满足原离线参照。两个 16 维基几乎正交，动作敏感方向能量 83.34% 落在后四处动作读取，对照 50.00%。真实 clean 首片 `7240882`／`7240883` 已分配，按同一 20 clean／120 Plus，另有 `7240829` 在同状态背景上诊断。策略新增优化更新为零，5,000 步续训挂起。[离线结果](alignment/v385_action_memory_subspace/independent_clean_20261122.json) · [基底比较](alignment/v385_action_memory_subspace/independent_axes.json)

## 2026-11-22 联合动作敏感子空间启动 clean 拟合

新增 16 维跨相机与八个原生读取位置的联合子空间，直接从冻结原生四步采样的 clean 平移误差输入梯度估计。对照用同样的 clean 窗口和秩，只取自然视觉方差方向。H100 `7240824` 已开始，两组各自的真实 clean→Plus 控制器 `7240831`／`7240832` 和固定抓取前物理配对 `7240829` 等独立拟合审核。当前无新闭环成绩，5,000 步续训继续挂起。[方法与作业](alignment/v385_action_memory_subspace/README.md)

## 2026-11-22 局部细节校正未通过背景动作验收

H100 `7240661` 和独立 CPU `7240662` 正常完成，固定 48 个同状态抓取前配对。局部细节加入已匹配的低／中频校正后，第一次和第二次抓取前的任务等权动作偏差增加 0.38%／0.19%，尽管每阶段 24 案均实际触发。即使恢复诊断可见的全细节，保留估计的低／中频时依然远高于完整当前槽恢复。控制器 `7240663` 记录直接闭环未运行。原生 v184 的固定开发子集仍为 clean 20/20、Plus 72/120，续训仍挂起。[独立复算](alignment/v384_patch_detail_alignment/independent_stage_20261122.json) · [直接评测状态](alignment/v384_patch_detail_alignment/development/not_run.json)

## 2026-11-22 局部细节校正完成独立 clean 验证

修正版 H100 `7240659` 和独立 CPU `7240660` 已正常完成。原始 clean 拟合 308 条示范／1,232 窗，资产约 30 MB。71 条独立示范中，组合版相对低／中频对照的动作 MAE 完整八步降低 0.36%，首四步降低 0.67%，实际改变 127/142 个窗口。满足离线 clean 门槛。固定抓取前背景配对分析 `7240661` 已获 H100。未新增优化更新，5,000 步续训继续挂起。[真实 clean 验收](alignment/v384_patch_detail_alignment/verified.json) · [详细配对](alignment/v384_patch_detail_alignment/independent_clean_action_20261122.json)

## 2026-11-22 原始 clean 局部细节校正开始冻结拟合

新增状态条件的 2×2 局部细节校正，保留原生 784-token、八个动作读入位置和未来噪声槽。仅使用原始 clean 的 234 条拟合、74 条范围校准和 71 条隔离验证。首个 H100 `7240632` 在 CUDA 中位数确定性检查处失败，已保存原源码与作业回执，改为等价排序。恢复 H100 `7240659` 已实际运行，其独立审核、48 个同状态诊断与直接评测控制器按原协议等依赖。5,000 步续训仍挂起，当前无新闭环成绩。[算法与实际作业](alignment/v384_patch_detail_alignment/README.md)

## 2026-11-22 DINOv2 条件版 140 个开发回合全部验收

原生 v184、纯本体 v380、DINOv2+本体的 clean 均为 20/20，Plus 为 72/120、68/120、68/120。DINOv2 相对纯本体三胜三负，背景 14/40 对 13/40，传感器 21/40 对 22/40，光照同为 33/40。38 个历史共同失败的案例有 36 个首动作块改变，仍 0 个成功。40 个背景案例同起点首动作偏差中位数没有优于纯本体版。在线 DINOv2 在 Plus 中位 12.23 ms；全部闭环 1.65 H100 小时。因未观察到净提升，保留原生作为强参照；5,000 步续训 `7238640` 继续挂起，新策略梯度更新为零。[完整结果](alignment/v383_visual_conditional_memory/complete_comparison_20261122.json) · [背景机制](alignment/v383_visual_conditional_memory/complete_background_first_action_20261122.json)

## 2026-11-22 DINOv2 条件版通过完整 clean，六个 Plus 分片已启动

相同 20 个 clean 开发案例上，DINOv2 条件版、纯本体版和原生 v184 均为 20/20。相对纯本体版，5 个首动作块和 20 个完整执行动作序列发生变化。在线 DINOv2 的 649 次实测重规划中位时延 12.00 ms。71 条独立 clean 示范中 54 条的特征中心误差下降，完整动作误差差在示范级重采样下跨零。六个 Plus 分片 `7240456`–`7240461` 均已获 H100，使用同一 120 案固定开发清单。5,000 步续训保持挂起，本轮新增策略优化为零。[逐案配对](alignment/v383_visual_conditional_memory/development_comparison_20261122T124352Z.json) · [示范复算](alignment/v383_visual_conditional_memory/heldout_episode_progress_20261122.json) · [Plus 调度](alignment/v383_visual_conditional_memory/development/dispatch.json)

## 2026-11-22 门控 120 个 Plus 全部验收，DINO 条件进入探索性闭环

门控六分片及控制器 `7240141` 正常完成。Clean 与 v184 各 20/20，Plus 门控 71/120、原生 72/120、未门控 68/120。门控光照 34/40、背景 14/40、传感器 23/40，原生为 36/40、13/40、23/40。相对原生五胜六负，按任务描述区间 [−4.17, +2.50] 个百分点。两条已暴露的光照退化例均真实恢复成功。38 个历史共同失败回收两例，属于同一任务和噪声设置的两个初态。两例到第 24 步才与未门控分歧。正式留出未使用。[完整逐案](alignment/v382_spatially_gated_bias/complete_comparison_20261122.json) · [行为首次分歧](alignment/v382_spatially_gated_bias/selected_case_first_divergence.json)

原始 clean DINO 条件残差 H100 `7240295` 和 CPU `7240296` 均完成。308 条训练示范的 1,232 窗只作原始 clean 拟合和校准。142 窗独立中心残差下降 1.30%，低于预设 2%，完整／前四步动作误差相对原生 +0.171%／+0.370%，冻结 DINO 每动作块中位 12.08 ms。另行登记探索性闭环控制器 `7240375`，首批 clean `7240380` 已获分配。保留原离线门槛判定，按相同动作清单测试。新增策略优化为零，续训继续挂起。[独立验收](alignment/v383_visual_conditional_memory/verified.json) · [探索性闭环](alignment/v383_visual_conditional_memory/development/dispatch.json)

## 2026-11-22 空间门控通过 20/20 clean，首动作机制完成验收

门控 clean 分片 `7240159` 完成，候选与同案 v184 都 20/20。20 个首动作块与原生逐值一致，19 条轨迹随后实际改变。冻结 H100 `7240216` 和独立 CPU `7240217` 复现全部 140 个归档起点的原生和旧全读取命令。光照首块与原生逐值相同的案例由 4/40 变为 26/40，两条促成该设计的光照退化例都恢复首块原生动作。首动作是机制测量。门控真实 Plus 六分片 `7240240`–`7240245` 均已获分配，继续同一 120 案以验收实际任务成功。5,000 步续训仍挂起。[真实 clean 逐案](alignment/v382_spatially_gated_bias/verified_clean20_20261122.json) · [首动作机制](alignment/v382_spatially_gated_bias/first_action_verified.json) · [Plus 调度](alignment/v382_spatially_gated_bias/development/dispatch.json)

## 2026-11-22 三种多频段读取范围均完成，均未超过原生

前四处和后四处控制器 `7240016`／`7240017` 正常结束，独立逐案与历史原生完全匹配。四组 clean 均 20/20，Plus 原生 72/120、全读取 68/120、前四处 65/120、后四处 64/120。两半背景均 12/40，后四处相对前四处净差 −0.83 个百分点，任务等权描述区间 [−5.83, +5.00]。原生及三个范围的事后成功并集仅 76/120，38 个历史共同失败均未解决。空间门控仍按固定闭环运行，另行用 `7240216` 冻结复算 140 个归档起点的首动作，核对针对性的行为改变。所有拟合只用原始 clean，无新增训练更新。[完整四路逐案](alignment/v381_matched_reader_bands/complete_comparison_20261122.json) · [事后覆盖](alignment/v381_matched_reader_bands/four_policy_coverage_20261122.json)

## 2026-11-22 全读取多频段固定开发评测完成

全部 140 个有效案例由控制器 `7239940` 与独立逐条动作核验同时验收。全读取版对 v184 固定 clean 20/20 对 20/20，Plus 68/120 对 72/120，光照 33/40 对 36/40，背景 13/40 对 13/40，传感器 22/40 对 23/40。三胜七负，38 个历史共同失败没有新增成功。前后四处均 20/20 clean，两者共同的 52 个 Plus 当前前四处 30/52、后四处 29/52，其余按清单在跑。空间门控已完成 142 个独立 clean 动作窗口，保留两个空间频段的全部逐窗改动计数，通道均值改动从 184 降至 104 次，完整／前四步 MAE +0.173%／+0.456%。clean 闭环 `7240159` 已提交并从不可用节点转到具备同协议资格节点。续训仍挂起，无新增策略参数更新。[完整配对](alignment/v380_multiband_state_memory/complete_independent_20261122.json) · [前后四处当前共同结果](alignment/v381_matched_reader_bands/comparison_20261122T115958Z.json) · [门控真实验收](alignment/v382_spatially_gated_bias/clean_matched_band_counts.json)

## 2026-11-22 三臂均通过完整 clean，门控方案开始独立验证

全、前四、后四读取版的三组 clean 均经逐案独立检查为 20/20。前后两组固定 Plus 分片均已登记。两个原节点不可用的零动作分片 `7240081`／`7240130` 已移到具有同协议资格的 H100，作业 ID 及全部锁定配置保持。最新独立同案中，全读取版 Plus 60/98 对 v184 63/98，三胜六负，光照 29/36 对 32/36，背景 13/31 与传感器 18/31 持平。后四处当前有效 Plus 为 9/17，同案原生 9/17，其余仍在运行。[同案实测](alignment/v381_matched_reader_bands/comparison_20261122T115502Z.json)

依据两条例初始只有通道均值触发的已暴露光照退化，锁定第三项机制对照。每个相机与读取位置须有粗空间或中尺度越界才能改通道均值。既有原始 clean 统计、权重和额外两频段不变。CPU 门控测试通过，冻结 H100 `7240139` 已开始，CPU `7240140` 与闭环控制器 `7240141` 等依赖。此方案选择使用开发结果，拟合不含扰动输入。5,000 步续训继续挂起。[门控方案](alignment/v382_spatially_gated_bias/README.md)

## 2026-11-22 多频段 clean 全部完成，固定 Plus 已直接评分

多频段全读取版 `7239975` 正常完成。独立逐案核查为 **20/20**，同案 v184 **20/20**，全部 20 条动作序列实际改变。六个 Plus 分片 `7240033`–`7240038` 均已分配 H100，沿用原 120 案，不启动 5,000 步续训。前后四处对照已分别产生 clean 成绩，最新共同截面仅一案；不能从该前缀比较稳定性。[20 案独立核查](alignment/v380_multiband_state_memory/verified_clean20_20261122.json) · [Plus 调度](alignment/v380_multiband_state_memory/development/dispatch.json) · [共同案例核查](alignment/v381_matched_reader_bands/comparison_20261122T114613Z.json)

最新独立截面有 9 条有效 Plus，同案全读取版与 v184 均 5/9，三类逐案一致。前四处和后四处分别已有 clean 5/5、10/10，共同五案两边皆通过。Plus 截面由有完整回执的分片组成，剩余按既定清单继续。[当前逐案复算](alignment/v381_matched_reader_bands/comparison_20261122T114732Z.json)

## 2026-11-22 多频段真实闭环和同统计读取对照

多频段全读取位置首分片 `7239975` 已完成七个固定 clean 案例并独立核验，候选与同案 v184 都为 7/7，七条实际动作序列均有变化。其余按原方案跑。新对照使用同一统计文件，仅允许前四处或后四处动作读取位置校正，独立报告实际 BF16 校正幅度。H100 `7240012` 正在处理 142 个固定 clean 窗，独立 CPU `7240013` 及两个直接闭环控制器 `7240016`／`7240017` 依赖提交。5,000 步仍挂起。[7 案实际回读](alignment/v380_multiband_state_memory/development_snapshot_20261122T113928Z.json) · [读取位置对照](alignment/v381_matched_reader_bands/README.md)

全读取版最新独立前缀 13/13，同案 v184 13/13。397 个动作块中，361 个落在本体支持范围，全图均值、粗空间和中尺度分别触发 179、86 和 28 个块，存在频段重叠。新对照两臂的独立动作验收完成，完整／前四步误差变化前四处 +0.063%／+0.201%、后四处 +0.049%／+0.019%。同 38 窗实际改变，后四处和前四处逐窗 BF16 改动 RMS 比为 0.99823–1.00013。两臂首批闭环 `7240028`／`7240027` 已提交，早组原节点不可用时只在等待阶段换到已有同协议资格的 H100。未增加训练步。[13 案独立动作核查](alignment/v380_multiband_state_memory/development_snapshot_20261122T114137Z.json) · [实际触发](alignment/v380_multiband_state_memory/measured_deployment_profile_20261122T114137Z.json) · [读取位置验收](alignment/v381_matched_reader_bands/verified.json)

## 2026-11-22 动作读取位置定位完成，多频段方案进入冻结拟合

读取位置 H100 `7239885` 已完成 48 个同状态点。第一次抓取前，后两组的单独等幅度恢复平均比前两组低 0.01386，20/24 个案更接近 clean，描述区间 [−0.02274, −0.00521]；第二次低 0.01441，14/24，区间跨零。四组都以 H17 为主要输入，八个实训残差桥输出均有非零参数，因此是动作位置效应。新多频段方法把通道均值、八个粗空间分量和 16 个中尺度分量分开校准，补进原始 clean 示范首帧。H100 `7239926` 已处理十个任务的 1,232 个原始训练窗，独立验收及固定直接闭环控制器 `7239927`／`7239940` 依赖前置验证。5,000 步仍挂起。[读取位置验收](alignment/v379_background_reader_depth/verified.json) · [多频段方法与作业](alignment/v380_multiband_state_memory/README.md)

拟合与独立 CPU `7239926`／`7239927` 均结束。三频段联合在固定 142 窗动作实际改变 38 次，完整与前四步 MAE 增加 0.190%／0.451%，通过 3% 门槛。个人存储统计文件 457,336,695 字节。直接评测控制器 `7239940` 实际提交的 clean 分片 `7239975` 已获 H100，20 clean 中至少成功 19 案后继续原有 120 Plus。独立验证 140 个案例和评测协议完全相同。一切新增策略训练步和 Plus 拟合输入均为零。[独立验收](alignment/v380_multiband_state_memory/verified.json) · [闭环调度](alignment/v380_multiband_state_memory/development/dispatch.json)

## 2026-11-22 状态条件校正在背景动作上的改善低于预锁要求

H100 `7239835` 和独立 CPU `7239836` 全部正常完成。两阶段所有 24 案均触发，无本体支持回退。首四步平移误差按任务等权，相对原生第一次抓取前降低 5.34%，第二次降低 1.95%，第二次配对区间跨零，仍余约 89.4% 低频差。第二次未达到预锁 10% 降幅，本版没有新的计分闭环。另核实当前采样遗漏示范首帧：同一支持阈值下，仅加入原始训练的首帧本体可把独立检查的 clean 开发起点覆盖由 10/20 提到 20/20，实际回放未变。全程零新增优化器更新，5,000 步继续挂起。[独立动作验收](alignment/v378_state_conditioned_memory/staged_verified.json) · [起点覆盖](alignment/v378_state_conditioned_memory/clean_start_coverage_audit.json)

已锁定下一项原生动作读入定位。将八个读入位置分为四组，用等实际幅度的同状态当前表示差比较动作反应，并加入省略一组的完整替换对照。H100 `7239885` 已分配，CPU `7239886` 等独立复算。预检确认未来槽与未选动作读取位置逐值保持。现阶段没有新评测或权重更新。[方法与回执](alignment/v379_background_reader_depth/README.md)

## 2026-11-22 根据本体状态估计 clean 特征中心

在动作实际读取的双相机当前槽上使用状态条件的低频中心，保留原生 784-token 与动作主体。与固定中心使用相同 924 个原始 clean 拟合和校准窗口，验证固定 71 条示范的 142 个窗。CPU 状态支持回退、BF16 位置与未来槽逐值校验通过。冻结 H100 `7239782` 和独立 CPU `7239783` 已登记，5,000 步策略续训仍挂起。[方法和真实作业](alignment/v378_state_conditioned_memory/README.md)

拟合和独立验证均已正常结束。仅用原始 clean，状态中心的标准化低频误差从 0.79472 降至 0.71653（−9.84%），十个任务均下降。动作 MAE 相对原生整段／首四步增加 0.002%／0.032%，静态对照增加 0.188%／0.375%。142 窗中 134 处于本体支持范围，23 个动作实际改变。压缩统计 146,300,016 字节存个人目录。固定背景阶段 H100 `7239835` 已获分配并完成原权重准备，独立 CPU `7239836` 等待。当前无新增计分回合或训练更新。[独立 clean 验收](alignment/v378_state_conditioned_memory/verified.json) · [按任务](alignment/v378_state_conditioned_memory/validation_by_task.json) · [冻结阶段方案](alignment/v378_state_conditioned_memory/staged_plan.json)

## 2026-11-22 背景偏差跨阶段冻结诊断

原有 12 条 clean 轨迹、24 个配对背景、48 个抓取前时点全部完成，H100 `7239644` 和独立 CPU `7239645` 均为 `COMPLETED 0:0`。起点差值对第一次、第二次抓取前的动作都只改善 8/24。第二次抓取前，前四步平移偏差中位为原背景 0.07890、起点差值 0.08119、使用第一次抓取差值 0.06302、完整同状态当前槽恢复 0.02379。等幅度比较两种早期差值，第一次抓取优于起点 18/24，任务等权描述区间 [−0.06012, −0.01395]。接近 clean 的参照来自同状态配对图像，本试验只检验冻结动作，没有训练或新评分 rollout。下一方向先用原始 clean 示范验证从当前观测估计状态相关视觉表示的可行性。5,000 步续训保持挂起。[独立验收](alignment/v377_temporal_background_transfer/verified.json) · [方法与限制](alignment/v377_temporal_background_transfer/README.md)

## 2026-11-22 空间校正的 140 个开发案例全部验收

七个 GPU 分片及控制器 `7239473` 完成并独立核对。低频校正与 v184 的 clean 都是 20/20，Plus 为 65/120 对 72/120，4 胜 11 负。光照 34/40 对 36/40，背景 11/40 对 13/40，传感器 20/40 对 23/40。此前共同失败的 38 案仍无新增成功。Plus 净差 −5.83 个百分点，任务重采样描述区间 [−13.33, +0.83]。保持原生路径为参照，训练作业 `7238640` 仍挂起。[逐案独立核查](alignment/v375_current_spatial_envelope/complete_independent_20261122.json) · [控制器配对](alignment/v375_current_spatial_envelope/development/paired.json)

## 2026-11-22 频段诊断全部完成，空间校正首批 Plus 得分持平

两项冻结 GPU 和独立 CPU `7239550` 完成全部 88 对。抓第一件物体前，真实低频与等 RMS 细节的前四步动作误差中位为 0.04059、0.05630；第二件前为 0.06841、0.07269。配对任务区间在第二件前跨零。实际 v375 两时点改动后仍余约 91% 的真实低频差，完整当前槽替换的动作误差明显更小。两套真实特征替换只用于已暴露案例诊断，全部权重冻结。[独立审核](alignment/v376_spatial_band_causality/verified.json)

空间校正六分片已全部分配。首批 22 个已完成 Plus 同案，候选与 v184 均 13/22，背景为 3/7 对 2/7，光照为 7/8 对 8/8，传感器同为 3/7。背景改善一例在旧方法中已经成功。未增加训练步数，未启用正式留出。[真实逐案](alignment/v375_current_spatial_envelope/development_snapshot_052204_20261122.json)

后续独立累计 44 个已完成 Plus 同案，校正版 25/44、v184 26/44，2 例改善、3 例退化。背景 8/17 对 9/17，传感器 6/14 对 5/14，光照 11/13 对 12/13。六个分片均仍有真实在跑回合。[44 案复算](alignment/v375_current_spatial_envelope/development_snapshot_052407_20261122.json)

## 2026-11-22 空间校正 clean 全部验收，Plus 六个分片已登记

空间校正 `7239520` 正常结束，低频校正版与原 v184 同案 clean 均 20/20。18 个案例触发并改变实际动作，其余两个完整动作数组逐字节一致。六个 Plus 分片已经提交，受原指定节点限制的 `7239579` 已扩至五台同协议核验的 H100。[clean 逐案](alignment/v375_current_spatial_envelope/development_snapshot_051744_20261122.json) · [实际分片](alignment/v375_current_spatial_envelope/development/dispatch.json)

低频／细节起点 H100 `7239548` 完成。40 案真实低频对照和完整细节对照的动作 RMS 中位数为 0.04568、0.03199，等实际范数后为 0.04568、0.04695，任务配对差区间跨零。真实 v375 改动与同状态 clean 低频差在 40/40 方向为正，余弦中位 0.673，修改后仍余 85.6% 低频差，未减少动作偏差中位数。两个抓取时点的冻结对照仍计算，训练挂起未变。[实际起点复算](alignment/v376_spatial_band_causality/start_independent_20261122.json)

## 2026-11-22 空间校正开始真实闭环，粗细频段冻结诊断运行

空间校正 `7239520` 有首批四个真实 clean 同案，候选与 v184 均 4/4。三个案例触发并改变动作，另一个完整动作序列逐字节相同。独立复核相同起点、RNG、统计哈希和实际执行的八步动作块。[首四案](alignment/v375_current_spatial_envelope/development_snapshot_051152_20261122.json)

两个冻结 H100 `7239548`、`7239549` 分别测 40 个已有背景起点、24 案两个抓取时点。用等修改范数的低频与细节干预比较真实动作差，再测 v375 输出的低频校正方向和同状态 clean 差是否一致。预检将原过紧的正交容差从 2×10⁻⁶ 调整至 5×10⁻⁶，未改变基、方案、已有权重或评测。独立审核 `7239550` 已登记，无优化器更新。[频段诊断](alignment/v376_spatial_band_causality/README.md)

## 2026-11-22 低频空间范围试验真 GPU 完成并通过 clean 门槛

恢复 H100 `7239471` 和 CPU `7239472` 正常结束，234 条原始训练示范拟合、74 条校准，共 924 窗。压缩统计 19,108,312 B，参数指纹未变。142 个独立 clean 窗中 25 个动作改变，完整／前四步 MAE 增加 0.188%／0.375%，低于预锁 3%。归档原生 60 个首动作块完整复现。40 个背景同起点前四步位移误差原生／校正后中位为 0.06807／0.06897，21 例更接近、19 例更远，首段无一致改善。直接控制器 `7239473` 已实际提交 clean 首分片 `7239520` 并获 GPU，尚无闭环分数。续训仍挂起，现有统计无 Plus 拟合和优化器更新。[独立动作核验](alignment/v375_current_spatial_envelope/verified.json) · [压缩统计回执](alignment/v375_current_spatial_envelope/fit_independent_20261122.json) · [直接评测登记](alignment/v375_current_spatial_envelope/development/dispatch.json)

## 2026-11-22 空间范围试验的 CUDA 确定性恢复

首个拟合 H100 `7239459` 在获得首项统计前失败。当前 PyTorch 的带索引 median 无法通过 CUDA 确定性设置。改为排序取相同秩，CPU 原统计逐值相等，已复核两版实验样本、参数和指标一致。新 H100 `7239471` 已通过真实 CUDA 算子测试并加载 C0 资产。独立 CPU `7239472` 和固定直接评测控制器 `7239473` 等依赖。包装器通过 CPU 单次编码和种子测试，无模型训练更新，旧 5k 作业继续挂起。[失败留档、复验和作业](alignment/v375_current_spatial_envelope/README.md)

## 2026-11-22 双相机当前特征的 clean 空间范围试验

新候选通过 CPU 的正交投影、留出示范校准、超界半径与 BF16 位置检查。固定十任务 308 条原始 clean 示范，234 条估计中心和尺度、74 条只校准半径，总计 924 个已登记窗。只收缩双相机当前 14×14 格中超出 clean 范围的八个低空间频率分量。模型、动作头和未来槽继续用原协议。H100 `7239459` 已实际分配，独立审核 `7239460` 等待。拟合完成之前读取的 Plus 输入为零，5,000 步追加训练保留在挂起状态。[方法、合约和作业](alignment/v375_current_spatial_envelope/README.md)

用既有 v374 动作证据计算加法对照。若把两个单相机修正的动作变化相加，第一次／第二次抓取前的动作偏差中位为 0.04890／0.05294；实际同时恢复双相机当前表示为 0.01906／0.02379，分别在 22/24 与 24/24 个案优于简单相加。该诊断只使用已有动作，不新增计分回合。[两相机动作分解](alignment/v374_second_object_background/two_view_interaction_readback_20261122.json)

## 2026-11-22 同物理状态的第二次抓取显示更大背景动作偏差

H100 `7239271` 和独立 CPU `7239272` 正常完成。24 个已暴露背景案例、两个固定物理时点全部吻合相同 clean 轨迹的状态和本体。第一次／第二次抓取前的原背景平移命令 RMS 中位为 0.06726／0.07890，按任务平均的配对第二减第一为 0.02994，描述区间 [0.00670, 0.06392]。恢复双相机当前表示在两个阶段各 24/24 减小偏差，逐案降幅中位 71.4%／74.2%。未来噪声槽相应为 14.3%／15.9%。诊断用的干净表示不参与策略部署或训练，全部输出为冻结前向，零新计分回合，5,000 步仍挂起。[实际动作报告](alignment/v374_second_object_background/verified.json) · [槽位独立复算](alignment/v374_second_object_background/slot_recovery_readback_20261122.json)

## 2026-11-22 四组完整背景对照验收，两个抓取时点开始同状态 GPU 诊断

两条直接评测和独立 CPU `7239281` 完成。共享同一 v184 checkpoint，四组 clean 均 20/20，完整 Plus 成功为 v184 72/120、局部 66/120、整图 63/120、严格 65/120。背景 40 案为 13、11、8、10。局部相对 v184 为 3 例改善、9 例退化，局部相对整图为 10 例改善、7 例退化，其中背景恢复三个案例且无反向变化。旧 42 组共同失败的 38 个 Plus 中，新增两组均未首次解决任何案例。[独立完整四组](alignment/v369_local_background_memory/complete_four_way_20261122.json) · [共同失败扩展](alignment/reports/native784_coverage_after_local_robust_20261122.json)

12 条成功 clean 轨迹的同动作 CPU 重放 `7239270` 已正常结束，36 个状态含起点，任务物体位置的最大绝对差为零。锁定 24 个背景变体和前后共 48 个对照，H100 `7239271` 已实际渲染配对，独立审核 `7239272` 等待。冻结动作结果尚待。培训作业 `7238640` 继续挂起，未增加步数。[物理快照](alignment/v374_second_object_background/CPU_7239270/completed.json) · [诊断协议](alignment/v374_second_object_background/README.md)

## 2026-11-22 第二物体冻结动作诊断完成

H100 `7239179`、独立 CPU `7239180` 均正常完成。42 条原始 clean 示范、六个任务，所有 84 个输入窗和专家动作通过精确映射。外置相机目标四格相对近邻的动作响应中位数，第一次／第二次为 0.00442／0.00445；腕部为 0.000606／0.000374。配对的第二减第一在两相机的按任务描述区间均跨零，匹配干预范数接近 1。当前 clean 证据未显示第二目标读入普遍弱化。该冻结诊断没有训练或新增模拟器回合。[实测](alignment/v373_second_object_reader/verified.json) · [专家动作误差](alignment/v373_second_object_reader/expert_action_readback_20261122.json)

最新已核验 76 个共同 Plus 案例，局部／整图／严格／v184 为 44／39／42／49，背景 27 个共同案例分别 9／6／8／11。局部恢复了三个整图失败而 v184 已成功的背景案例，局部保持 clean 20/20。余下分片仍处于已分配运行状态，5,000 步训练继续挂起。[逐案交集](alignment/v369_local_background_memory/paired_snapshot_042117_20261122.json)

## 2026-11-22 冻结 clean 筛查完成，第一和第二物体诊断启动

连通区域过滤的 H100 `7238964` 与独立 CPU `7238975` 正常结束。142 个独立 clean 窗只有两个被改动，完整动作和前四步动作 MAE 分别增加 0.0473% 和 0.0699%，通过预锁上限。该过滤保留了已核对大面积退化案的大部分首块校正，当前仍作为动作诊断。[实际审核](alignment/v371_coherent_background/verified_action_screen.json)

共同完成的 54 个 Plus 案例中，v184／局部／整图／严格成功数为 36／31／30／31。背景 20 案中分别为 11／9／6／8，局部相比整图多完成三个背景案例，同时在这批清单少完成一个光照、一个传感器案例。两个在跑分支各有额外独立已完成案例，直接跨分母比较仍以交集为准。[同案逐例](alignment/v369_local_background_memory/paired_snapshot_041805_20261122.json)

锁定六个任务 42 条独立原始 clean 示范的第一、第二个不同物体抓持前各 16 步。84 个本地窗的专家动作以同一夹爪编码逐值核对。比较 v184 原生八层同相机当前槽内目标周围四格与相同 RMS 干预的邻近四格。H100 `7239179` 已分配，独立 CPU `7239180` 等完成。无优化器更新或新计分，本项目 5,000 步作业 `7238640` 保持挂起。[诊断与实际回执](alignment/v373_second_object_reader/README.md)

## 2026-11-22 整图校正的物理阶段复核与局部 Plus 首批

重放两片共同覆盖的全部 12 个背景案例。纯 CPU `7239023` 的 24 条校正动作和 v184 的 12 条既有物理轨迹完成独立核验 `7239024`。同起点成功数 v184／严格／稳健为 8／6／3，初始物理差为零。稳健版失去的五例中，四例稳定抓持并移动过物体，三例保留第一个物体入篮，五例从未把第二个物体放入篮中。一例始终没碰到可移动目标。当前 42 设置共有的背景失败仍有大量更早失败。原始 clean 物理标签支持分阶段对比，第二物体的合法配对为 186 条训练、42 条验证示范，两项失分入篮任务占 67／15。[物理阶段与原始 clean 索引](alignment/v372_background_regression_replay/README.md)

局部版两组运行中的分片已有 11 个实际同案。局部和整图均为 8/11，v184 和严格版均为 9/11；已评分三个背景案分别 2／2／3／3，尚无局部优势证据。整图版较大的独立快照为 26/48 对 v184 33/48，两批分母不能混用。连通区域冻结动作筛查 `7238964` 仍等账号 GPU 运行分钟。结合此前同类 3 至 6 分钟实跑设置 15 分钟回填下限及原 28 分钟上限。5,000 步作业仍挂起，本轮无训练更新。[相同 11 案](alignment/v369_local_background_memory/first_paired_four_way_20261122.json) · [整图 48 案](alignment/v368_clean_robust_background/development_snapshot_041015_20261122.json) · [回填回执](alignment/v371_coherent_background/backfill_7238964.json)

## 2026-11-22 冻结背景对照复核，追加训练保持挂起

整图稳健版 clean 20/20。首两片完整的 40 个 Plus 同案，整图 22/40、v184 29/40，1 例改善、8 例退化。背景 3/12 对 8/12。前 30 案中 28 案触发，实际动作均在首个触发块开始分歧。五个失去的背景成功全部从第一块开始，首块各改 5,879 至 8,393 像素。同期局部版也实测 clean 20/20，20 个首块逐值相同，9 条全动作数组不变，6 个固定 Plus 分片已提交。把两个分支共 10 个既有待启动分片的允许节点扩至五台同协议验收的 H100，作业请求、模型和清单保留。[整图同案](alignment/v368_clean_robust_background/development_snapshot_035741_20261122.json) · [首差逐案](alignment/v368_clean_robust_background/first30_action_divergence_20261122.json) · [局部 clean](alignment/v369_local_background_memory/development_snapshot_035623_20261122.json)

原始 clean 拟合的连通区域过滤在 639 个独立 clean 帧将修改次数从 47 降至 7，并逐案复现归档的像素影响。既有五个整图背景退化案里四个保留全部首块改动。H100 `7238964` 和独立 CPU `7238975` 已提交，只做冻结 clean 动作验收，未自动展开新闭环。提交的生产训练 `7238640` 继续挂起。无新增训练更新、共享盘写入或正式留出读取。[候选方法与回执](alignment/v371_coherent_background/README.md)

将新完成的整图严格版、两种动作组合和两种区域对照逐案接入历史 37 组的成功矩阵，五组均未覆盖原有共同失败。42 个指定设置各自完成同一开发清单，历史至少一次成功的 Plus 案例仍为 82/120，背景仍为 16/40。该统计用于定位共同失败，单策略以直接闭环分数计。此清单内最佳单策略 v184 的 Plus 为 72/120、clean 为 20/20。[扩展诊断](alignment/reports/native784_coverage_extension_20261122.json)

## 2026-11-22 重新核查 32-token clean 回归，挂起待启动续训

重新计算原 20k checkpoint 的 SHA-256，核实 20 个相同起点的无对齐配对。切回原生 H17 的 784 个视觉 token 后，clean 从 5/20 恢复到 20/20，15 例败转胜、0 例反向变化。原生 warm 20k 同为 20/20。76 份原始验证文件通过哈希和逐窗复算，三组学习版在 2k 至 20k 的 19 个保存点、每点全部 142 个窗的动作 FM 均高于 warm。动作部分实训 475,136 个 Q/V LoRA 参数，原动作 DiT 主体冻结。180 个首动作块及八组 6,346 个完整执行块通过规划哈希核查。其余 105 个尾块因提前结束只保留执行前缀。证据定位到视觉输入的整体替换，尚不能拆出空间压缩、未来槽路由和动作头适配各自的闭环贡献。[本轮复算回执](alignment/clean_interface_diagnosis_20261118/clean_regression_cpu_recheck_20261122.json) · [同权重逐案](alignment/v69_native_regression/paired_clean_results.csv) · [冻结接口对照](alignment/v304_memory_failure_isolation/README.md)

本次新增训练更新、GPU 作业和 rollout 均为零。按暂停加步数的要求，已将本项目尚未开始的 5,000 步训练 `7238640` 挂起，Slurm 显示 `JobHeldUser`、未分配启动时间。该作业及依赖保留。

## 2026-11-22 完成严格版 Plus 验收，稳健版 clean 保持

严格背景静态校正完整 20 clean／120 Plus 已验收，clean 20/20，Plus 65/120 对 v184 72/120。光照同为 36/40，背景 10/40 对 13/40，传感器 19/40 对 23/40。严格版赢回 1 例、退化 8 例。自动与独立汇总逐项一致。[完整独立逐案](alignment/v367_clean_static_background/complete_plus_readback_20261122.json)

整图稳健版 `7238377` 完整 clean 20/20。20 例首动作与 v184 相同，11 例在中途触发校正并改变实际完整动作序列。首个 Plus `7238625` 已提交。局部版的首个 clean `7238498` 仍在等待 GPU。[稳健版真实 clean](alignment/v368_clean_robust_background/verified_complete_clean_20261122.json) · [局部调度](alignment/v369_local_background_memory/development/dispatch.json)

独立的新训练路线用 60 条原始 clean 示范建立固定原生的时序背景原型，普通更新沿用同基准的 5,000 个训练窗口，保持 308 条示范覆盖。H100 `7238632` 已完成 16 次更新，其中 13 次包含视频 LoRA 辅助梯度。独立复核确认外置当前作用范围、20% 相对梯度上限以及 10,016 步 checkpoint 精确恢复。生产 `7238640` 已解除资格依赖，等待 GPU，验收 `7238653` 与直接评测控制器 `7238667` 已登记。尚无生产终点评分。[实际试跑](alignment/v370_clean_static_feature_alignment/verified_smoke_20261122.json) · [方案和作业](alignment/v370_clean_static_feature_alignment/README.md)

## 2026-11-22 局部背景特征通过验证，严格版闭环尚无收益

局部新分支复用原始 clean 拟合的稳健模板，实际只混合发布动作头读入的外置当前槽。H100 `7238442` 完成并由 `7238471` 独立复核，原生 20 clean 和 40 背景首段逐字节复现。142 clean 窗的动作误差相对原生变化 −0.0395%／−0.0307%。同状态背景首段平移 RMS 的中位数原生 0.11393、局部 0.10844、整图稳健 0.09492，局部 22/40、整图 27/40 改善。此项是首段动作诊断。已提交局部首个 clean 闭环 `7238498`；整图稳健 clean `7238377` 等 Slurm 额度。[局部方法、验证和闭环登记](alignment/v369_local_background_memory/README.md)

严格版已有 100 个 Plus 同案实际完成并独立核验，严格版 58/100、v184 65/100，严格版独有成功 0 例、v184 独有成功 7 例；背景分别 10/36 对 13/36。完整 120 案仍在运行。无新增优化器更新或团队盘写入。[严格版最新逐案](alignment/v367_clean_static_background/development_snapshot_0320_20261122.json)

## 2026-11-22 稳健背景模板扩展可校正范围

从同一 308 条 clean 示范拟合两种范围估计。CPU `7237958.0` 完成，独立 clean 规则选中两端各裁去 5% 的模板。校正支持从平均 5.67% 扩至 20.27%，独立 639 帧平均仅改动 0.01459% 的像素，已配准的 817 帧均没有改动标注任务物体像素。动作验证锁定后复算 40 个已有背景起点，外部相机 RGB 偏差中位降幅由严格版 5.65% 扩至 31.51%。两版 20 个原始 clean 闭环起点均逐像素保持。稳健版 H100 `7238280` 正常完成，CPU `7238289` 验收 142 窗，完整和前四步动作 MAE 相对原生分别变化 −0.10% 和 +0.054%，达到预锁门槛。首个真实 clean 评分 `7238377` 已提交。[稳健模板与结果](alignment/v368_clean_robust_background/README.md) · [实际动作验收](alignment/v368_clean_robust_background/verified_action_screen.json)

严格版 clean 已完成 20/20，6 个 Plus 分片均已登记。当前独立复算 11 个真实 Plus 同案，严格版 6/11、v184 7/11，背景 2/5 对 3/5，均为运行中各分片的已完成子集。首次背景分歧严格版 520 步超时、v184 成功。相对同状态 clean，首八步平移指令 RMS 为 0.03611 对 0.03307。无新增训练更新，当前没有证据表明任一背景校正已提高控制成功率。[11 案复算](alignment/v367_clean_static_background/development_snapshot_0308_20261122.json) · [同起始动作](alignment/v367_clean_static_background/first_plus_vs_same_state_clean_20261122.json)

## 2026-11-22 静态背景校正通过 clean 验证，开始直接闭环

新候选只从原始 clean LIBERO-10 的 308 条训练示范拟合外置相机稳定像素模板，2,772 帧。真实 CPU 分配 `7236836.0` 扫描独立 71 条示范的 639 帧，算子只修改 2 帧，20 个已归档 clean 起点逐像素保持。固定参数后，40 个已暴露背景同物理起点的 RGB MAE 均降低，中位降幅 5.65%，只作效应诊断。H100 `7237922` 和 CPU `7237958` 验收 142 个 clean 验证窗的相同输入和动作误差。闭环 `7237982` 完整 clean 20/20，全部执行动作数组和 v184 逐字节相同，全程零校正。首个固定 Plus 分片 `7238126` 已提交，尚无 Plus 成绩。无新增训练更新和团队盘写入。[方法与结果](alignment/v367_clean_static_background/README.md) · [完整 clean 核验](alignment/v367_clean_static_background/verified_complete_clean_20261122.json)

场景子空间 37 个同帧难例已经由 H100 `7237762` 完成并经 CPU 核对。原生和两种去场景方向方法的示范等权识别率均为 92.86%，等维方差对照两种秩均为 96.43%。去场景一阶改善了余弦间隔，未增加正确判断，这一分支不做控制试验。[难例验收](alignment/v366_clean_scene_subspace/verified_hard_pairs.json)

区域对照已独立验收全部 20 clean 与 120 Plus。目标区域／等量移位／匹配原生／v184 的成功数分别为 61／66／66／72，背景 12／13／12／13，四套 clean 均 20/20。目标区域相对等量移位为 4 例改善、9 例退化，背景为 2 例改善、3 例退化。旧 CPU 总汇仍引用已失败的控制器编号，现改由实际完成的控制器重算，两份汇总逐项一致，未重跑评测。[区域完整逐案](alignment/v351_region_array_recovery/complete_paired_20261122.json) · [汇总恢复回执](alignment/v361_regional_closedloop_pair/summary_recovery_20261122.json)

## 2026-11-22 动作组合全清单结束，场景方向对照开始

两种冻结动作组合已独立验收 20 clean／120 Plus，同步去噪和最终动作平均分别 20/20、62/120 与 20/20、66/120。v184 为 20/20、72/120。背景纹理分别 11/40、9/40、13/40，v119 为 17/40。相对 v184 的同案改善／退化分别为 3／13 和 3／9。本轮固定开发清单没有新最优，正式留出未打开。[完整逐案验收](alignment/v363_shared_noise_flow/complete_paired_20261122.json)

场景方向对照用 130 条原始 clean 训练示范的 213 个冻结腕部位点识别跨场景变化方向。在隔离的 21 条验证示范上，全部五个条件均为相同的 36/37 个位点分类正确，原生示范等权准确率接近上限。去场景方向提高了余弦间隔，等维去方差也有改善，没有控制收益证据。为解决分类天花板，已锁 37 个同画面干扰的旧 clean 三元组，H100 `7237762` 实际入队等待账户 GPU 运行分钟，无新增训练和 Plus 读取。[详细结果及新锁定](alignment/v366_clean_scene_subspace/README.md) · [Slurm 回执](alignment/v366_clean_scene_subspace/hard_pair_submissions.jsonl)

区域目标和移位的四参照逐案复算已运行。Clean 四种策略均为 20/20，首两个共同完成的 Plus 为同任务传感器扰动，四者均超时。没有区域背景比较结论。额外五个既有待调度分片的合法节点已扩至五台有同协议验收的 H100。[区域首次 Plus 同案](alignment/v351_region_array_recovery/paired_snapshot_0226_20261122.json)

## 2026-11-22 相机隔离未通过 clean 门槛，区域对照保住 clean

相机隔离对照保留 v184 的冻结权重、原生动作专家和全部 784 个位置。H100 `7237499`、独立 CPU `7237559` 均正常完成，逐字节复现历史首块并核对八层腕部隔离特征。71 条独立 clean 示范的 142 个窗口显示，最小的 25% 混合已使腕部隔离与双路隔离的前四步 MAE 分别增加 11.79% 和 25.74%。所有配置均超过预锁 3% 门槛，未开该路线的闭环。无新增训练或团队盘写入。[设计和结果](alignment/v365_camera_isolation/README.md) · [独立门槛验收](alignment/v365_camera_isolation/verified.json) · [闭环未执行](alignment/v365_camera_isolation/development/not_run.json)

20 个 clean 同案中，两种冻结动作组合、v184 和 v119 均为 20/20。另有 103 个 Plus 同案已完成并复查，动作流组合 59/103、最终动作平均 63/103、v184 69/103、v119 64/103。背景纹理分别为 11/35、9/35、13/35、17/35。两种组合均尚无相对 v184 的净收益，完整 120 案继续执行。目标区域和等量移位对照的 clean 均已独立验收 20/20，40 个首动作块的起点和实际命令哈希已核对。六个尚待分配的区域 Plus 分片已扩至五台有同协议验收的节点。[组合同案快照](alignment/v363_shared_noise_flow/plus_snapshot_0210_20261122.json) · [区域 clean 对照](alignment/v351_region_array_recovery/paired_clean_execution_20261122.json)

## 2026-11-22 复算 32-token 的 clean 回归，暂停追加训练

CPU 从已保存的模拟器结果和执行日志复算八个设置的 160 条 clean 开发回合。相同无对齐 20k checkpoint 和 20 个相同起点，仅将学习版 32 个视觉 token 切回原生 H17 的 784 个，成功由 5/20 变为 20/20，15 例败转胜、0 例反向变化。历史 warm 原生 20k 为 20/20。6,346 个完整八步动作块重新计算后均与规划哈希一致，105 个部分执行尾块不具备完整规划哈希所需的数据。

实查旧 32 训练和推理共享视觉映射，原动作主体冻结，动作部分更新 475,136 个 Q/V LoRA 参数。冻结探针已显示单独匹配 RMS 会加重学习版误差，空间粗化和替换独立未来槽也均加重同窗动作误差。现有证据定位到替换后的视觉接口与原动作头的配合，具体因素对闭环回归的贡献仍未知。恢复、归一化、采样及执行核查尚未发现能解释回归的推理故障。该结论覆盖一个 seed 的开发子集。本轮仅 CPU 复核，新增训练、GPU 提交和 rollout 均为零。[同权重逐案结果](alignment/v69_native_regression/paired_clean_results.csv) · [动作执行核查](alignment/clean_interface_diagnosis_20261118/verified_clean_regression_20261120.md) · [冻结接口干预](alignment/v304_memory_failure_isolation/README.md)

## 2026-11-22 跨相机诊断完成，外部图像变化传至腕部动作读入

H100 `7237228` 正常结束，CPU 实际验收 20 对、十任务、40 个逐字节复现的原始首动作块。仅外部 RGB 变化时，八个动作读取层的腕部当前／未来表示在每对都变化。四组归一化 RMS 中位数外部当前／腕部当前／外部未来／腕部未来为 0.559／0.0875／0.208／0.0866。相对另一噪声变体，首四步平移 RMS 中位数未交换 0.0406、只交换外部槽 0.0152、只交换腕部槽 0.0286。比较限固定初始物理状态的两个受扰变体，无新增训练或闭环。下一阶段优先检查视频编码分视角隔离是否能保留 clean 表现，再审直接 Plus。[GPU 验收](alignment/v364_sensor_cross_view/verified.json) · [逐层和方向](alignment/v364_sensor_cross_view/paired_effects_20261122.json)

两个区域和四个动作组合分片在 `011-3-0` 的新分配未通过 RGB 起点匹配，均零策略动作。原两条区域与动作组合控制器已经按规则自动登记替代分片。替代分片均核对并扩至其余五个合格节点，排除该轮被否决的节点。原成功、超时和故障档案均保留。[区域评测状态](alignment/v351_region_array_recovery/displaced_neighborhood/development/dispatch.json) · [动作组合状态](alignment/v363_shared_noise_flow/development/dispatch.json)

## 2026-11-22 前 40 个完整同案 Plus 验收，跨相机诊断启动

两套组合首两片四个 Slurm 作业均 `COMPLETED 0:0`，CPU 确认全部 40 案。动作流 23/40、最终动作平均 25/40，原策略 v184 29/40、v119 27/40。背景两种组合均 6/12，传感器噪声为 4/12 与 5/12。传感器 `plus_t02_c2_v0_i07` 的最终动作平均在 433 步成功，两套来源与动作流超时。四者首次持续闭爪在 60 或 61 步，差异由实际命令核对，物理接触未复测。[完整前两片配对](alignment/v363_shared_noise_flow/completed_plus_shards_1_2_20261122.json)

冻结跨相机探针 `7237228` 在提交名额释放后已获取 H100，固定 20 个腕部输入逐字节相同的传感器配对，其 40 个原始首动作需全量复现。区域移位对照 `7236875` 已分配 H100，目标区 `7236891` 仍等待。没有重启或新增训练，完整 Plus 和区域配对仍待完成。[冻结诊断](alignment/v364_sensor_cross_view/README.md) · [区域移位调度](alignment/v351_region_array_recovery/displaced_neighborhood/development/dispatch.json)

## 2026-11-22 动作组合首批完成，外部噪声的视角诊断

Plus 首两个分片作业 `7236851`、`7236852` 正常结束并逐案独立验收。包括后续分片已完成案例的 CPU 同案积累为 32 案，两种组合均 20/32，原策略 v184、v119 为 22/32、25/32。背景为 6/12、6/12、8/12、11/12，光照四者 10/12，传感器四者 4/8。两个组合在不同背景案例各有一次独有成功。两套原策略均失败的七案，这两种组合也均失败。固定 120 案仍在执行。[32 案快照](alignment/v363_shared_noise_flow/resumed_plus_snapshot_0134_20261122.json)

CPU 从归档实际 RGB 核对传感器输入。同一 Plus 包内的 20 对同起点不同噪声，腕部图像和本体逐值一致，外部图像都变。跨包 clean 与 Plus 的 40 对里仅 24 对腕部逐字节一致，另外 16 对腕部 RMSE 中位数 0.00182。新冻结探针覆盖全部 20 对同包配对，检验外部变化是否通过原生视频表示进入动作头实际读取的腕部槽。首次 H100 提交碰到用户活跃作业上限，尚未执行。无新训练或新增闭环。[输入核验与冻结诊断](alignment/v364_sensor_cross_view/README.md)

## 2026-11-22 首批背景闭环同案分歧

已逐案复核 11 个两种组合都完成的 Plus 案例。动作流 7/11、最终动作平均 8/11、v184 与 v119 都为 8/11。背景 3/4 对 4/4，光照两种均 4/4，传感器噪声均 0/3。动作流在 `plus_t00_c1_v0_i08` 正常跑到 520 步，另外三套都成功。四个背景案都属任务 0，其他分片还在执行。[逐案同状态起点与命令](alignment/v363_shared_noise_flow/first_background_pair_20261122.json)

独立回读首次处理真实超时时使用了错误的状态字符串，已按实际 `520_step_limit` 以及正式终止字段修复，复核真实失败计入原清单。正式评测代码、权重和成绩存档均保留。[回读脚本](alignment/v363_shared_noise_flow/composition_readback.py)

Slurm 回报部分排队作业受用户 GPU 运行分钟限制。依据 56 条已实测回合的最长每步耗时，外推每分片 20 案均跑满 520 步为 39.1 分钟，另留 15 分钟给启动和写入。实际把八个仍排队的动作组合分片最大时限调到 65 分钟，最小时限仍 35 分钟，四个已运行分片和两个区域分片保留原时限。[时限实测与更新](alignment/v363_shared_noise_flow/development/verified_pending_walltime_20261122.json)

## 2026-11-22 磁盘恢复后首批有效 Plus 已落盘

两种动作组合的首个 Plus 分片 `7236851`、`7236852` 均在 H100 运行，已通过 canonical 起点与策略／模拟器逐位动作通信检查。固定清单首批共同完成的两个光照案例，两种组合和两套原策略均为 2/2。动作流已完成 2 个 Plus，最终动作平均已完成 5 个 Plus，独立配对只计共同完成的两个。尚无背景纹理或全清单成绩。[首批真实逐案复核](alignment/v363_shared_noise_flow/first_plus_after_quota_20261122.json)

区域两条 clean 新分片 `7236875`、`7236891` 已实际登记，节点限制均为六台现有合格 H100。训练的三个可恢复点则已逐项核查 gzip、原始 SHA 和 336 组优化器计数。跨场景第 12,500 步只有验证文件，动作 MAE 较第 10,750 步高 0.81%，两组同预算中点不可比较。本轮没有重启训练。[CPU 权重和验证复核](alignment/reports/native_quota_resume_checkpoint_audit_20261122.json)

## 2026-11-22 硬配额故障恢复，三个闭环控制器重新运行

已分配的闭环分片遇到个人 Lustre 硬配额，核验 14 个 GPU 分片未开始或计分任何案例。保存原日志、调度快照和占用标记后，三个控制器 `7236835`、`7236836`、`7236837` 在原案例和权重上实际恢复，区域配对汇总 `7236838` 保存为新依赖。动作组合两个 clean 20/20 继续复用。

一个旧个人备份无损压缩并用原 SHA-256 验证，释放 992,497,517 字节。实查个人盘恢复约 8.36 GB 可用，团队盘仍为约 399.922 GB。位置／响应、跨场景、同场景三个已有训练也因写入失败终止，最后完整日志分别为第 8,205、12,500、12,187 步。保留记录、验证和全部已存权重。本轮未重启训练，无新 Plus 分数。[完整故障及恢复报告](alignment/reports/quota_disruption_20261122.md)

## 2026-11-22 八个待运行闭环分片解除单节点绑定

筛查 54 个已有同协议 Plus 分片，核验六台 H100 各有至少一份 Slurm 正常结束且 20 案完整的独立评分。使用这六台作为允许范围，实际调整六个动作组合 Plus 分片 `7236348`、`7236349`、`7236419`、`7236457`、`7236516`、`7236532` 和两个区域 clean 分片 `7236250`、`7236260`。逐作业核对原请求资源、时限、脚本和分片仍一致。调度更新时各分片仍在排队。[Plus 资格调整](alignment/v363_shared_noise_flow/development/qualified_nodes_7236348.json) · [区域资格调整](alignment/v351_region_array_recovery/target_neighborhood/development/qualified_nodes_7236260.json)

## 2026-11-22 背景闭爪与实物接触复核，原生分支已落盘验证

v184 的 21 个目标未移动的背景失败分为 8 个无四步连续闭爪、7 个闭爪时从未碰到可移动任务目标、5 个从未闭爪双指同时接触及 1 个双指接触未持续。7 案首次连续闭爪至多比同起点 clean 晚 30 步。原生同预算对照 18 个同类失败对应 6、7、2、3。以上来自已验收回放，首次闭爪可能对应不同物体，观察分组用于定位控制问题。[命令与物理接触逐案核对](alignment/v208_query_free_background_mechanics/closure_and_contact_20261122.json)

位置和动作响应联合监督的追加 2,500 步完整验证已落盘，复算 308 条原始训练示范、625 个联合辅助槽。隔离 142 窗动作 MAE 为 0.011979，位置单项为 0.011957，响应单项为 0.011994，两个按示范配对的区间均跨零。跨场景与同场景两路的追加 750 步点已逐窗和训练前缀复核，142 窗动作 MAE 为 0.011988 与 0.012009，37 个固定隔离读出的相似度差也尚不明确。保持原定端点和直接评测，没有提交训练或追加步数。[两项独立复核](alignment/reports/native_joint_and_scene_early_validation_20261122.json)

## 2026-11-22 背景失败按所有目标物体复核

实际复算 120 条已验收回放。v184 的 27 个背景失败中，21 个没有将任何可移动任务目标物体移动 2 cm，23 个没有在任何目标物体上形成连续三步的闭合双指接触。只看 clean 首物体的 21 个与纳入全目标物体一致。与 v119 共同失败的 23 案中，v184 有 18 案未移动目标物体。[全物体阶段](alignment/v208_query_free_background_mechanics/all_goal_subjects_20261122.json)

与固定同状态抓取前干预交叉配对 80 个已存档观测。在 21 个未移动目标的失败中，16 步处的四步平移 RMS 中位数原背景 0.11362，恢复两相机当前槽 0.02250，恢复未来噪声槽 0.08096。32 步处相同的排序。腕部 DINOv2 像素误差与仅本体和时间的中位数均为 4.91。结果定位到抓取前的当前视觉输入，控制收益仍须闭环验证。没有新增训练或计分。[同状态与失败阶段交叉复核](alignment/v208_query_free_background_mechanics/failure_phase_pregrasp_20261122.json)

原生动作流首个 Plus `7236348` 已改派至同协议合格 H100 节点，作业号和案例保留，仍排队。`7236419` 作为后续分片已登记。两条区域对照首分片也仍排队。当前 coe-ice 每用户最多 50 个已提交作业，调度器持续工作。[改派回执](alignment/v363_shared_noise_flow/development/first_plus_node_change_7236348.json) · [实时分片](alignment/v363_shared_noise_flow/development/dispatch.json)

## 2026-11-22 两种动作组合 clean 全部验收，区域对照端点完成

动作流组合与最终动作平均在相同 20 个 clean 开发案例均为 20/20。两条 H100 分片 `7236107`、`7236108` 均 `COMPLETED 0:0`，CPU 控制器已逐案验收。只读复算确认 20 个首段执行动作均有小幅差异，同物理起点和首种子，夹爪 0/160 步不同。首批两条 Plus 已提交，新增 Plus 成绩待完成。附加 CPU 逐案分析提交遇 Slurm 活跃作业数上限，仍可从现存结果复算，不影响开发控制器。没有提交训练或追加训练步数。[clean 动作核对](alignment/v363_shared_noise_flow/clean_paired_commands_20261122.json) · [Plus 调度](alignment/v363_shared_noise_flow/development/dispatch.json)

目标邻域与等权移位均完成约定的 5,000 次额外更新，含各自 16 步短测，两份权重、优化器和固定动作独立验收通过。71 条隔离 clean 示范动作 MAE 为 0.012081 与 0.012040，配对区间跨零，DINOv3 全图空间误差为 0.18828 与 0.18861。两套开发闭环已进入调度，改善与否待 120 个同案例实际评分。[区域端点复算](alignment/v351_region_array_recovery/verified_endpoint_clean_pair_15000.json)

## 2026-11-22 同步动作流互补验证与跨场景续训

冻结 v184 与背景更强的 v119 各读自己的视觉表示，在共同初始动作噪声与四个去噪步上合成速度。已有两套 140 案均验证同协议起点。H100 `7235953` 已逐值复现两个源策略的首段物理命令，独立 `7235954` 根据 142 个 clean 窗选中 v119 权重 25%。前四步动作 MAE 原生 0.0120545、流组合 0.0121358、最终动作平均 0.0121273。离线差不能代替闭环。两种组合共用权重，首个 clean 分片 `7236107`、`7236108` 已提交，后续均直接跑固定 Plus。无新增策略更新。[方法与调度](alignment/v363_shared_noise_flow/README.md) · [筛选验收](alignment/v363_shared_noise_flow/verified.json)

跨场景与同场景分别通过正式启动，已独立复算各 295 个真实累计更新。后 279 次是真实短测接续，累计 73 个相同的辅助槽按既定条件读取不同参照。原 16 条记录各自逐值匹配。[两路正式启动复核](alignment/v362_native_scene_invariance/verified_full_start_readback.json)

## 2026-11-22 原生跨场景一致性参照独立验收

旧冻结腕部配对的原生中位相似度余量为 0.026，逐图去均值后为 0.207。新对照从同一 10k 开始，用同一 clean 查询、干扰物、普通训练序列、辅助步数和损失，把冻结原生参照分别取自同一自然场景与另一场景。124 条训练示范提供 172 个精确配对，四种物体。正常动作／视频覆盖 308 条原始训练示范。只更新原生模块，参照不进入部署。H100 `7235644` 与 CPU `7235645` 已验收 213 个训练和 37 个隔离验证参照。首批两短测因验证函数导入错误在零更新退出，已核对修复并重提 `7235740`、`7235746` 及固定 5,000 步和直接 Plus 依赖。原方案和训练参照继续复用。[方法与实际调度](alignment/v362_native_scene_invariance/README.md) · [参照已验收](alignment/v362_native_scene_invariance/verified_references.json) · [恢复作业](alignment/v362_native_scene_invariance/recovery.tsv)

两条恢复短测的 H100 和独立 CPU 均已正常结束，16 次实际更新、四个同查询异参照的有效辅助槽，且两份权重、优化器、实际动作均精确恢复。正式 `7235743`、`7235748` 已各分配一块 H100 并进入启动阶段，直接闭环仍等实际端点。其他长训的现场读数为目标邻域 4,008／5,000、移位 4,092／5,000、位置与响应联合 1,231／5,000。[双短测复算](alignment/v362_native_scene_invariance/paired_smoke_readback.json)

## 2026-11-21 跨原始场景物体身份诊断完成

跨真实场景的同物体识别在 33 条隔离 clean 示范、78 个配对上完成实际验收。外部／腕部原生读入准确率为 91.1%／89.3%，DINOv2 为 60.7%／75.0%，去均值后也没有显示替代价值。此诊断没有读取 Plus，范围限四种可重复物体。没有据此启动身份对齐训练。[真实结果](alignment/v360_cross_scene_object_identity/verified.json)

区域协议 CPU 前置验收通过，独立闭环配对作业 `7235595` 已提交，等待目标邻域和等权移位两项直接评分。两组训练和联合监督均有新增落盘更新，旧 32-token 与独立动作头保持暂停。[区域闭环配对](alignment/v361_regional_closedloop_pair/README.md)

## 2026-11-21 区域中点证明腕部局部学习，联合正式训练开始

目标邻域和移位组的 2,500 步权重在已锁 78 个原始 clean 窗、48 条隔离示范上重新读取。H100 `7235556` 和独立 CPU `7235557` 完成，原始腕部任务区域的同教师误差为 0.33985 对 0.34745；移位区为 0.42487 对 0.42442。按示范计算的腕部交互区间为 −0.00914 至 −0.00689。外部交互区间跨零。两策略的直接闭环仍应按固定端点检验。[区域专属独立验收](alignment/v359_region_specificity_midpoint/verified.json)

联合位置／响应的正式 `7235412` 已从第 16 步真实接续。独立比对已落盘的前 87 条，短测 16 条逐行相同，71 个新更新、其中 17 次新联合辅助，全部符合原锁序列。三套实际训练仍只用原始 clean，评测依赖保持固定。另从已核验原始图像锁定跨真实场景同物体的 359 个训练对与 78 个隔离验证对，冻结 H100 `7235581` 已执行真实读出。这项比较检验上下文变化下是否仍能识别同一物体，暂无新控制成绩。[联合实际启动](alignment/v358_wrist_location_response/actual_full_startup_7235412.json) · [跨场景锁定测试](alignment/v360_cross_scene_object_identity/README.md)

## 2026-11-21 DINOv3 限幅完整闭环与位置／响应联合训练

DINOv3 限幅 5,000 步的全部七个分片及控制器完成。20 clean 全部成功，Plus 为 62/120，同预算原生 66/120，历史腕部 10k 72/120。光照 34/40、背景 9/40、传感器 19/40，同预算原生分别 34、12、20。独立 CPU `7233669` 完成两教师与限幅的同案四组验收。DINOv2、DINOv3 未限幅均 67/120，限幅为 64/120 与 62/120。限幅效应的教师间差异为 −1.67 百分点，按任务区间 −9.17 至 +5.00。四套都没有超过 72/120 的历史腕部策略。[完整三路逐案](alignment/v349_fixed_endpoint_progress/v3_cap_shards_0123456.json) · [四组配对](alignment/v338_dinov3_spatial_gradient_cap/factorial_paired.json)

目标区域与等权移位各达到 2,500 次追加更新。625 个辅助槽逐一配对。71 条隔离示范的动作 MAE 约为 0.012028 与 0.012038，配对区间跨零；DINOv3 全图空间度量为 0.28307 与 0.28459。此指标衡量全图，不代替区域专属或闭环效果。两组保留原 5,000 步固定端点。[中点独立验收](alignment/v351_region_array_recovery/verified_paired_midpoint_12500.json)

新位置／响应联合对齐从两条已验收路线共同的原生 5k 开始，复用两条原训练的主序列与各自 clean 标签，分别用原损失系数的一半。原动作专家与 784 接口保留。H100 `7235410` 的 16 次更新及独立验收 `7235411` 已完成，四次联合辅助均有真实记录，首次梯度进入视频 LoRA，参数、AdamW、RNG 与固定动作恢复成功。5,000 步正式 `7235412` 已获得 H100 并进入启动阶段，直接 Plus 控制器 `7235446` 等完整验收。三套 140 案历史参考通过 CPU 同案核对，正式留出保持封存。32-token 与独立动作头保持暂停。[联合方法](alignment/v358_wrist_location_response/README.md) · [短测独立通过](alignment/v358_wrist_location_response/verified_smoke.json) · [真实提交](alignment/v358_wrist_location_response/submission.tsv)

## 2026-11-21 DINOv2 限幅完整闭环及抓持阶段验收

DINOv2 限幅 5,000 次追加更新的七个评分分片和控制器均正常完成。固定 20 clean 三者均 20/20，120 Plus 的候选／同期原生／共同 10k 为 64/120、66/120、72/120。三类扰动分别 36／34／36、10／12／13、18／20／23（每类 40）。相对同期原生 2 胜 4 负，任务区间 −5.83 至 +2.50 百分点。两个背景变更均为退化。[完整逐案配对](alignment/v349_fixed_endpoint_progress/v2_cap_shards_0123456.json)

抓持阶段 H100 与独立 CPU 正常完成。20 条原始 clean 示范同次抓取的 8／32 步前块，夹爪较强冲突在共同起点为 6／3，DINOv2 10,750 为 8／5。夹爪和旋转的同示范配对区间均跨零，仍无法确认冲突集中在抓持前。分量候选本轮不短训。DINOv3 限幅 clean 20/20 已独立复算，全部六条 Plus 已分配。目标邻域与等权移位对照继续实际训练。维持原生接口与正式留出边界。[抓持阶段结果](alignment/v357_contact_stage_gradient/verified.json) · [DINOv3 clean](alignment/v349_fixed_endpoint_progress/v3_cap_shards_0.json)

## 2026-11-21 动作分量诊断完成，锁定真实抓持阶段对照

整段投影把两个点的总梯度负向数从 14/30、21/30 都降为 0/30，旋转分量仍有 14/30、17/30，夹爪仍有 9/30、19/30。低于 −0.02 的较强冲突为旋转 5/30、2/30，夹爪 6/30、12/30。候选分量投影已通过 CPU 数学与张量测试。固定的 8/30 双端点条件未达成，没有提交候选短训。已从真实原始抓持标签锁定十任务 20 条示范的同次抓取 8／32 步前窗，提交冻结诊断 `7235216` 与独立复算 `7235217`。没有新增训练或 Plus 输入。[完成的梯度诊断](alignment/v355_action_component_gradient/verified.json) · [准入结果](alignment/v356_component_safe_alignment/decision.json) · [抓持阶段](alignment/v357_contact_stage_gradient/README.md)

DINOv2 限幅的四个 Plus 分片已独立配对，候选／同预算原生／共同 10k 为 54/80、57/80、58/80。相同 28 个背景案例为 10/28、12/28、13/28。三者 clean 都为 20/20。DINOv3 限幅的 clean 也已验收 20/20，六个 Plus 分片已提交，其中三个满载节点上的待运行作业改派至同协议合格节点。抓持阶段诊断已产生实际同示范梯度。[DINOv2 已验收部分](alignment/v349_fixed_endpoint_progress/v2_cap_shards_01345.json) · [DINOv3 调度](alignment/v338_dinov3_spatial_gradient_cap/development/dispatch.json) · [DINOv3 节点变更](alignment/v338_dinov3_spatial_gradient_cap/development/pending_node_updates_20261121.tsv)

## 2026-11-21 限幅闭环分片全部分配，动作分量诊断开始计算

为三个尚未开始且原 H100 节点已满的 DINOv2 限幅评分分片改派同渲染协议合格节点。保留原作业、评分和案例。六个 Plus 分片均已实际获得分配，DINOv3 限幅的 clean 也已启动。动作分量诊断已读到真实 H100 的原生 decoder 梯度。把平移、旋转和夹爪分别保护的候选已通过 CPU 数学与张量预检，诊断验收后才决定是否进行真实短测。[节点变更](alignment/v335_spatial_video_gradient_cap/development/pending_node_updates_20261121.tsv) · [分量候选](alignment/v356_component_safe_alignment/README.md)

## 2026-11-21 投影完整闭环与抓取前复放已验收

整段动作梯度投影完成固定 20 clean 和 120 Plus。投影／普通限幅／同期原生／共同 10k 的 clean 为 20/20、20/20、19/20、20/20，Plus 为 64/120、62/120、64/120、72/120。投影相对同期原生四胜四负，任务区间 −5.0 至 +5.0 百分点。背景为 9/40 对 11/40，且首块旋转敏感度接近。结束扩展整段投影。[完整四路](alignment/v345_action_projection_trial/development/verified_four_arm_750.json) · [首块配对](alignment/v354_first_action_matched_series/projection.json)

抓取前两片 H100 与独立审计均完成。同背景对照在接触前 16 步，DINOv2 的旋转差 0.02266，高于同期原生 0.02020，DINOv3 0.02121 的配对差区间跨零。两教师的夹爪命令变化反而更少，命令一致性与任务完成需分别判断。新固定诊断 `7235023`／`7235024` 只用 30 个原始训练窗，将原生损失拆成真实执行前八步的平移、旋转、夹爪及后续时域。CPU 分解已通过，本项零新训练和闭环。[抓取前验收](alignment/v353_pregrasp_rotation_transfer/verified.json) · [分量诊断](alignment/v355_action_component_gradient/README.md)

DINOv3 限幅完成 5,000 次追加更新并已独立恢复。相对同期原生，空间误差 0.14583 对 0.36260，离线动作 MAE 0.01239 对 0.01206。DINOv2 限幅同期的固定 clean 已验收为 20/20，六条 Plus 分片已提交。两份限幅权重归档预估均超过 400 GB，暂保留在个人区供闭环读取。目标区域和移位两组继续原 5,000 步实训。原生 784 保持，32-token 与独立动作头暂停，正式留出封存。[DINOv3 训练恢复](alignment/v338_dinov3_spatial_gradient_cap/verified.json) · [DINOv3 容量回执](alignment/v338_dinov3_spatial_gradient_cap/archive_receipt.json) · [DINOv2 固定开发评测](alignment/v335_spatial_video_gradient_cap/development/dispatch.json)

## 2026-11-21 同态抓取前动作诊断

普通限幅 750 步、同期原生、共同 10k 的 420 个首动作块独立验收。40 个背景条件与各自的 clean 保持同物理和同随机数起点，旋转偏差 0.022696／0.022700／0.022506。新固定诊断会在 40 个已暴露背景开发案例距接触 32 和 16 步复放相同场景和机器人历史，比较共同 10k、原生 15k、未限幅 DINOv2 与 DINOv3 的真实规划。GPU `7234757`／`7234758`、CPU `7234759` 已提交，零附加策略训练，无新任务成功率。[首块完整配对](alignment/v354_first_action_matched_series/early_cap.json) · [抓取前实际提交](alignment/v353_pregrasp_rotation_transfer/README.md)

投影 750 步有三条尚未开始的 Plus 分片遇到绑定节点保留，已按同渲染资格改派，保留作业编号和案例。[节点调整](alignment/v345_action_projection_trial/development/plus_node_updates.txt)

投影首个 Plus 分片（编号 4）已逐案核验，投影／普通限幅／同期原生／共同 10k 为 12/20、11/20、10/20、12/20。对应背景分别 1/8、2/8、1/8、1/8。本批不足以判断整体收益。[四路部分配对](alignment/v345_action_projection_trial/development/independent_projection_shards_04.json)

未限幅 DINOv3 全部 120 案已独立复算。DINOv3 67/120、同期原生 66/120、共同 10k 72/120。两种未限幅教师同为 67/120，DINOv3 光照多 2 案、背景少 2 案。DINOv2 限幅 5,000 步端点已验收，空间误差比同预算原生低 38.1%，动作误差高 3.69%，待固定闭环成绩。[DINOv3 全量](alignment/v349_fixed_endpoint_progress/v3_shards_0123456.json) · [DINOv2 限幅固定端点](alignment/v335_spatial_video_gradient_cap/verified.json)

投影已有 60 个实际 Plus 配对，投影／普通限幅／同期原生／共同 10k 为 25/60、24/60、24/60、27/60，背景为 1/24、3/24、3/24、3/24。DINOv3 的首块背景旋转敏感度低于 DINOv2，背景闭环反而少 2 案，首动作排序与任务排序不同。抓取前分片 0 已逐值重现历史共同 10k 动作，分片 1 已分配。DINOv2 限幅 5,000 步从个人区验收权重继续，避免团队盘超额。[投影 60 案](alignment/v345_action_projection_trial/development/independent_projection_shards_0346.json) · [首动作教师差异](alignment/v354_first_action_matched_series/teacher_at_reset.json) · [团队盘回执](alignment/v335_spatial_video_gradient_cap/archive_receipt.json)

## 2026-11-21 区域恢复进入实训，首动作同状态核验

区域 5,000 步两组首次在数组编号检查失败，新增优化均为零。用 Slurm 的显示号及原始目录号对应关系修复，保留原计划及短测参数。恢复 `7234594`／`7234598` 已产生真实更新。[恢复链及证据](alignment/v351_region_array_recovery/README.md)

投影 750 步 clean 20/20，Plus 六个分片按原清单提交。未限幅 DINOv3 5,000 步已审计的 80 个 Plus 为 46/80，同预算原生 47/80，共同 10k 51/80。DINOv2 全量结果另做了 420 个首动作块的 CPU 复读，120 个固定 Plus 与 clean 保持同状态和噪声。对背景扰动，候选的首块旋转偏差 0.03026，高于同期原生 0.02263，配对差区间 0.00446 至 0.01104。该分析只涉及最初一次规划。[DINOv3 部分结果](alignment/v349_fixed_endpoint_progress/v3_shards_02345.json) · [投影固定 clean](alignment/v345_action_projection_trial/development/action_projection/verified_shard0.json) · [实际动作敏感度](alignment/v352_initial_action_visual_sensitivity/verified.json)

未限幅 DINOv3 已审计到 100 条 Plus，候选／同预算原生／共同 10k 为 51/100、49/100、54/100，背景三组均 5/32。最后一个分片 `7234461` 已在合格节点运行。两条区域恢复已独立验收至累计 123／135 步。[100 案逐例结果](alignment/v349_fixed_endpoint_progress/v3_shards_023456.json) · [恢复首批日志审计](alignment/v351_region_array_recovery/verified_prefix_at_recovery.json)

## 2026-11-21 任务物体邻域配对训练与固定端点最新 Plus

原生 784 上的新 DINOv3 配对干预已锁定并分配 H100。目标邻域与等权移位共享主序列 308 条原始 clean 示范、附加精确序列 277 条示范中的 1,229 个不同窗口、同一教师、梯度投影及限幅。数组 `7234449` 两项各运行 16 步，CPU `7234450` 完整验收。[方法和调度](alignment/v348_target_vs_displaced/README.md)

未限幅 DINOv2 固定 5,000 步已有 60 个独立验收的 Plus 案例，候选／同预算原生／共同 10k 为 31/60、31/60、35/60，背景 4/20、3/20、3/20。三组 clean 都是 20/20。这次是共同完成的分片，不是整套结果。[阶段闭环](alignment/v349_fixed_endpoint_progress/v2_shards_0234.json)

未限幅 DINOv2 固定 120 个 Plus 已全部核验，候选／同期原生／共同 10k 为 67/120、66/120、72/120。背景 13/40、12/40、13/40。相对同期原生按任务配对区间跨零。DINOv3 端点 clean 20/20，Plus 执行中。投影 750 步已验收，456/747 个辅助步发生方向投影，离线与普通限幅接近，实际 clean 评分 `7234502` 已启动。区域对照两组短测 GPU 均完成，5,000 步与直接闭环链等待独立验收。[DINOv2 全量 Plus](alignment/v349_fixed_endpoint_progress/v2_shards_0123456.json) · [DINOv3 clean](alignment/v349_fixed_endpoint_progress/v3_shards_0.json) · [投影端点](alignment/v345_action_projection_trial/verified.json) · [区域 5,000 步](alignment/v350_target_region_full/README.md)

区域短测的独立审计 `7234450` 已完成。两组各有 16 次实际更新、4 次区域辅助和 1 次投影，checkpoint 及优化器均精确恢复。两条固定 5,000 步接续 `7234505`／`7234508` 等 GPU 资源。[真实短测](alignment/v348_target_vs_displaced/verified_smoke.json) · [接续状态](alignment/v350_target_region_full/submission.tsv)

## 2026-11-21 5,000 步 clean 闭环核验与 DINOv3 目标区域对照

未限幅 DINOv2 固定 5,000 步 clean 已与同期原生及共同 10k 配对，均 20/20。虽有两倍离线动作 MAE，实际固定 clean 全部完成。把投影组原离线三项判定保留为报告，固定 750 步权重只要通过独立 checkpoint 恢复就跑直接清单，此调整在该端点产生以前完成。DINOv2 端点六个 Plus 已提交。[clean 反例](alignment/v331_current_spatial_edges/development/verified_clean_comparison.json) · [投影评测与调整](alignment/v345_action_projection_trial/README.md)

普通限幅 750 步的前 80 个 Plus 配对已验收，限幅／同期原生／共同 10k 为 45/80、47/80、53/80。DINOv3 冻结区域对照精确复用原 DINOv2 的 26 个训练窗和 78 个隔离验证窗，H100 `7234318` 已分配，CPU `7234319` 等待独立重算。无新增训练或正式留出读取。[80 案配对](alignment/v343_spatial_early_recovery/development/verified_paired_plus80.json) · [新冻结对照](alignment/v347_target_neighborhood_dinov3/README.md)

早期限幅的 120 个 Plus 配对全部验收，限幅 62/120、同期原生 64/120、共同 10k 72/120。背景 11/40、11/40、13/40。相对同期原生六胜八负，按任务区间为 −7.5 至 +5.0 pp。未限幅 DINOv3 的 5,000 步已通过独立权重恢复，离线空间误差低于同期原生 69.8%，动作 MAE 高约 46.0%，闭环等实际出分。[完整三组 Plus](alignment/v343_spatial_early_recovery/development/verified_paired_plus120.json) · [DINOv3 端点](alignment/v333_dinov3_spatial_edges/verified.json)

DINOv3 区域冻结对照已独立完成。在相同 48 条留出示范中，腕部目标邻域的逐示范平均误差降幅 DINOv2 38.9%、DINOv3 61.0%，等权移位区 53.0%、70.4%。这只衡量各自教师空间目标，未产生新闭环成绩。未限幅 DINOv3 已归档，含预留 399.923 GB，首个 clean 作业 `7234338` 实际运行。DINOv2 的六个 Plus 保持固定清单，首片 `7234299` 改派已核验节点。[区域对照](alignment/v347_target_neighborhood_dinov3/teacher_contrast.json) · [DINOv3 闭环](alignment/v333_dinov3_spatial_edges/development/dispatch.json)

## 2026-11-21 目标区域冻结诊断与四组 2,500 步验收

四组中点均已在相同的 71 条独立 clean 示范配对。DINOv2／DINOv3 的限幅动作 MAE 0.012181／0.012125，原生 0.012096，两组相对原生的差区间均跨零。各自同教师的空间误差相对起点下降 34.0%／54.3%。新冻结诊断锁定两视角精确原图配准的 26 个训练窗与 78 个独立验证窗，比较目标及近邻与同权重移位区。真实 H100 `7234190` 及独立 CPU `7234191` 已提交。本项零策略训练，不使用 Plus 输入。[完整中点比较](alignment/v342_spatial_early_factorial/all_arms_2500.json) · [目标区域诊断](alignment/v346_target_neighborhood_alignment/README.md)

未限幅 DINOv2 5,000 步终点归档完成，含在途预留为 399.832 GB。clean 分片 `7234159` 与早期三条未开始的 Plus 尾片改到通过同协议的 H100，保留编号。投影短测恢复 `7233853` 已分配，750 步对照依然等其实际独立验收。[归档](alignment/v331_current_spatial_edges/archive_receipt.json) · [评测作业迁移](alignment/v343_spatial_early_recovery/node_updates_remaining.txt)

原生接口梯度投影 16 步已通过独立审计，13 个辅助步中有 5 步触发投影，保留同一 25% 范数限幅。普通限幅 750 步的前 60 个 Plus 配对完成，限幅 34/60、同期原生 37/60、共同 10k 41/60。三个扰动各完成 20 案，背景三组为 7/20、8/20、10/20。[投影短测](alignment/v344_action_safe_spatial/verified_smoke.json) · [60 个 Plus](alignment/v343_spatial_early_recovery/development/verified_paired_plus60.json)

目标邻域冻结诊断 H100 和独立 CPU 已完成。48 条留出示范上，腕部目标邻域 loss 0.5127→0.3090，等权移位区 0.6179→0.2846，目标邻域改善幅度较小。外部视角的差异方向相反且量级小。26 个原始训练窗上，目标区域项在 17 案仍与动作方向冲突。此次无策略更新和 Plus 新评分。另一个投影候选已从短测实际恢复继续实训，未限幅 DINOv2 的正式 clean 分片也已产生真实闭环。[区域证据](alignment/v346_target_neighborhood_alignment/verified.json) · [投影实训](alignment/v345_action_projection_trial/GPU_7233971/updates.jsonl) · [端点评测](alignment/v331_current_spatial_edges/development/dispatch.json)

## 2026-11-21 动作方向投影锁定同预算，早期 Plus 分片继续

动作投影的固定 750 步对照已锁定同一初始 checkpoint、优化器、原生 784 接口和前 750 个原始 clean 更新，覆盖 308 条训练示范。GPU `7233971` 等 16 步 smoke 和独立审计成功再精确恢复，端点核验 `7233972` 与直接 Plus 控制器 `7233981` 等依赖。直接评测只由 142 窗的独立 clean 动作及空间门槛准入，复用早期原生与普通限幅的固定评测。正式留出、32-token 与新动作头的状态沿原约束。[实际提交与方法](alignment/v345_action_projection_trial/README.md)

750 步前两个共同 Plus 分片 40 案已验收，限幅／同期原生／共同 10k 为 23/40、25/40、29/40，背景三者为 6/12、6/12、8/12。首分片的限幅新增背景失败，实际录像显示差异出现在第二个物体的抓取与搬运。2,500 步限幅验证中空间 loss 相对共同起点降低 34.0%，动作 MAE 比同期原生高 0.70%，配对区间跨零。早期 Plus 分片不能代表完整开发集，长训中点目前也只有离线读出。[40 案配对](alignment/v343_spatial_early_recovery/development/verified_paired_plus40.json) · [背景失败](alignment/v343_spatial_early_recovery/development/paired_background_case_readback/README.md) · [2,500 步限幅中点](alignment/v335_spatial_video_gradient_cap/verified_stage_12500.json)

首个未限幅 DINOv2 的 5,000 步 GPU 和独立 CPU 已完成，优化器及动作恢复通过。与同预算原生相比，空间 loss 0.1994 对 0.4299，动作 MAE 0.02413 对 0.01206。固定闭环控制器走已修正的路由接续，端点暂未报告闭环成绩。[5,000 步端点验收](alignment/v331_current_spatial_edges/verified.json)

## 2026-11-21 动作方向投影短验证与早期闭环

从存量实际梯度复算，视频 LoRA 辅助项在固定 AdamW 方差近似下与动作下降方向冲突的窗为起点 14/30、未限幅 750 步后 21/30。25% 范数限幅保留这部分方向。新 DINOv2 对照仅在同一 25% 限幅之前投影掉冲突方向，复用原生 784、动作头与原始 clean 输入。四个 CPU 用例已通过，锁定 16 个实际更新和独立恢复审计，GPU `7233830`、CPU `7233831` 已提交。暂无新闭环成绩或该方法长训。32-token 与新动作头继续暂停。[新方法和实际提交](alignment/v344_action_safe_spatial/README.md)

750 步早期 clean 已完整验收，DINOv2 限幅 20/20、同期原生 19/20。唯一变化 `clean_t02_i08` 为 230 步成功对 520 步超时，共同 10k 起点曾成功。已按相同清单提交两组各 120 个 Plus 案。新梯度投影 smoke 首节点 CUDA 初始化失败，无模型加载或优化更新，按同一计划由 `7233853` 恢复，独立 `7233854` 等待成功。[全部 clean 配对](alignment/v343_spatial_early_recovery/development/verified_paired_clean20.json) · [Plus 调度](alignment/v343_spatial_early_recovery/development/dispatch.json) · [短验证恢复](alignment/v344_action_safe_spatial/recovery_submission.txt)

## 2026-11-21 四组同预算空间对齐核验，首个闭环入口恢复

同一原生 10k、同样的 750 个原始 clean 更新。以 71 条独立示范的 142 窗配对原生重放，DINOv2／DINOv3 未限幅全段动作误差分别高 16.62%／21.70%，限幅后分别低 0.49%／0.24%，后两者区间跨零。限幅组仍学到了同教师空间信号，误差分别低 11.72%／17.27%，其中主要变化在腕部。未限幅 DINOv2 到 2,500 步同期动作误差高 31.7%。这些是离线动作误差与表示误差。[四组逐相机配对](alignment/v342_spatial_early_factorial/verified.json) · [2,500 步验收](alignment/v331_current_spatial_edges/verified_stage_12500.json)

DINOv2 限幅早期组通过预先固定的独立 clean 门槛，锁定与同期原生各 20 clean 和 120 Plus。首次 GPU `7233724` 因标识含数字被占用锁拒绝，当时没有策略动作。恢复 `7233748` 只更换评测标识，重新核对同权重与案例。独立的四组 5,000 步评测还修复了下发脚本指向训练入口的问题，旧等待任务已取消且未产生 rollout，现从各自真实训练审计接续。32-token 和新动作头保持暂停。本轮新增训练提交为零，正式留出封存。[早期闭环恢复](alignment/v343_spatial_early_recovery/README.md) · [端点路由](alignment/v340_spatial_eval_routing/README.md)

恢复后的 H100 `7233753`／`7233754` 均开始实际动作评分。独立核验的首两个相同 clean 起点两组均成功，暂无新 Plus 结果。未限幅 DINOv3 的 2,500 步动作 MAE 为 0.014504（同期原生 0.012096），好于该阶段 DINOv2，仍高于原生。[首两个闭环案例](alignment/v343_spatial_early_recovery/development/first_two_clean_independently_checked.json) · [中点配对](alignment/v342_spatial_early_factorial/uncapped_2500.json)

## 2026-11-21 用户请求复核 32-token clean 回归，续训暂停

重新核对同权重的 20 个逐案结果、76 个验证原件的哈希和 6,346 个完整动作块的既有规划／执行匹配记录。无对齐 20k 同权重只恢复原生 H17 的 784 视觉 tokens，clean 5/20 → 20/20，15 条败转胜。三个学习版在 20k 的持出动作 FM 为原生 warm 基线的 14.10–14.79 倍。相同起点下，32 版首条平移和旋转动作 20/20 改变，夹爪指令均相同。执行首八步的平移命令差在这 15 条失败和 5 条成功中的中位数分别为 0.08635 和 0.08567，范围重叠，现有样本无法用首段偏差大小判断任务成败。

同权重冻结探针中，给学习版 32 匹配原生 RMS 反而加重动作误差。保留 784 个位置时，单独粗化空间或替换独立未来噪声槽也会加重误差。旧 32 只训练动作头里的 Q/V LoRA 与其他分支参数。此前完整动作头的固定输入 512 步短训仍有验证进展，选定的参考初始化模型在 20 条有效 clean 中全部超时。首段执行、恢复和有限输入上的训练／推理模式检查未发现足以解释回归的故障。本次仅用存量证据，无新增训练更新、评测或 GPU 提交，32-token 和独立新动作头保持暂停。[同权重逐案](alignment/v69_native_regression/paired_clean_results.csv) · [首八步命令](alignment/clean_interface_diagnosis_20261118/first_executed_actions_20261120.csv) · [冻结探针](alignment/v304_memory_failure_isolation/README.md) · [全头短训](alignment/v87_input_recovery/clean_diagnosis_conclusion.md)

## 2026-11-21 末端残差完整结案，空间对齐补齐两种教师与两种梯度

DINOv3 加限幅已完成 16 个实际 smoke 更新并通过恢复，正式 `7233490` 已确认接续。预抓取冻结诊断八十对已完成独立验收，16 步前全图的相对背景漂移，外部 v2/v3 为 0.813/0.351，腕部 0.621/0.386；目标附近的差距明显更小。按精确帧做了 clean 掩码覆盖复核，标注库 3,701 训练窗、817 独立验证窗，但与原 5,000 个主更新实际只重合 222 次。后续目标区域对照需用独立且匹配的辅助批次。未把教师结果当作闭环成绩。[预抓取验收](alignment/v337_spatial_pregrasp_transfer/verified.json) · [第四组实训](alignment/v338_dinov3_spatial_gradient_cap/README.md) · [原始掩码覆盖](alignment/v339_target_edge_coverage/verified.json)

末端残差 20 clean 和 120 Plus 已验收。三套 clean 均 20/20，残差／同预算原生／共同 10k 的 Plus 分别 59/120、66/120、72/120，相对同预算原生 4 改善、11 退化。结束残差路线的扩展。[完整配对](alignment/v288_residual_release_policy/development/matched_results.json)

DINOv3 的 750 步已验收，空间损失 0.36136→0.17517，动作 MAE 相对共同 10k 0.01205→0.01459。原生 750 步参照恢复作业 `7233434` 运行，初次 CUDA 失败在加载前、无训练。DINOv3 与相同 25% 视频梯度限幅的组合 `7233489` 及后续已提交，对四臂冻结清单做独立配对 `7233495`。实际抓取前的冻结教师比较 `7233470`／`7233471` 已开始旧状态重放，拟合仍只使用原始 clean，不读取正式留出。[DINOv3 早期](alignment/v333_dinov3_spatial_edges/verified_stage_10750.json) · [同期原生](alignment/v336_spatial_matched_750/README.md) · [四臂对照](alignment/v338_dinov3_spatial_gradient_cap/README.md) · [冻结诊断](alignment/v337_spatial_pregrasp_transfer/README.md)

## 2026-11-21 梯度失衡已验收，视频 LoRA 单组限幅对照已提交

限幅 smoke `7233341` 已正常结束，16 次实际更新、13 次有效限幅全部独立核验。首个辅助更新的视频梯度 0.07384→0.00423，对应普通梯度 0.01690；参数、优化器和动作精确恢复。正式训练 `7233342` 已分配。另两组最新独立读取分别为 DINOv2 1,452 步、DINOv3 539 步。三套新训练均尚无闭环结果。[真实限幅更新](alignment/v335_spatial_video_gradient_cap/GPU_7233341_smoke/updates.jsonl)

冻结诊断 `7233281` 与 CPU `7233282` 正常完成 60 条原始 clean 梯度记录。原加权空间梯度在视频 LoRA 相对普通动作加视频的范数中位为 7.60 倍、750 步后 2.29 倍。750 步端点有 23/30 个窗与普通梯度夹角为负。桥接层中位低于 0.05。按证据新增 v335，从同一 10k 起点只把视频 LoRA 的辅助梯度限制在每步普通梯度的 25%。桥接层、DINOv2、5,000 次主窗口及直接评测保持相同。CPU 预检与独立清单配对完成，H100 smoke `7233341` 及后续训练、验收和直接闭环已在 Slurm。两组无此限幅的原分支保留运行，读取见 DINOv2 1,322 步、DINOv3 410 步。Plus 未进入训练，正式留出未使用。[梯度独立验收](alignment/v334_spatial_gradient_check/verified.json) · [限幅分支](alignment/v335_spatial_video_gradient_cap/README.md)

末端残差的 100 个完整分片案例中成功 57，等预算原生 64，10k 起点 69。最后 20 个在既有作业 `7233291` 中继续真实执行。[分片目录](alignment/v288_residual_release_policy/development)

## 2026-11-21 空间目标在持出集学到，动作误差上升，DINOv3 接续实训

v331 的实际 750 步检查点已验哈希，覆盖 308 条训练示范。71 条独立示范的 142 窗上，空间损失 0.42899→0.28969，动作 MAE 0.01205→0.01398，首四步 0.01205→0.01369。比较对象为共同起点，中间步暂无同预算原生参照。梯度诊断 `7233281` 已运行，将检查 30 个原始 clean 窗在初始、当前两个端点的实际参数梯度，不更新权重。DINOv3 smoke `7233231` 已独立核验 16 次真实更新和精确恢复，两个教师起点的 142 个实际动作验证逐值相同。观察到 v331/v333 分别真实更新 1,068/160 次。两教师端点的直接闭环均等待训练验收，正式留出未使用。[DINOv2 持出记录](alignment/v331_current_spatial_edges/verified_stage_10750.json) · [DINOv3 实际恢复](alignment/v333_dinov3_spatial_edges/GPU_7233231_smoke/completed.json) · [梯度诊断](alignment/v334_spatial_gradient_check/README.md)

## 2026-11-21 两套冻结教师稳定性验收，DINOv3 训练对照已提交

`7233186`／`7233187` 与独立 CPU `7233188` 均已完成。40 个已暴露背景案例上，相对于同任务不同 clean 初态，空间差分的扰动比值中位数从 DINOv2 到 DINOv3，外部 0.955→0.484，腕部 0.668→0.366。两套教师都在 71/71 条原始隔离示范中区分近帧与远帧。冻测没有拟合，结论限于观察表征。基于该差异，新增 v333 保留 v331 的作用层、窗口、优化器起点、损失形式与权重规则，只有训练教师更换；已提交两组独立训练与完整配对。DINOv2 的 750、2,500 步独立读出已由 CPU `7233192` 实际监看。[冻结证据](alignment/v332_spatial_teacher_transfer/verified.json) · [新对照与作业](alignment/v333_dinov3_spatial_edges/README.md)

末端残差已有 76 个有效 Plus 逐案核验，41/76；同预算原生 48/76，共同起点 53/76。固定 clean 三套均为 20/20。剩余分片继续原队列。[实际分片复核](alignment/v292_capacity_recovery/residual_prefix_096.json)

## 2026-11-21 两相机当前空间差分对齐已进入 H100 smoke

正式训练 `7233041` 已进入优化，独立核对 71 条验证示范的 142 个动作窗与原生起点逐值相同。已确认首 16 步复原且随后执行了 23 次新更新，合计 39/5,000。验收、归档及固定开发闭环继续依赖终点。[运行期实测](alignment/v331_current_spatial_edges/GPU_7233041_full/updates.jsonl)

H100 `7233040` 实际完成 16 更新，空间项参与 13 次。首四次普通动作和视频损失逐值匹配同预算原生，首次空间项加权梯度 0.07384 进入视频 LoRA，在八层直接覆盖两相机的全部当前格，未来槽直接梯度为零。更新记录和 90,754,373 B 恢复文件均已核验哈希，优化器与动作恢复精确。完整训练 `7233041` 已分配。11 窗 smoke 的空间损失 0.42695→0.42538、动作 MAE 0.01217→0.01224，仅作连线检查。[真实更新与恢复](alignment/v331_current_spatial_edges/README.md)

复用原生 784 和动作实际读取的八层特征，冻结 DINOv2 只为原始 clean 当前帧生成两相机的空间差分监督。FP32 CPU 测试核验了全图偏移与尺度不变性、未来槽无直接梯度、教师无梯度。新训练锁定全部 308 条原始 clean 示范及 142 个隔离验证窗，与旧原生 15k 对照逐步复用 5,000 个动作窗口和原随机数。H100 `7233040` 已分配，正式训练 `7233041` 依赖 16 步实际权重和优化器恢复，CPU 验收 `7233042`、团队盘端点归档 `7233069` 与 20 clean／120 Plus 直接闭环 `7233070` 已提交。静态核对了既有两份基线的全部 140 个配对起点。目前无新闭环成绩，不改变 32-token 暂停或正式留出边界。[方法和调度](alignment/v331_current_spatial_edges/README.md)

## 2026-11-21 校准与直接混合三方完整验收

背景分量诊断已完成全部 80 对，独立验收 `7232862` 成功。空间恢复与均值恢复的首段平移 RMS 中位，16 步为 0.04451 对 0.06297，32 步为 0.06656 对 0.08883，任务配对区间在两时距均支持空间分量影响较大。完整当前槽恢复还可进一步降至 0.01776、0.02853。停止尝试单独整图均值修正，继续针对当前槽空间结构寻找 clean-only 对齐。本项无训练或新增计分轨迹。[冻结分量验收](alignment/v330_current_background_components/verified.json)

独立 CPU `7232472` 正常完成，三个策略各 140 个相同案例，全部 clean 20/20。固定 Plus 原生／直接混合／校准为 72/120、68/120、65/120。背景为 13/40、11/40、9/40。校准较原生 3 改善、10 退化，按任务配对区间为 −11.67 至 −0.83 个百分点。较直接混合 6 改善、9 退化，区间跨零。两种固定混合均未缩小 clean 与 Plus 的差距。旧控制器汇总模块的日志依赖错误不影响已经独立验收的分片。停止该固定混合设计的扩展，不使用正式留出。冻结背景恢复 `7232860`／`7232861` 已真实运行，首片进入动作测量。[完整配对](alignment/v327_calibrated_wrist_memory/development/paired_calibrated_raw_v184.json) · [背景诊断](alignment/v330_current_background_components/README.md)

## 2026-11-21 校准 Plus 恢复、共同案例验收及背景分量诊断

直接混合的七片全部完成独立验收，固定 clean 20/20、Plus 68/120，原生 v184 为 20/20、72/120。5 改善、9 退化。只在报告模块发现遗留的空间先验日志依赖，复核脚本使用已有 140 条评分重建配对。校准和直接混合已共同验收 90 个 Plus，原生／直接／校准 55/90、52/90、49/90。冻结背景首两个作业在首个动作前的指纹初始化出错，原始记录已保留，CPU 已验证修复，同案例恢复 `7232860`／`7232861` 已提交。[直接混合最终](alignment/v327_calibrated_wrist_memory/development/paired_raw_v184.json) · [90 案](alignment/v327_calibrated_wrist_memory/development/verified_prefix_110_110_140.json) · [诊断恢复](alignment/v330_current_background_components/README.md)

校准的 `7232545`／`7232546` 在渲染像素检查失败，零动作、零评分。恢复控制器 `7232746` 保留所有已有有效结果并只重排这两片，`7232747`／`7232748` 均已分配。三方汇总依赖两组完整独立验收。75 个共同 Plus 案例中，原生／直接混合／校准分别为 45/75、42/75、39/75。校准对直接混合 4 改善、7 退化。三套在固定 clean 均为 20/20。[共同案例](alignment/v327_calibrated_wrist_memory/development/verified_prefix_095_100_128.json) · [恢复记录](alignment/v327_calibrated_wrist_memory/development/dispatch.json)

首段动作回放已完整验收，120 个 Plus 同起点未显示校准比同占比直接混合或原生更稳定。新冻结背景诊断 `7232805`／`7232806` 已实际分配，只在相同的 80 个抓取前旧案例对上分开测量每相机通道均值与空间变化，审计 `7232807` 等待结果。本轮没有新增策略训练。32-token 暂停，正式留出未使用。[首段动作](alignment/v329_calibration_same_state/verified.json) · [背景诊断](alignment/v330_current_background_components/README.md)

## 2026-11-21 校准与同占比直接混合均完成 clean，Plus 已执行

两个 35% 策略的固定 20 个 clean 均独立验收为 20/20。与原生对照的 60 个首动作块逐例核对哈希、同物理起点和随机种子。两臂每条首段动作均改变，首段夹爪指令一致。两组全部 12 个固定 Plus 分片均已提交，四个校准分片及四个直接混合分片在原请求节点暂不可用时已移动到合格 H100。团队盘校准文件与私有文件哈希一致，含承诺为 399.712 GB。额外已提交 `7232492`／`7232493` 对全部 120 个既有 Plus 同状态起点重算冻结动作，无新增策略更新或新闭环。[clean 实际动作](alignment/v327_calibrated_wrist_memory/development/verified_clean_initial_actions.json) · [校准调度](alignment/v327_calibrated_wrist_memory/development/dispatch.json) · [同占比对照](alignment/v327_calibrated_wrist_memory/raw_control/development/dispatch.json) · [冻结同状态诊断](alignment/v329_calibration_same_state/README.md)

## 2026-11-21 当前腕部的跨权重表示校准开始真实 clean 拟合

直接 donor 腕部换入的 clean 前四步动作误差增加 26%–49%。根据已验证的当前槽敏感性，固定八个实际读取层的当前腕部，使用全部 308 原始 clean 训练示范的对应位置拟合低秩正交坐标变换。H100 `7232329` 已完成首批真实样本；CPU `7232330` 和只在合格后运行真实闭环的 `7232346` 已提交。按 71 条隔离示范比较原生与四个校准／未校准相同比例；Plus 不进入拟合或配置选择。没有新增策略权重更新或计分 rollout。[校准、规则与作业](alignment/v327_calibrated_wrist_memory/README.md)

末端释放与等预算原生已完成全部固定开发协议。双方 clean 均 20/20，Plus 均 66/120，配对 4 改善、4 退化。光照 34/40 各，背景 11/40 对 12/40，传感器 21/40 对 20/40。共同起点 10k 为 72/120。相同八个分歧的物理阶段检查重用四个完整原生轨迹，只准备重放现缺十二条。[末端完整验收](alignment/v285_release_policy/development/matched_results.json) · [分歧阶段检查](alignment/v328_release_physics_readback/README.md)

原始 clean 308 示范的拟合及 142 个独立 clean 窗均通过 CPU 复核。腕部表示配对 RMS 47.85 → 24.68。前四步 MAE 原生 0.01188、35% 直接混合 0.01215、35% 校准混合 0.01207。35% 为通过预锁门槛的最大校准比例，同占比无校准也通过。已提交原协议的两个真实 clean 闭环 `7232430`、`7232446`，每个至少 19/20 后才进入相同固定 Plus。教师及策略的权重未更新。归档变换的共享额度准入 `7232447` 已提交。[离线独立核验](alignment/v327_calibrated_wrist_memory/verified.json) · [开始闭环](alignment/v327_calibrated_wrist_memory/README.md)

末端释放八个分歧的物理阶段已经完成独立验收。八个失败侧都抓稳参考物体并移动超过 2 cm。末端候选四个失败中有两个曾达成对应的目标谓词、之后任务未完成；匹配原生四个失败均未达成首件参考物体的目标谓词。复用了四条完全相同的原生 trace，实际复现其余十二条命令流。校准两臂的三方终结汇总 `7232472` 已真实提交。[物理阶段](alignment/v328_release_physics_readback/verified.json) · [配对调度](alignment/v327_calibrated_wrist_memory/pair_submission.txt)

## 2026-11-21 原生时间槽背景干预与已训练腕部策略互补性

40 个旧背景按 16／32 步提前量诊断，分别替换原动作读入的等量当前／未来槽及相机。初次因旧参数指纹无法在冻结后使用而在产生分数前停止，原代码和 Slurm 记录保留。CPU 已复现并修正，H100 `7232157`／`7232158` 已实际进入冻结动作测量。v119 腕部变化加权 20k 在同 40 个背景为 17/40，v184 13/40，四胜零负；其它两个类别各少 6 个成功。复用两份 clean-only 权重的腕部特征组合进入 142 窗独立 clean 资格检查 `7232181`。无新策略更新。末端释放已验收 83 个 Plus 为 49/83 对同预算 50/83 和共同起点 55/83，剩余按旧方案。[时间槽对照](alignment/v325_temporal_background_causality/README.md) · [权重组合](alignment/v326_native_wrist_checkpoint_mix/README.md) · [末端配对](alignment/v292_capacity_recovery/release_prefix_103.json)

时间槽的 80 个配对和腕部 donor 的 4 个独有成功轨迹均已验收。前 16 步原背景 RMS 0.07096，仅恢复等量当前／未来两相机槽为 0.01776／0.06080；前 32 步对应 0.11082、0.02853、0.09059，两个时距的配对区间均支持当前槽影响更大。四条 donor 背景轨迹里，三个原失败案例从未稳定抓牢或移动目标壶，变化加权 donor 三案均实现抓持与位移。两原始模型的首动作已独立复现。末端释放当前固定 100 个 Plus 63/100 对同预算 64/100、共同起点 69/100，clean 三组 20/20。[动作读入因果](alignment/v325_temporal_background_causality/verified.json) · [真实物理里程碑](alignment/v326_native_wrist_checkpoint_mix/physics_verified.json) · [末端最新配对](alignment/v292_capacity_recovery/release_prefix_120.json)

冻结腕部接线的实际 142 个隔离 clean 窗已验收。直接换当前、未来、双时间腕部的首四步动作误差相对 v184 原生分别 +26.65%、+26.45%、+49.07%，全部未满足 3% 门槛。闭环控制器正常结束，候选未获评测，没有新策略更新。[冻结腕部组合评分](alignment/v326_native_wrist_checkpoint_mix/verified.json) · [未运行回执](alignment/v326_native_wrist_checkpoint_mix/development/not_run.json)

## 2026-11-21 同状态背景迁移完成，抓取位置与专家动作的关联已复核

40 个已暴露背景配对及 20 个来源 clean 的历史动作重放与冻结读出已独立验收。腕部 128 像素定位中，仅机器人状态／时间、加原生视觉、加 DINOv2 在背景对照分别为 **4.98、9.17、6.25 px**；在相同物理状态的 clean 为 4.98、3.65、3.56 px。DINOv2 相比原生在背景少 2.92 px，任务配对区间 [−5.80, −0.33]，但平均误差仍高于本体先验。外部背景依次 2.81、8.54、3.63 px。26 个旧分支共同失败背景的腕部为 5.32、9.44、5.12 px，DINOv2 相对本体的区间跨零。未增加闭环或用 Plus 拟合。[配对实测](alignment/v321_grasp_background_transfer/summary.json)

在 69 条隔离 clean 示范上，用原始训练示范的训练侧折外位置估计拟合独立动作读出，四步平移 MAE 是仅机器人状态 0.08633、真实目标位置修正 0.08311、冻结原生预测修正 0.08319、DINOv2 预测修正 0.08409。定位更准的编码器未得到更低的专家动作误差。另将腕部蒸馏、位移、完整和单峰热图四份完整评测加入已核对的六策略并集，十套在同批开发数据上仍共同失败 43/120，背景 26/40，新增四套未覆盖任何旧共同失败。只作为回顾性失败证据。[动作关联](alignment/v322_grasp_action_relevance/verified.json) · [十策略逐案](alignment/reports/native784_shared_failures_10arms_20261121.json)

教师局部上下文的原始 clean 冻结对照 `7231935` 已分配，`7231936` 等待独立核验。使用共享的 128 像素原图、观测侧估计中心及相同像素／patch 支持，比较冻结教师编码整图和局部信号。新增策略优化为零。末端释放的固定前 60 个 Plus 已验收为 33/60、等预算原生 36/60、共同起点 41/60；clean 三者各 20/20。[局部教师](alignment/v323_local_teacher_context/README.md) · [末端配对](alignment/v292_capacity_recovery/release_prefix_080.json)

局部教师已独立验收，clean 腕部位置误差 3.34 px，整图对应区域 2.96 px，未达预定门槛。后续只保留原图位置编码并排除区域外 token 的独立冻结对照 `7231996` 已分配，`7231997` 等待验收，两项均无策略训练。[位置保持对照](alignment/v324_position_preserving_teacher/README.md) · [裁剪验收](alignment/v323_local_teacher_context/verified.json)

保留绝对原图位置的控制已通过完整前向逐值复现及全部十任务独立 clean 评分。69 条示范腕部误差 3.61 px，相对整图 2.96 px 的任务配对区间为 +0.27 至 +1.13 px，未达到预定 0.5 px 门槛。两种局部路径未进入 Plus 或策略训练。当前证据指向整图上下文对 clean 读出有帮助，下一步继续筛查实际动作使用的视角信息。[原位置保持验收](alignment/v324_position_preserving_teacher/verified.json)

## 2026-11-21 腕部蒸馏完整 Plus 收齐，十任务 clean 抓取定位通过

同预算两臂的固定 20 clean 与 120 Plus 均已独立验收。腕部注意力蒸馏 clean 20/20、对照 19/20；Plus **63/120 对 65/120**，4 改善、6 退化，配对任务区间为 −8.33 至 +4.17 个百分点。光照 34/40 对 33/40、背景 11/40 对 12/40、传感器 18/40 对 20/40。完全相同案例中的历史共同起点为 72/120。保留原生 784 路径与发布动作头，不追加这轮蒸馏训练，不打开正式留出。[完整配对](alignment/v305_stereo_distillation_development/development/paired.json)

十任务原始 clean 的接触标签与相机投影通过 CPU 独立验收。308 条训练示范和 71 条隔离验证示范产生 1,913 个提前 8／16／32 步的目标窗口，约 10.1 万个原始物理帧中一帧未通过配准。固定每条示范抓取前 16 步的冻结读出，腕部本体／时间、加原生视觉、加 DINOv2 的平均定位误差依次为 6.81、4.10、3.33 像素（69 条独立可几何投影的腕部示范，128 像素坐标）。只用 clean train 拟合。定位读出还需要同物理状态的 Plus 背景迁移证据。[全量标签](alignment/v318_original_grasp_events/verified.json) · [冻结定位](alignment/v320_contact_lead_visual_probe/verified.json)

末端释放分支已有 40 个同案例 Plus，22/40 对等预算原生 24/40、原同起点 10k 的 29/40；clean 三者 20/20。新抓取定位迁移 `7231773` 已实际运行 CPU 准备，`7231774`、`7231775` 和独立复核 `7231776` 依赖锁定准备结果。复用已暴露 40 个背景与 20 个 clean 的历史动作，不新跑策略，不在团队盘写资产。[末端配对子集](alignment/v292_capacity_recovery/release_prefix_060.json) · [迁移锁定规则](alignment/v321_grasp_background_transfer/README.md)

## 2026-11-21 原生与 DINOv2 的 Plus 迁移验收，十任务抓持监督启动

同一 24 个归档 Plus 与 4 个 clean 的 674 个窗口，实际冻结推理和独立 CPU 均完成，未产生新闭环。抽屉 Plus 的开度 MAE 本体 0.1166、原生 0.2205、DINOv2 0.1314；微波炉待关 DINOv2 Brier 0.2231 优于本体 0.7789 但不及恒不触发 0.0602，阈值 0.5 仅 9/14 正窗及 129/345 负窗误报。没有将其接进控制。统一分辨率后抽屉形状退化仍在。[迁移](alignment/v317_fixture_encoder_transfer/verified.json) · [误报读回](alignment/v317_fixture_encoder_transfer/decision_readback.json)

最终对照分片 `7231417` 已进入实际评分。蒸馏共同先 100 Plus 62/100，同预算对照 63/100，4 改善、5 退化；背景 11/32 对 12/32。末端位移 clean 20/20，Plus 固定首片已执行。基于已证实主要失误在放置前，十任务 379 条原始 clean 的抓持前标签 `7231506` 已实际开始，保存未来接触标签和当前真相机标定，原训练／验证隔离保持。不新增策略训练、不打开正式留出。[蒸馏逐案](alignment/v305_stereo_distillation_development/development/verified_same_cases_120.json) · [十任务标签](alignment/v318_original_grasp_events/README.md)

## 2026-11-21 首批 60 个蒸馏 Plus，形状迁移完成，冻结权重核验通过

同批 60 Plus，蒸馏 36、原生同预算 35（3 胜 2 负）；光照 17/20 对 15/20，背景 8/20 对 9/20，传感器 11/20 各。最后三片实际分配。末端位移的旧共享准入已修复，实际含承诺 399.685 GB，首个 clean 分片已评分。[蒸馏逐例](alignment/v305_stereo_distillation_development/development/verified_same_cases_080.json) · [末端资源](alignment/v310_private_work_capacity/README.md)

只用 clean 拟合的外部形状在 24 条旧 Plus 的开度 MAE 上，微波炉 0.1957 → 0.1447，抽屉 0.1166 → 0.2294。微波炉待关阈值 0.5 在 308/345 个负窗误报，不能直接用作关合控制。冻结双教师探针修正 128px 及固定 336 参数指纹后，H100 两项均完成 256 个原始 clean 前向，独立 CPU 待运行。本轮没有新的策略训练或正式留出。[迁移与误报](alignment/v314_fixture_shape_ood_transfer/paired_transfer_readback.json) · [完整真实提取](alignment/v316_frozen_fixture_probe_integrity/README.md)

独立 CPU `7231356` 已完成冻结读出。当前开度绝对误差（本体／原生／DINOv2）微波炉 0.1532／0.0763／0.1042，抽屉 0.0968／0.0498／0.0397。两种视觉的待关读出也优于同 clean 本体基线。DINOv2 对预测未来 16 步关合没有一致收益；现有 ood 形状误报及混合结果不足以发布新控制。原生和 DINOv2 的 OOD 表示读出尚无结果。[完整冻结读出](alignment/v311_fixture_stage_visual_readout/verified.json)

## 2026-11-21 外部相机形状读出验收与 Plus 迁移

同一批原始 clean 训练／隔离验证中，形状推断关节开度 MAE 微波炉 0.1532 → 0.0814，抽屉 0.0968 → 0.0429，两个配对区间均低于零。抽屉待关状态 Brier 0.0879 → 0.0303，未来 16 步关合的两项目区间均跨零。v314 CPU 在已存 24 Plus、4 clean 录像上做冻结迁移，大部分首批输出已通过时间及物理谓词复现，无新评分。既有 v184 14 个装置任务失败均在成功放置前。[clean 形状](alignment/v313_fixture_shape_readout/verified.json) · [Plus 迁移](alignment/v314_fixture_shape_ood_transfer/README.md) · [既有阶段范围](alignment/v266_fixture_ood_stage_audit/verified.json)

DINOv2 旧探针 256px 断言不兼容原档 128px，冻结模型和原路线先通过，其后报错。恢复已通过 128／256 两种 CPU 测试，沿用原始帧和同一教师 resize，H100 `7231301` 已分配。两个扩展零动作渲染检查均未打开政策评分，一个为画面差异，一个为 CUDA 启动；默认闭环保持严格起点条件。几何分支改用已核验可用节点的 4 核资源，首片 `7231131` 已调度。没有增加策略训练或打开正式留出。[教师恢复](alignment/v315_raw_camera_probe_recovery/README.md) · [几何调度](alignment/v310_private_work_capacity/release_clean_route_20261121_1752.txt)

## 2026-11-21 尾段监督全量验证，完整热图最终与蒸馏首片

完整热图两臂全部验收。正确／错位／同权重原生 clean 均为 20/20，开发 Plus 为 65/120、67/120、72/120。正确对错位 1 改善、3 退化，区间跨零。腕部蒸馏首个同案例 Plus 为 16/20 对 17/20，差一条背景案例，剩余分片仍等待或运行。本轮未做新策略训练或正式留出。[完整热图](alignment/v300_soft_stereo_closed_loop/development/paired_correct_vs_misplaced.json) · [蒸馏首片](alignment/v305_stereo_distillation_development/development/verified_same_cases_040.json)

同一原始 clean HDF5 的下一物理状态修复历史尾段配准问题。全部 69 示范的 8,763 个物理采样通过阈值，原 56 train / 13 validation 均有可验证的放置后关合窗口。微波炉正窗 288/74，抽屉 288/71。v311 固定比较本体／时钟、原生动作读取和 DINOv2，真实 CPU 已分配，只提取冻结特征，暂无读出结论。共享盘写入继续做实际 400 GB 预留核对，恢复后的末端及残差仍待直接评测。[新标签](alignment/v309_clean_fixture_label_pool/verified.json) · [冻结读出](alignment/v311_fixture_stage_visual_readout/README.md) · [共享容量恢复](alignment/v310_private_work_capacity/README.md)

## 2026-11-21 首对腕部蒸馏 Plus 执行，位移失败复现和尾段监督检查

腕部蒸馏首对 Plus `7230845`／`7230846` 保留原作业和条件，利用合格节点 4 核空位，均已通过起点及恢复并写真实评分。该分片待独立验收，暂无完整 Plus。完整热图 100 个共同 Plus 已验收，正确 53、错位 56、同权重原生 60，正确相对错位 0 胜 3 负。最后一个正确热图片已实际分配。[调度](alignment/v305_stereo_distillation_development/development/pending_cpu_routes_20261121_1726.txt) · [100 案](alignment/v300_soft_stereo_closed_loop/development/verified_same_cases_120.json)

物体位移九个分歧的十八条原动作回放全部与原成绩一致。候选六个退化例均抓稳且首物超过 2 cm。三例放好黑碗后没关抽屉，一例漏第二个壶，另两例首件放置未达成。CPU `7230983` 已运行同一原始 clean 示范 XML、状态和观测的尾段配准，使用保留的训练／验证隔离，不新增策略训练。旧下游汇总因存储计费收到单个 checkpoint 文件而失败，现补充单文件测试与重连依赖；原位移全部 140 案不重复。[独立重放](alignment/v306_object_alignment_replay/verified.json) · [尾段检查](alignment/v308_clean_xml_fixture_registration/README.md) · [恢复链](alignment/v307_geometric_file_accounting/submissions.json)

## 2026-11-21 腕部蒸馏 clean 验收，物体位移完整开发集落盘

腕部蒸馏保留原生 784 tokens 与原动作专家，10,512-step 候选 clean 20/20、同预算原生 19/20。唯一差异 clean_t02_i08 为原生超时而候选通过。20 个相同起点的首执行动作块均改变，夹爪命令相同。12 个固定 Plus 分片已提交，暂无已核验候选 Plus。未新增策略训练。[配对证据](alignment/v305_stereo_distillation_development/development/clean_commands.json) · [实际调度](alignment/v305_stereo_distillation_development/development/dispatch.json)

物体位移全部 140 对已验收。clean 20/20 对 20/20，Plus 63/120 对等预算原生 66/120，3 正向／6 退化。光照 34/40 对 34/40，背景 9/40 对 12/40，传感器 20/40 对 20/40。CPU `7230742` 已分配，用保存动作重放全部 9 个标签分歧。热图的零动作渲染失败由原控制器照常保留和重排，未计入策略成绩。均为已暴露的一 seed 开发子集，未启动正式留出。[完整位移逐案](alignment/v282_placement_policy/development/matched_results.json) · [重放](alignment/v306_object_alignment_replay/README.md)

完整热图首个同一批 20 个 Plus 已独立匹配，正确 15/20、错位 17/20、同权重原生 18/20。正确相对错位 0 个改善、2 个退化，仅作该片开发结果。[完整热图逐案](alignment/v300_soft_stereo_closed_loop/development/verified_same_cases_040.json)

## 2026-11-21 腕部注意力蒸馏闭环启动，物体位移配对与机制重放

原生 784 的两份已验收 10,512-step 权重使用同一 clean／Plus 固定开发协议。CPU `7230702` 已冻结两臂，H100 `7230707`／`7230708` 经过精确渲染、模型指纹与 IPC 动作核验并执行 clean。两臂先验屏幕只用独立 clean，闭环不加载教师。为本次评测没有追加训练或在团队共享盘新增文件。[实际闭环](alignment/v305_stereo_distillation_development/README.md)

物体位移对齐已核验 clean 20/20，固定 105 个已完成 Plus 为 59/105、同预算原生 64/105（0 改善、5 退化）。全部案例结束后 CPU `7230742` 复用已有动作重放结果分歧。完整热图四个在节点不可用处排队的原作业已移动到实际通过检查的节点，四个原 ID 均已 RUNNING，协议和起点检查保留。[位移配对](alignment/v292_capacity_recovery/object_prefix_125.json) · [CPU 重放](alignment/v306_object_alignment_replay/README.md) · [节点调整](alignment/v300_soft_stereo_closed_loop/development/pending_node_routes_20261121_1714.txt)

## 2026-11-21 32-token 输入的幅度、空间与未来槽冻结诊断

同一无对齐 20k 权重切回原生 784 的 clean 为 5/20 → 20/20，15 例败转胜。旧 32 仅微调发布动作头的 475,136 个 Q/V LoRA 参数。已核对全部 76 个验证文件及 6,346 个完整规划／执行块。新冻结 H100 `7230646` 实际完成 20 个固定验证窗、140 个前向诊断，三种旧输入的 FM 和动作 MSE 全部复现。学习版仅匹配 RMS 后 FM 0.057978 → 1.137021；保留 784 个位置但粗化空间后 FM 0.053952，替换独立未来噪声槽后 0.018571，原生 0.003233。离线干预不报告额外 clean 成功率。32-token 与独立新动作头未续步，新训练、checkpoint 和闭环试验均为零。[复核与完整结果](alignment/v304_memory_failure_isolation/README.md)

## 2026-11-21 原生接口立体蒸馏 512 步终点验收

既有配对训练每臂 512 次更新和精确恢复已独立核验。固定 clean 47 窗注意力 KL 为无对齐 2.187978、蒸馏 2.186329（约降 0.075%）。固定 clean 142 窗动作 MAE 为 0.011986、0.011997，配对差值区间跨零。两臂继续保留原生 784 和发布动作头，没有新增闭环成绩或训练提交。[独立验收](alignment/v303_stereo_attention_distill/verified.json)

## 2026-11-21 单峰全部 OOD 验收，完整图首片和蒸馏真实梯度

原生和单峰 clean 均 20/20。单峰固定 120 个已暴露 Plus 为 61/120、原生 72/120，2 正向、13 退化。光照 33/40 对 36/40、背景 9/40 对 13/40、传感器 19/40 对 23/40。独立 CPU `7229876` 完成且七个分片无重复。完整热图正确／错位 clean 均 20/20；正确组首个 Plus 为 15/20，同案原生 18/20，错位组尚未验收同一分片。[单峰最终](alignment/v294_stereo_action_reader/development/paired_v184.json) · [完整热图首片](alignment/v300_soft_stereo_closed_loop/development/soft_joint_verified_first_plus.json)

蒸馏 `7230332` 两臂都进入实训，前四个普通动作和视频 loss 与历史对照逐值吻合。第 4 个更新确认 KL 梯度到达当前腕部和视频 LoRA。采样时两臂分别有 128 和 117 条落盘更新，两个终点及独立冷恢复尚待。正式留出未启用。[前四步复算](alignment/v303_stereo_attention_distill/first_four_readback.json)

## 2026-11-21 训练折外校准通过，真实原生动作蒸馏提交

148 条原始 train 示范的 321 窗参加折外校准，另 24 条 clean 示范 47 窗独立评分。单先验校准 NLL 2.800、同套校准双先验 2.986、同幂次错位单先验 2.821。两项配对上界均低于零。两组各从同原生 10k 出发做 512 次匹配更新；蒸馏教师只进入动作注意力监督。全部普通更新清单覆盖 308 条原始示范，128 个额外监督窗覆盖 96 条。首数组 CUDA 初始化零更新失败，改由 `7230332` 恢复，同时提交独立 `7230333` 审核，原记录保留。旧失败 32-token 不续训。[校准结果](alignment/v302_stereo_clean_calibration/verified.json) · [实际蒸馏](alignment/v303_stereo_attention_distill/README.md)

单峰双视角已验收 113 条 Plus，61/113 对同权重原生 72/113，2 正向、13 退化。即使剩余 7 案全成功，最多 68/120，低于原生 72/120。按剩余同样收齐实际终态，保留有效失败。完整图正确和错位均为 20/20 clean，12 个 Plus 分片已实际提交。物体位移 62 个有效 Plus 为 34/62，等预算原生 38/62，原生 10k 43/62。以上 Plus 都是固定暴露开发子集，正式留出未启用。[双视角配对子集](alignment/v298_stereo_renderer_recovery/verified_prefix_133.json) · [完整图实际作业](alignment/v300_soft_stereo_closed_loop/development/dispatch.json) · [物体位移子集](alignment/v292_capacity_recovery/object_prefix_082.json)

## 2026-11-21 完整热图两臂进入闭环，单峰 Plus 中途配对

完整热图正确与错位的输出在 142/142 个独立 clean 窗不同，单峰只有 11/142。全段和前四步 MAE 增 0.46% 与 0.39%，通过既定 clean 动作门槛且没有闭环成功收益证据。CPU `7229995` 已运行两个同结构 clean 分片 `7230014`、`7230015`，后续使用同一锁定开发 Plus。单峰已验收 45 条 Plus 为 23/45，对照 26/45，背景为 3/16 对 5/16。四个零动作 RGB 失败已恢复，原在途分片继续。[完整图闭环](alignment/v300_soft_stereo_closed_loop/README.md) · [单峰配对](alignment/v298_stereo_renderer_recovery/verified_prefix_065.json)

零动作渲染探针确认三个新分配通过，另一个失败保留。复查两个策略的 15 份同一物理起点，记录 5 个不匹配均来自同节点的分配号 4。所有实际评分仍须起点逐字节匹配。[硬件探针](alignment/v299_render_hardware_probe/README.md)

单先验融合 CPU 完成。clean 腕部峰值 20.59→12.29 px，但真实支持负对数概率 3.153→4.013，完整图规则未通过。独立 CPU `7230141` 只用原始训练示范折外预测学习置信度校准，之后查独立 clean 验证。物体位移第三个 Plus 分片恢复后实际评分中。正式留出未启用。[单先验结果](alignment/v301_single_prior_stereo/verified.json) · [校准清单](alignment/v302_stereo_clean_calibration/plan.json)

## 2026-11-21 完整双视角热图开始动作检查，第三个 Plus 分片恢复

v294 双视角热图峰值偏置的 H100 clean 闭环已独立验收 20/20，同权重原生也是 20/20。六个原定 Plus 分片已提交，首三个已分配。v295 完整分布在 24 条隔离 clean 示范上的腕部任务区域负对数概率为 3.153，单路腕部 3.691，伙伴错位 3.166。相对错位差异区间 −0.0226 至 −0.0050，伙伴错位的分布总变差中位为 0.0098，46/47 峰值相同。v296 H100 `7229710` 已开始，核查完整分布是否使动作能区分这一小差异。没有新增训练更新或使用 Plus 输入拟合。[clean 逐案](alignment/v294_stereo_action_reader/development/verified_shard0.json) · [实际 Plus 调度](alignment/v294_stereo_action_reader/development/dispatch.json) · [完整分布实测](alignment/v295_soft_stereo_evidence/verified.json) · [实际动作资格](alignment/v296_soft_stereo_action/README.md)

去本体视觉残差独立完成 5,000 次实际更新和权重恢复。末段标准持出量 32.278→32.411 mm，动作 MAE 相对等预算原生变化 −0.058% 且配对区间跨零。物体位移独立验收前两批 Plus 累计 21/40，等预算原生 24/40，原生 10k 为 29/40。第三批 `7229674` 在零动作时 RGB 校验失败；完成的 clean 与 40 Plus 均留存。CPU `7229750` 已提交恢复并重建末端、去本体残差的闭环依赖。[训练终点](alignment/v288_residual_release_policy/production/verified_15000.json) · [真实 Plus 累计](alignment/v292_capacity_recovery/object_prefix_060.json) · [渲染失败链及恢复](alignment/v297_renderer_recovery/README.md)

## 2026-11-21 双视角动作资格完成，clean 闭环开始

GPU `7229213` 与独立 CPU `7229214` 已完成。142 窗均测到真实动作变化，双视角全段和前四步 MAE 为原生的 1.00231 和 1.00281 倍，配对区间均跨零，通过 3% clean 门槛。在线 DINOv2 和投影的附加中位为 21.52 ms。双视角与伙伴错位的命令在 131/142 窗精确一致，包含首个已登记接触前 18/18 窗。完整干预与纯定位的作用分别记录。CPU `7229363` 已提交 H100 clean `7229641`，Plus 依赖独立 clean 终态。研究完整热图的另一个 CPU 检查 `7229673` 已实际提交，无新策略更新。[动作与两个新增入口](alignment/v294_stereo_action_reader/README.md) · [保留完整热图](alignment/v295_soft_stereo_evidence/README.md)

## 2026-11-21 双视角定位通过，进入实际动作测试

固定原始 clean 试验使用独立 24 条示范的 47 个双视角窗口。DINOv2 定位误差 20.85→14.64 px，错位对照 15.81 px，纯几何本体先验 18.17 px。原生视觉 22.88→15.15 px。两种编码均通过预锁的独立和错位配对上界门槛。DINOv2 相对仅限制共同视野的差值区间跨零。没有任何 Plus 拟合或训练增强。[逐窗定位与门槛](alignment/v293_cross_view_target_agreement/verified.json)

实际 `7229213` 已在 H100 检查双视角定位能否经过守恒腕部注意力改变原生动作，同时保留 clean。无策略更新。独立 `7229214` 和条件闭环 `7229363` 已提交。前者使用 142 个隔离 clean 窗，后者先运行 20 clean，每案锁定同原生初始化，再在满足 19/20 后跑原定 Plus 开发。新闭环暂在个人目录，未占共享团队盘。正式留出保持封存。[动作接口与作业](alignment/v294_stereo_action_reader/README.md)

物体位移的 20 个 clean 全部通过独立验收。完整首个 Plus 分片候选 16/20、等预算 15k 原生 17/20、原生 10k 18/20。候选相对两控制的退化均在背景。第二个 Plus 分片 `7229330` 在跑，末端位移等待其闭环，去本体残差已越过 4,400 次实际更新。[首个配对分片](alignment/v292_capacity_recovery/object_prefix_040.json) · [真实调度](alignment/v282_placement_policy/development/dispatch.json)

## 2026-11-21 物理目标复盘与闭环调度恢复

同权重四步刷新最终为 clean 20/20、Plus 56/120，原生八步为 20/20、72/120。已复盘全部 18 个结果翻转的两路指令，共 36 条。四步退化的 17 个案例全部触碰首个目标，13 个搬动至少 2 cm，11 个同时达到持续双指接触与搬动。这 11 个中有 5 个始终未达到首个目标对应的任务条件。复盘无新计分，无 Plus 拟合。[目标条件逐案](alignment/v291_refresh_failure_physics/goal_readback.json) · [四步完整闭环](alignment/v289_observation_refresh/closed_loop/verified.json)

同权重融合终态经两条 CPU 路径复算，140 例全部有效。原生八步、纯四步、四步融合的 clean 都是 20/20，Plus 分别是 72/120、56/120、60/120。融合相对四步 8 胜 4 负，相对原生 2 胜 14 负，光照 34/40、背景 8/40、传感器 18/40。三者均是相同的已暴露开发案例。融合只用原始 clean 示范拟合，未用 Plus 做选择。完整归档保留，团队盘复制等待实际准入。[三组逐案](alignment/v290_overlap_action_fusion/closed_loop/progress_verified_140.json) · [最终 Slurm 验收](alignment/v290_overlap_action_fusion/closed_loop/verified.json)

物体位移 5,000 次追加更新与 checkpoint 验收已结束。旧评测 `7226328` 的目录重绑定导致共享盘预留错记，在提交评分前失败。共享盘原实占 399.142 GB，旧预测 400.087 GB。修正后的评测准入含在途承诺 399.757 GB，终点已复制到团队盘并独立验哈希，首个 H100 分片 `7228933` 已运行。末端位移 `7226635` 和 `7226658` 均已通过训练和独立验收，末段持出误差 32.526→32.653 mm；对等预算原生的动作 MAE 差值区间跨零。两个后续闭环调度分别为 `7228848` 和 `7228850`。32-token 和独立新动作头继续暂停。正式留出未启用。[恢复回执](alignment/v292_capacity_recovery/README.md) · [实际首片](alignment/v282_placement_policy/development/dispatch.json) · [末端结束](alignment/v285_release_policy/production/verified_15000.json)

## 2026-11-21 四步已评分，融合开始 Plus，物体训练完成

四步全量已验收：clean 两臂均 20/20，四步 Plus 56/120，八步原生 72/120，1 升 17 降。前 95 案中全部 16 个结果翻转已用两路原指令完成 CPU 复盘。15 个退化案均触碰首个参考目标，12 个搬动至少 2 cm，10 个同时达到稳定双指接触和搬动。剩余两个完整评分翻转已提交补齐，复盘本身零计分。[四步完整结果](alignment/v289_observation_refresh/closed_loop/verified.json) · [已完成物理复盘](alignment/v291_refresh_failure_physics/verified.json)

融合全 20 条 clean 均成功并独立核对，应用 617 次中点融合。六个 Plus 分片实跑。物体 v282 已完成且验收全部 5,000 次追加更新、15k 权重和恢复，等预算读出及动作 MAE 差值区间跨零。CPU 闭环调度 7226328 已启动。条件残差 v288 已通过真实 2,500 更新中点验收。[融合 clean](alignment/v290_overlap_action_fusion/closed_loop/clean_verified.json) · [物体终点](alignment/v282_placement_policy/production/verified_15000.json) · [残差中点](alignment/v288_residual_release_policy/production/verified_12500.json)

## 2026-11-21 四步观察刷新进入同权重闭环实验

四步与同权重八步的 20 条 clean 均实际成功。独立 CPU 在 20 条逐案复算了原生首动作哈希、四步执行前缀和初态校验。每执行一步的模型耗时配对比中位为 1.93。六个直接 Plus 分片 7227820_1–6 已分配。当前正式留出未用。[全部 clean](alignment/v289_observation_refresh/closed_loop/progress_verified_020.json)

首批验收 41 条 Plus 为四步 20 对同案八步 24，0 升 4 降。执行前四条指令逐值一致，变化在第一次刷新后。分片 5 图像不符时无策略动作，原证据保留并用既有精确节点恢复 7228233_5，首例起点已通过。独立汇总和归档新链 7228267／7228268 等后续终态。[部分配对](alignment/v289_observation_refresh/closed_loop/progress_verified_061.json) · [恢复](alignment/v289_observation_refresh/closed_recovery_submission.txt)

v290 完成 308 条原始 clean 训练示范的 616 窗。独立 71 示范上原尾／新首／等权／校准的 MAE 为 0.012047／0.011551／0.010104／0.010011。按 clean 对照固定校准权重后提交 7228352／7228353 实际闭环，仍用同一模型与评测案例，Plus 不用于拟合或选择系数。[融合结果与实际调度](alignment/v290_overlap_action_fusion/README.md)

已验收到四步 Plus 73 案，四步 37、原生 44，1 升 8 降。恢复分片已按原协议评分并保留真实 520 步失败。融合 7228352 已产出 3/3 clean 早期结果，独立复核 89 个中点融合和实际执行命令。[四步已验收子集](alignment/v289_observation_refresh/closed_loop/progress_verified_093.json) · [融合三案](alignment/v290_overlap_action_fusion/closed_loop/clean_prefix_verified_03.json)

四步方法使用原生 10k、完整八步预测和真实执行状态，原八步边界随机数配对。在 142 个原始 clean 持出窗上保留只换种子与第 4 步换观察作为离线对照。[方法和评分协议](alignment/v289_observation_refresh/README.md)

独立 CPU 已完成。固定 142 窗中，后四步动作 MAE 原生 0.012047、只换种子 0.012241、保持种子刷新观察 0.011551。相对原生改善 4.12%，差值区间跨零。保持种子的刷新组胜过只换种子对照，属于原始示范离线结果。v288 750 次更新已独立验收，标准和截断读出各变化 +0.036 和 +0.005 mm，完整动作 MAE −0.49%，三组相对起点的配对区间均跨零。[观察刷新独立结果](alignment/v289_observation_refresh/verified.json) · [残差中间验证](alignment/v288_residual_release_policy/production/verified_10750.json)

v285 中点真实完成 2,500 更新，625 次辅助调用覆盖 470 窗。核对真实权重哈希。标准末端持出 32.526 → 32.604 mm，配对区间 +0.017 至 +0.138 mm。与等预算原生相比全段／前四步动作 MAE 分别 −0.19%／−0.35%，两个区间均跨零。新四步清洁首批已有完成案例，通过起点与执行命令检查。[标准末端中点](alignment/v285_release_policy/production/verified_12500.json) · [实时四步 clean](alignment/v289_observation_refresh/closed_loop/shard0/status.json)

## 2026-11-21 条件视觉残差进入原生策略训练

新 v288 从同一原生 10k 权重、AdamW 和随机数执行 5,000 次匹配主更新，覆盖 308 条原始 clean 示范。辅助读出扣除本体和时序可预测部分，使用 258 条示范的 725 个标准／截断训练窗。锁定 142 个动作持出窗及两套共 156 个真实释放窗。H100 7227336 已运行，独立 7227337 和直接闭环 7227338 等终点及前组共享归档，汇总 7227339 采用三组同案和原生 10k／15k。H100 7227354 与 CPU 7227355 另测同预算原生的冻结读出。[方案](alignment/v288_residual_release_policy/README.md) · [实际提交](alignment/v288_residual_release_policy/production/submission.json)

v288 的首四个实际更新通过独立验收，起点 142 个验证动作窗和前三次普通优化损失逐值匹配原生。第 4 次的残差辅助梯度覆盖双视角 392 个当前视觉位置。原生 15k GPU 7227354 和 CPU 7227355 已完成，标准／截断冻结误差为 32.429／33.562 mm，原生 10k 为 32.278／33.504 mm。这组是等预算无辅助监督的控制。三组策略的最新闭环仍待各自终点。[实训首四步](alignment/v288_residual_release_policy/production/verified_10004.json) · [已验收原生控制](alignment/v288_residual_release_policy/production/matched_residual_release_15000.json)

CPU 7227290 准入完成。团队盘实占 399.142 GB，含三个在途承诺的投影 399.967 GB。只释放有已归档权重、七分片完整且终态验证的旧预留。旧文件全部保留。首个准入引用旧失败尝试，改由评测计划溯源实际完成 checkpoint 后通过。[容量回执](alignment/v288_residual_release_policy/production/capacity_at_admission.json) · [旧终态回执](alignment/v288_residual_release_policy/production/finished_reservations.json)

独立验收末端位移分支 v285 的 750 个更新。103 个持出窗的误差 32.526 → 32.541 mm，配对区间跨零。142 窗全段动作 MAE 降约 0.28%，配对区间也跨零。尚无上述三个候选的新增直接闭环分数。[阶段证据](alignment/v285_release_policy/production/verified_10750.json)

物体位移 v282 中点 2,500 次实际更新通过独立验收，625 次辅助更新已经覆盖全部 340 个标签窗。已核对中点权重哈希。物体持出读出 38.129 → 38.102 mm，动作全段相对原生 12.5k 变化 −0.076%，两组配对区间均跨零。[已验收中点](alignment/v282_placement_policy/production/verified_12500.json)

## 2026-11-21 物体 750 更新与去本体视觉末端读出

原生 784 物体位移在 H100 7226327 完成并独立验收首 750 个更新和 187 次辅助更新。68 个持出窗的位移预测误差为 38.129 → 38.115 mm，28 条示范的配对区间跨零。另一个末端分支 7226635 的首 4 次实际更新通过验收，辅助目标的梯度覆盖原动作读取的两个视角共 392 个当前 token。固定 20 clean／120 LIBERO-Plus 闭环等待实训终点。[物体阶段验收](alignment/v282_placement_policy/production/verified_10750.json) · [末端首四步](alignment/v285_release_policy/production/verified_10004.json)

冻结读出 v286 的 H100 和 CPU 均完成。仅在同一 clean 训练划分加入 255 个截断释放窗，29 条独立截断示范从 43.09 改善到 35.17 mm。独立 v287 在同一 725 窗上先按示范五折扣除本体与时序可预测部分，截断组再从 35.17 降到 33.50 mm，标准组从 33.40 到 32.28 mm。两个差值区间均低于零。首次 CUDA 初检失败日志保留，恢复 H100 7226988 与 CPU 7226989 验收全部 18 条示范的真实动作视觉与视频 LoRA 梯度，辅助权重 0.00563117。新增权重更新和计分闭环均为零。[截断数据结果](alignment/v286_terminal_release_readout/verified.json) · [残差读出与方案](alignment/v287_release_visual_residual/README.md)

末端 15k 原生只读参照 7226644 因包装器缺少绑定退出，日志保留。H100 7226831 与独立 CPU 7226832 恢复后完成，142 个动作窗复现原生 15k 结果。103 个末端持出窗的误差为 32.53 → 32.66 mm，示范配对区间 +0.045 至 +0.229 mm。主训练和评分继续使用锁定版本，汇总 7226834 等候直接评测。[恢复调度](alignment/v285_release_policy/control_recovery_submission.txt) · [15k 读出验收](alignment/v285_release_policy/production/matched_placement_15000.json)

## 2026-11-21 原始 clean 末端位移分支独立提交

H100 7226635 从共同原生 10k 启动，普通 5,000 个训练窗与物体位移分支逐条相同。辅助监督 470 窗／246 原始训练示范，独立验证 103 窗。两臂训练可并行。末端直接闭环 7226636 等实际 5k、独立 7226658 和物体共享归档，继续固定 20 clean／120 Plus。CPU 7226606 实测含两组预留 399.914 GB，旧文件全部保留。[末端训练入口](alignment/v285_release_policy/README.md) · [固定方案](alignment/v285_release_policy/RUN_PLAN.yaml)

截断示范新增的 255 个 clean 原始训练窗另行用冻结原生和 DINOv2 验证。比较标准与截断两套隔离示范，H100 7226629 已分配、独立 CPU 7226630 等候。此批标签未加入末端实际训练。[独立截断读出](alignment/v286_terminal_release_readout/README.md)

## 2026-11-21 原始 clean 真实物体放置位移进入匹配实训

物体、专家末端真实梯度在 19／18 个训练窗完成独立验收，权重固定 0.007172／0.007638。物体候选从原生 10k 启动 H100 7226327，CPU 7226287 实测含预留 399.954 GB。142 个起点动作窗与前三个普通更新逐值匹配；首个辅助更新到两路 392 个当前视觉位置，已独立核验。固定 5,000 次实际更新仍在执行，终点审计 7226351 通过后开始自动直接评测 7226328。相同预算原生对照另有物体位移冻结读出 7226386／7226387。[项目入口](alignment/v282_placement_policy/README.md) · [首批实训](alignment/v282_placement_policy/production/verified_10004.json)

末端缺标签审计在标准布尔值序列化修复后完成。新增 255 原始训练窗和 53 独立验证窗，属于末端候选。黑书任务 41 条原始示范仅一条曾在抓取后开爪，只有三步。新 CPU 使用原始图像和真实 In 谓词核对仍抓持时的放置进入，未给主模型加标签。[开爪覆盖](alignment/v283_terminal_expert_release/README.md) · [抓持中目标进入](alignment/v284_while_held_goal_entry/README.md)

守恒图库完成全量独立配对，clean 20/20 对 20/20，Plus 66/120 对 72/120，背景 12/40 对 13/40。原生 15k 读出物体位移为 38.10 mm，10k 是 38.13 mm，配对区间跨零。CPU 的初次目标舍入校验误报已更正，读出复用原 GPU。抓持中进入初次核验完成，黑书 12 训练窗和 6 验证窗，抽屉零训练窗及 6 验证窗，目前保留诊断用途。[完整图库](alignment/reports/wrist_readout_comparison_prefix_140_140_140.json) · [冻结匹配原生](alignment/v282_placement_policy/production/matched_placement_15000.json) · [抓持标签验收](alignment/v284_while_held_goal_entry/verified.json)

## 2026-11-21 腕部广域动作证据和原始 clean 放置目标

纯图库 v259 完整 clean 20/20，固定开发 Plus 65/120／原生 72/120，背景 11/40／13/40。逐案 2 升、9 降，背景 0 升、2 降。固定守恒验收前 100 条 Plus 为 64/100，对同权重原生 69/100，最后 20 条仍在跑。[当前配对](alignment/reports/wrist_readout_comparison_prefix_140_140_120.json)

v273 的 80 个同状态动作干预已独立验收。16 步前原背景、真实目标四格、等量近邻、整个当前腕部的首四步平移误差中位数分别为 0.07096、0.07251、0.06805、0.05381。按任务配对，真实目标相对等量近邻有小增益。v277 独立复算表明，整个腕部恢复在朝 clean 的动作方向解释约 49%／53%，四格约 3%／6%。对照使用诊断参考，不产生新控制成绩。[区域干预](alignment/v273_wrist_region_action_causality/verified.json) · [方向分解](alignment/v277_wrist_action_direction/verified.json)

v275 已启动十任务原始示范的真实抓持、稳定放置和 RGB 注册，CPU `7225785` 已陆续产生真实窗口，独立核验 `7225786` 等完整数组。v276 已从全 379 个原始 parquet 提取 470 训练窗／246 示范、103 验证窗／53 示范，H100 `7225866` 已分配。真实物体位移的读出另外等原始标签验收和固定覆盖。所有训练素材保持为原始 clean，没有增加策略更新、Plus 拟合或共享文件。[放置标签](alignment/v275_clean_placement_displacement/README.md) · [释放位姿](alignment/v276_expert_release_waypoint/README.md) · [真实物体读出](alignment/v278_registered_placement_readout/README.md)

v275 十任务真实物体位移已验收，340 原始训练窗／129 示范，68 独立窗／28 示范（五任务）。v278 H100 `7226053` 已分配。v276 原始末端释放位移持出验证完成。任务时间／本体／原生动作视觉／DINOv2 为 56.67／47.45／32.53／36.77 mm，后两项优于各自空间打乱对照。v279 的 43 个成功配对持出窗中，末端与物体位移方向相似度 0.945，向量仍差 48.76 mm。v280 真实梯度 H100 `7226127` 已分配，保留 784 路径，无优化器更新。[物体目标](alignment/v275_clean_placement_displacement/verified.json) · [末端持出](alignment/v276_expert_release_waypoint/verified.json) · [目标差异](alignment/v279_release_proxy_check/verified.json) · [梯度](alignment/v280_release_action_alignment/README.md)

v278 真实物体位移冻结读出已独立完成。五个任务、28 条隔离示范的本体／原生动作视觉／DINOv2 分别 61.56／38.13／43.29 mm，两种视觉均优于自身同帧位置打乱。按示范配对，原生相对本体低 18.21–28.45 mm。末端和物体两种目标均进入同一原生 784 实际动作路径的梯度鉴定，H100 7226127／7226180 及独立 CPU 7226128／7226181。尚无新策略更新或新 Plus 闭环成绩。训练与拟合限原始清洁 LIBERO-10。[物体读出](alignment/v278_registered_placement_readout/verified.json) · [真实物体对齐](alignment/v281_object_placement_alignment/README.md)

## 2026-11-21 腕部定位转化与直接 Plus

v248 腕部残差对齐完成正式锁定的开发清单，双方 clean 20/20、Plus 66/120，逐案 6 升、6 降。背景各 12/40、光照各 34/40、传感器各 20/40。共同的 10k 原生参考为 72/120。没有观察到匹配预算下的净改善。[直接配对](alignment/v248_wrist_target_residual/development/matched_results.json)

v270 自适应定位在独立 47 窗优于旧图库，但实际动作在 142 个隔离窗对原生的完整／前四步 MAE 增加 0.36%／0.53%，与固定守恒的配对区间均跨零。固定守恒前 60 条 Plus 37/60 对同权重 41/60，0 升、4 降。v272 改用当前腕部局部背景相减，复现原图库 17.37 px，局部版本 17.72 px，未过 clean 定位门槛。v271 原始快照的八个固定示范尾段，两种时间偏移均未恢复合格配准。[自适应读法](alignment/v270_adaptive_mass_preserving/README.md) · [背景相减](alignment/v272_local_contrast_templates/verified.json) · [物理配准](alignment/v271_original_fixture_states/README.md) · [同权重进度](alignment/reports/wrist_readout_comparison_prefix_120_140_80.json)

v273 已冻结真实动作读入中的目标、等量近邻、其余腕部范围，并在 H100 `7225642` 上运行。旧 `7225610` 在动作评分前停止，已修正掩码定点单位并保留原清单。固定 80 个已暴露同状态对照只用于判断动作差异来源，独立 CPU `7225643` 等真正完成。增加的策略训练、共享盘写入和评分 rollout 为零。旧 32-token 保持暂停。[机制诊断](alignment/v273_wrist_region_action_causality/README.md)

v274 实际完成四个背景翻转的 12 条存量命令回放和独立 CPU 验收。对齐与同预算原生首次双指接触只差 0–3 步，结果差出现在第二件目标、完成放置或关闭抽屉。两个新增成功都被现有 10k 原生成功覆盖。[逐案例物理阶段](alignment/v274_wrist_alignment_background_flips/verified.json)

## 2026-11-21 固定装置目标阶段和自适应模板

守恒版 `v263` clean 完整验收 20/20，两个无模板起点的全程动作数组与原生逐字节一致。已验收首批 Plus 17/20，对原模板及同权重原生 18/20，差异为一个背景回归。原模板 37/60 对 41/60，15k 对齐 47/80 对 48/80。相对表面朝向完整 Plus 62/120 对 66/120，clean 19/20 对 20/20。[当前配对](alignment/reports/wrist_readout_comparison_prefix_80_100_40.json) · [完整朝向](alignment/reports/native_geometry_prefix_140_140_140_140_20261121.json)

v266 已复盘 v184 的两个装置任务全部 24 个 Plus，14 个旧失败均从未完成物体放置。v265 冻结 clean 阶段探针在小型微波炉子集上有视觉可读性，抽屉结论不明确。扩展物理标签仍暴露末段对齐错误，微波炉最后合格窗距终点中位 136 步。v271 在限量原始快照上验证替代配准，保留旧证据和原阈值。[实际失败阶段](alignment/v266_fixture_ood_stage_audit/verified.json) · [冻结读出](alignment/v265_clean_fixture_stage/verified_readout.json) · [快照协议](alignment/v271_original_fixture_states/plan.json)

v268 只用原始 clean 训练示范校准两张目标图选择，47 个独立窗的定位误差 17.37→15.72 px，按示范配对区间 −3.03 至 −0.45 px。v270 的 CPU 已复现全部选择，H100 `7225187` 在守恒原动作读取中做固定 142 窗比较，没有新增策略训练。[定位](alignment/v268_clean_target_map_selection/verified.json) · [实测动作](alignment/v270_adaptive_mass_preserving/submission.txt)

## 2026-11-21 腕部注意力总量与首批模板 Plus

纯模板 `v259` 已独立验收 Plus 27/40 对同权重原生 29/40。15k 腕部辅助对齐已验收 36/60 对同预算 36/60。两边共同在任务 03、初始化 08 的两种光照退化，16 条既有命令全部复盘并验收，回归案都完成放入黑碗，但两个候选均未关闭抽屉。旧 DINOv2 岭回归腕部偏置 `v253` 完整 Plus 65/120 对 72/120，clean 双方 20/20；朝向对齐已验收 59/100 对 64/100。[纯模板和 15k](alignment/reports/wrist_gallery_residual_prefix_60_80.json) · [旧偏置](alignment/v253_dino_wrist_action_bias/development/prefix_140_paired_action.json) · [光照阶段](alignment/v264_shared_light_regression/verified.json) · [朝向](alignment/reports/native_geometry_prefix_140_140_140_120_20261121.json)

新 `v263` 固定同一纯模板信号，只重分配每头每查询的当前腕部格内概率，并保留腕部占全部视觉输入的权重总量。H100 和 CPU 独立验收完整 142 窗，守恒版相较原生完整和首四步动作 MAE 高 0.31%／0.46%，旧模板高 1.23%／1.13%。相比旧模板两项配对增益区间低于零，相比原生和本版错位的区间跨零。新闭环已通过 399,955,568,256 B 容量扫描，首个 H100 `7224517` 使用相同严格协议的备用节点。没有新增策略续训或 Plus 拟合。[新方法和调度](alignment/v263_wrist_mass_preserving/README.md)

## 2026-11-21 模板与腕部 clean 配对，定位和动作拆分

纯模板 `v259` 与 15k 腕部辅助对齐 `v248` 的固定 clean 都已独立验收，候选均 20/20，各自对照均 20/20。模板在 18 个有训练模板的 clean 起点改变首段动作，两个无模板起点的整个执行命令数组 SHA 与同权重原生逐值一致。15k 首个 Plus 已验收 18/20 对同预算 17/20，恢复的一个背景案例原始 10k 也成功。纯模板首批 Plus `7223999` 已实际分配。[执行命令配对](alignment/reports/wrist_gallery_residual_prefix_20_40.json)

冻结腕部注意力 `v253` 的 Plus 已核验 48/80 对 53/80。相对表面朝向 `v242` 的已验收 Plus 为 44/80，同预算为 48/80，clean 仍为 19/20 对 20/20。[腕部结果](alignment/v253_dino_wrist_action_bias/development/prefix_100_paired_action.json) · [朝向结果](alignment/reports/native_geometry_prefix_140_140_140_100_20261121.json)

新诊断 `v261` 已验收 80 个同状态配对。在距接触 32 步的 36 个受支持背景案例，原定位 52.28 px，纯模板 23.26 px，任务配对差区间 −45.08 至 −11.73 px。纯模板相对原生及错位的实际动作差仍跨零。新阶段图库 `v262` 已完成。在 15 个晚期 clean 窗中，早期库加入后续模板的误差 45.04→42.23 px，配对区间 −8.64 至 +4.39 px；原始图库为 36.35 px。未通过准入。两项没有策略续训或 Plus 拟合。[同状态验收](alignment/v261_gallery_same_state/localization_action_link.json) · [后续目标](alignment/v262_later_target_gallery/verified.json)

## 2026-11-21 冻结腕部注意力、朝向和跨示范读出

冻结 DINOv2 腕部 `v253` 已独立验收 60 个 Plus，36/60 对同一 checkpoint 原生 41/60，clean 各 20/20。首批两个 `table_25` 回归的整段已有模拟器命令回放已核对，一例未抓牢首件，一例首件完成但第二件未放入。相对表面朝向 `v242` 的 clean 19/20 对同预算原生 20/20，已核验 Plus 21/40 对 24/40。后续分片按原协议继续。[腕部配对](alignment/v253_dino_wrist_action_bias/development/prefix_80_paired_action.json) · [物理回放](alignment/v258_wrist_bias_background_replay/verified.json) · [朝向配对](alignment/reports/native_geometry_prefix_140_140_140_60_20261121.json)

腕部辅助训练中点 `v255` 教师图 MSE 微降 0.073%，47 窗的定位误差逐窗不变。新的纯跨示范目标模板 `v257` CPU 完成，固定 47 个 clean 窗的定位误差 17.37 px，相同窗口的岭回归教师 30.36 px。模板和先验融合版 33.22 px，未通过预锁门槛。纯模板单独进入冻结原生动作只读检查。H100 `7223445` 发现任务 3 没有配准模板，首次退出无验收；为缺模板任务增加原生回退，恢复 `7223550` 已分配。没有为该方案增加策略训练步骤。[腕部读回](alignment/v255_wrist_transfer_readback/mid_by_lead_band.json) · [模板定位](alignment/v257_clean_target_gallery/verified.json) · [修复与范围](alignment/v259_gallery_attention/README.md)

腕部辅助对齐 `v248` 的 5,000 次新更新、1,250 次辅助更新、308 条原始 clean 训练示范与端点严格恢复已核对。独立 15k 同预算读回教师图 MSE 下降 0.127%，47 个验证窗的定位峰值误差逐窗不变。两个已核验权重已同步团队盘。原闭环 `7223602` 内部标识失败，恢复后的 H100 `7223715` 已有首个 clean 成功，待独立分片验收。[端点证据](alignment/v255_wrist_transfer_readback/verified_end.json) · [团队盘](alignment/v255_wrist_transfer_readback/staged_checkpoints.json) · [闭环](alignment/v260_wrist_development_recovery/README.md)

纯模板原生动作检查的 142 个独立窗完成，126 个确实改变动作，16 个无模板窗逐值回退。完整和首四步动作 MAE 高于原生 1.227%／1.126%，首四步的真实与错位模板差异区间跨零。通过预锁动作门槛与实测容量，含预留为 399,957,252,480 B。固定 140 案的 clean 首个 H100 `7223786` 已提交。[动作结果](alignment/v259_gallery_attention/verified.json) · [闭环回执](alignment/v259_gallery_attention/development/dispatch.json)

## 2026-11-21 32-token 接口、动作训练与推理复核

同一无对齐 20k 权重切回原生 784，clean 由 5/20 恢复为 20/20。CPU 核对 120 个已保存首动作块，并复算固定 20 窗，直接池化 32 与学习版 32 的动作损失和采样动作误差均逐窗高于原生 784。复核 76 个原始验证文件后，确认三组学习版在 2k 至 20k 的全部 19 个共同保存点均逐窗弱于原生 warm 基线（每点 142 窗）。旧 32 与独立新动作头保持暂停，本项新增训练、GPU 作业和 rollout 均为零。[排查及逐窗记录](alignment/clean_interface_diagnosis_20261118/interface_training_inference_recheck_20261121.md)

## 2026-11-21 DINOv2 注意力真实 clean 与几何额度恢复

冻结腕部注意力 `v253` 已独立验收 clean 20/20，对照 20/20。全部 20 个同物理起点的第一动作段都改变，前四步平移 RMS 差中位 0.001872（原命令单位）。652 个实际动作块施加偏置。候选／原生历史每案例动作块耗时中位数的中位为 314.0／257.2 ms。首个固定 Plus 分片 `7223081` 已实跑。[复算](alignment/v253_dino_wrist_action_bias/development/prefix_20_paired_action.json)

朝向旧扫描向上修复后真实估计超 400 GB 约 38 MB。独立核对深度和高度的全部 280 个闭环、14 个 GPU 分片和两个 CPU 控制器均已结束，只放行 116,922,880 B 的旧未用评测预留，旧实际文件全部计入。候选朝向 H100 `7223099` 已分配，v248 原 5,000 续训 H100 `7221851` 保留，新的直接评测控制器 `7223088` 等其完成。[额度和恢复证据](alignment/v256_completed_geometry_capacity/README.md)

独立 clean 定位读回锁定 47 个窗、24 条示范。检查原生 10k、对齐 12.5k 和同起点原生 15k 的整张定位修正图是否更接近冻结教师，独立区分峰值位置与真实动作。H100 `7223091` 已分配，端点 `7223093` 等训练与中点读回。[作业](alignment/v255_wrist_transfer_readback/submission.txt)

## 2026-11-21 抓取前视觉与实际动作计划

全部 80 个抓取前条件的定位和动作干预已独立验收。距接触 16 步时，背景下腕部误差为 DINOv2 43.55 px、原生 49.52 px，按任务配对区间 −12.60 至 −0.83 px。距接触 32 步时的配对区间跨零。冻结原生动作头在 16 步前的平移命令偏差，背景原图中位 0.07096，仅恢复 clean 腕部后 0.04164，35/40 个配对更接近原 clean 命令。定位误差与动作偏差秩相关约 0.01。诊断复制的画面已清理。[定位](alignment/v250_background_pregrasp_replay/verified_registered.json) · [动作](alignment/v251_pregrasp_action_causality/verified.json) · [配对分析](alignment/v251_pregrasp_action_causality/localization_action_link.json)

原始 clean-only 教师置信度门控通过代码与独立数据核验，47 个验证窗与一直使用 DINOv2 的预测误差逐案一致，不增加分支。[置信度结果](alignment/v252_clean_teacher_confidence/verified.json)

新的冻结 DINOv2 腕部注意力 `v253` 在全部 142 个独立 clean 窗口对动作产生可测变化，完整和首四步 MAE 较原生 +0.866%／+0.392%，通过固定准入。H100 `7222699` 与 CPU `7222700` 完成。教师中位 16.06 ms，未计额外注意力，位置错位控制的 clean 动作误差更低。[新分支验证](alignment/v253_dino_wrist_action_bias/verified.json)

首次 v253 闭环准入因嵌套旧容量封装递归退出，零策略分片已启动。保留旧源码和日志。原函数作用域修复与模拟首导入检查通过，CPU `7222821` 已实际运行容量复核。[恢复](alignment/v253_dino_wrist_action_bias/recovery_submission.txt)

v253 复核通过，含预留 399.905 GB。首个分片因内部标识含数字被旧评测入口拒绝，零计分。修正后 `7222931` 和 H100 `7222932` 实际进入固定 clean 分片，首例成功。Plus 按原清单在 clean 分片之后运行。[实际调度](alignment/v253_dino_wrist_action_bias/development/dispatch.json)

DINOv2 腕部辅助训练 `v248` 新增 2,500 次更新已独立核验，中点 checkpoint SHA 匹配，动作 MAE 比同预算原生低 0.287%，自身隔离腕部定位仍为 34.41 px。继续预锁 5,000 次续训及端点闭环。[中点验收](alignment/v248_wrist_target_residual/production/verified_12500.json)

夹爪相对表面朝向 `v242` 已独立核对完整 5,000 次新更新、1,250 个辅助槽和终点的真实全状态恢复。朝向误差 24.287°→24.242°，动作 MAE 相对同预算原生高 0.168%，配对区间跨零。真实闭环控制器 `7220865` 已开始准备固定开发集。[终点验收](alignment/v242_grip_surface_orientation/production/verified_15000.json)

朝向旧控制器和第一次恢复均因封装容量递归在计分前退出，`7222994` 继续同一 15k 权重。`v248` 仅更换待训练结束的原评测控制器，等同一 H100 `7221851` 完成。夹爪相对表面位置 `v237` 全部实际闭环已独立验收，clean 19/20 对同预算 20/20，Plus 58/120 对 66/120，背景 11/40 对 12/40。[控制器恢复](alignment/v254_orientation_dispatch_recovery/README.md) · [全量位置配对](alignment/v237_grip_relative_surface/development/matched_results.json)

## 2026-11-21 同状态背景定位直接诊断

腕部 DINOv2 分支新增 750 次优化更新和 187 次辅助已独立验收。与自身 10k 起点比较，142 个固定动作窗 MAE 低 0.305%，示范配对区间跨零，24 条 held-out 示范的定位误差均值仍为 34.41 px。暂按固定 15k 终点继续。[750 次更新核验](alignment/v248_wrist_target_residual/production/verified_10750.json)

40 个已暴露背景起点配对的双相机 RGB、物理状态与定位审计已验收。腕部背景定位误差为任务／本体先验 87.51 px、加原生 87.94 px、加 DINOv2 87.77 px，DINOv2 对原生配对区间 −15.10 至 +15.22 px。外部加 DINOv2 仍为先验的 45.83 px。首版在 14×14 轮廓传入 196 格评分函数时退出，改正维度后沿用同任务、系数和输入。冻结教师只在 clean 原始训练示范拟合，已暴露 Plus 仅用于诊断。CPU 重放恢复 20 个 clean 起点和 40 个预抓取物理快照，实际物体位置与档案逐值一致。[首帧逐案](alignment/v249_background_target_localization/verified.json) · [抓取前复测](alignment/v250_background_pregrasp_replay/README.md)

预抓取渲染复现了 MuJoCo 前向的四元数舍入，并确认从快照重新计算的本体读数与原步进观测在首例最多差 `4.45e-4`。保留两次失败。恢复改走两环境的同一段真实已存 clean 指令，观测直接来自 `step()`，逐值核对两边的状态、相机、轮廓和本体，并保留原协议的时刻与评分。H100 `7222235` 已通过最先五个 clean 起点的真实步进前置检查。[恢复和错误](alignment/v250_background_pregrasp_replay/README.md)

已独立读回两种背景的全部 80 个预抓取配对。物理和本体逐值一致，腕部相机和真轮廓均精确 80/80。外部相机位置分量最大差约 0.050 mm，轮廓 IoU 最低 0.9847。评分使用各自场景的真轮廓并单列精确视角。新 H100 `7222321` 已进入真实渲染，独立 CPU `7222322` 等结果。[全量几何证据](alignment/v250_background_pregrasp_replay/geometry_readback_7222235.json) · [评分规则](alignment/v250_background_pregrasp_replay/registered_plan.json)

朝向 12.5k 已独立验收 2,500 次新更新与中点可恢复 checkpoint。持出角误差 24.2869° 降到 24.2633°，配对区间跨零。同预算原生动作 MAE 高 0.040%，区间跨零。高度与深度均完成 20 个 clean 和 120 个 Plus。两组 clean 均为 20/20，Plus 为高度 62/120、深度 68/120、同预算原生 66/120、原 10k 策略 72/120。背景为高度 11/40、深度 12/40、同预算原生 12/40，深度与匹配原生逐例相同。表面位置前 60 个 Plus 为 33/60 对 36/60。[朝向中点](alignment/v242_grip_surface_orientation/production/verified_12500.json) · [闭环配对](alignment/reports/native_geometry_prefix_140_140_80_0_20261121.json)

## 2026-11-21 腕部目标定位与 clean-only DINOv2 对齐

恢复提取通过固定参数名校验，前次冻结后指纹误报未改动模型。新旧原生特征在固定 337 个训练和 50 个验证窗均逐值相同。独立 24 条 clean 示范的腕部位置误差为先验 35.43 px、加原生视觉 34.41 px、加 DINOv2 30.36 px、DINOv2 错位 35.48 px。相对先验和错位的配对描述区间均低于零。只用同帧目标和真实干扰物学习相对排序，DINOv2 腕部与位置先验均为 90.6%，单独全图定位误差超过 100 px。保留有验证支持的腕部位置修正作为监督。[冻结验收](alignment/v246_pregrasp_target_localization/verified_comparison.json) · [真实干扰物](alignment/v247_pregrasp_target_ranking/verified.json)

新 v248 将 148 条 clean 训练示范上的五折排除同示范 DINOv2 修正图接到原生策略实际读取的当前腕部格。H100 `7221704` 在 18 个窗口验证视频 LoRA 非零梯度，资格作业未更新权重。CPU `7221796` 实际通过训练与恢复预检，测得共享占用加预留为 399.805 GB。原生 5,000 步续训 H100 `7221851` 已独立验收首四次实际优化更新，142 个动作起点与前三次普通损失匹配原生，首次辅助加权梯度范数为 0.000348。直接评测控制器 `7221852` 等训练终点和恢复核验。旧 learned32 和独立新动作头保持暂停。[方法](alignment/v248_wrist_target_residual/README.md) · [首四次实训](alignment/v248_wrist_target_residual/production/verified_10004.json)

夹爪相对表面位置独立验收 5,000 次新增更新与完整恢复。动作 MAE 比匹配 15k 原生低 0.092%，区间跨零，clean 为 19/20 对 20/20，首批 Plus 为 16/20 对 17/20。已验收的相对深度前 80 Plus 是 49/80 对 48/80，背景各 10/28。高度前 80 Plus 是 43/80 对 48/80，背景 9/28 对 10/28。分片按固定方案继续。[训练验收](alignment/v237_grip_relative_surface/production/verified_clean_15000.json) · [同预算配对结果](alignment/reports/native_geometry_prefix_100_100_40_0_20261121.json)

## 2026-11-21 完整夹爪滤波与抓取前定位

夹爪滤波完整验收 20 clean／120 Plus，clean 与原生同为 20/20，Plus 为 71/120 对 72/120。背景各 13/40、光照各 36/40、传感器 22/40 对 23/40。44 条 Plus 实际改过指令，零败转胜。高度第二批验收后累计 22/40，对同预算原生 24/40，较匹配对照 1 升 3 降，四个翻转均为光照。相对深度继续固定第二片。[完整滤波](alignment/v238_gripper_filter_direct/development/paired_v184.json) · [已验收几何配对](alignment/reports/native_geometry_prefix_40_60_0_0_20261121.json)

基于原始 clean 物理事件的新读出锁定接触前 16–80 步的下一件目标。外部相机有 152 条训练和 25 条独立验证，腕部为 148 和 24。目标真掩码和未来事件信息不进入特征提取或预测。真实 H100 `7221318` 和独立 CPU `7221319` 已提交。[方法与回执](alignment/v246_pregrasp_target_localization/README.md)

## 2026-11-21 全量目标接近诊断与深度渲染恢复

朝向实际 750 个新增更新、187 次辅助的中途验证已独立验收。持出角误差 24.2869°→24.2726°，动作 MAE 相对 10k 起点低 0.404%。两项配对区间跨零，无 10,750 同预算原生值。既定 15k 继续。[朝向中途](alignment/v242_grip_surface_orientation/production/verified_10750.json)

更早真实成功接触的三维位移读出 `7221243` 完成，独立 17 条示范上本体／任务 50.85 mm、加几何 33.99 mm、再加正确视觉 36.18 mm、错位 42.28 mm。正确视觉相对几何和错位的配对区间跨零。保持该目标为诊断，无新增策略训练。[早期接近读出](alignment/v245_early_grasp_approach/verified.json)

抓取前短时转角 CPU 读出已完成。独立 27 条示范上加入正确腕部视觉为 2.92°，本体与轮廓为 2.54°，错位视觉也为 2.92°。真正转动至少 5° 的仅五条。该 2–16 步目标不进入新策略训练。深度恢复分片严格重置与 IPC 通过，已进入固定 Plus 计分。[真实读出](alignment/v244_grasp_rotation_readout/verified.json) · [接续实际状态](alignment/v229_wrist_depth_policy/development/shard2/GPU_7221026/status.json)

固定 60 条无渲染物理回放及独立验收已完成，归档目标体位置逐时刻一致。双指同时进入参考物体 2 cm 内，clean 成功 20/20、背景成功 13/13、共同背景失败 7/24。共同失败中 11 案未碰目标，10 案连单指都一直在 2 cm 外。新的原始 clean 真实接触转角读出 `7221036` 已提交，验证腕部特征是否能读出从当前到实际成功抓取的末端旋转。[物理归档](alignment/v243_target_approach/verified.json) · [新 clean 诊断](alignment/v244_grasp_rotation_readout/README.md)

相对深度第二片 Plus 先在两路 RGB 严格重置阶段退出，计分和策略动作均为零。保留 40 条已验收成绩，在通过相同合同的备用节点接续 `7221026`。高度原作业不受影响。[回执](alignment/v235_geometry_checkpoint_recovery/renderer_resume_depth.json)

## 2026-11-21 深度和高度首批 Plus 与目标接近诊断

相对深度和高度各自首批 Plus 已完整验收，同预算原生三组同为 17/20，逐案无翻转。较共同 10k 的 18/20，三组都是同一个背景案退化。Clean 各 20/20。滤波累计 100 个 Plus 为 68/100 对同权重 69/100，仍无败转胜。[两组首批配对](alignment/reports/native_geometry_prefix_40_40_0_0_20261121.json) · [滤波逐案](alignment/v238_gripper_filter_direct/development/verified_filter_prefix_120.json)

区分没接近目标与已经接近后仍抓不住的无渲染 CPU 诊断已实际在四条既有动作上通过。任务 8 的对应背景失败仍碰到目标，双指最接近时较远指垫距目标 24.7 mm，同起点 clean 为 10.0 mm。初始状态及全轨迹目标位置逐值匹配。已提交固定 60 条完整重放 `7220945` 与独立汇总 `7220946`；无新增策略、成绩或 Plus 拟合。[试跑和全量作业](alignment/v243_target_approach/README.md)

## 2026-11-21 朝向实际梯度与原生对照训练准入

朝向 CPU 准入完成，含全部当前预留 399.599 GB。固定 926 个辅助训练窗，覆盖 270 条示范。正式 H100 `7220864` 已分配，从同一 v184 10k 进入原生加载。闭环控制器 `7220865` 等其完整 15k 恢复。[训练与后续依赖](alignment/v242_grip_surface_orientation/production/submission.json)

朝向实训首四次已独立验收。固定 142 个起点动作窗与前三次普通更新均匹配原生，起点角误差 24.286865°。第 10,004 步正式辅助进入五个选定腕部格，视频 LoRA 加权梯度范数 0.000412。GPU 继续固定终点。[实际更新](alignment/v242_grip_surface_orientation/production/verified_start_4.json)

深度和高度 15k 的首批 clean 均完成并独立验收为 20/20，两个对照也都是 20/20，逐案起点完全相同。两套首批 Plus 已分配，当前没有已验收的 Plus 分数。[clean 配对](alignment/reports/native_geometry_prefix_20_20_0_0_20261121.json)

局部表面朝向 H100 `7220836` 完成，全部十任务、20 个原始 clean 样本都确认了当前腕部格和视频 LoRA 的实际梯度。未加权辅助／动作梯度中位 38.41、p95 579.97，正式分支沿用已经验证的 30 原始训练窗校准。CPU `7220853` 已实际运行，独立从同一 v184 10k 接续固定 5,000 步，共用原生对照的普通训练顺序，自动接续固定 20 clean 和 120 Plus。当前尚未记录朝向策略的更新或闭环成绩。[实际资格](alignment/v242_grip_surface_orientation/gradient/GPU_7220836/completed.json) · [准入回执](alignment/v242_grip_surface_orientation/admission_submission.txt)

深度和高度两个接续控制器通过 400 GB 容量检查，固定首批 clean GPU 已进入计分。夹爪滤波累计验收 80 条 Plus，候选 52/80、同权重 53/80，零反转为成功，仍只有一个传感器案例退化。其余固定案例在跑。[原生闭环接续](alignment/v235_geometry_checkpoint_recovery/README.md) · [滤波逐案](alignment/v238_gripper_filter_direct/development/verified_filter_prefix_100.json)

## 2026-11-21 深度与高度 15k 验收及闭环准入接续

局部朝向全量细射线读出已完成。独立 59 条 clean 示范的 679 格，正确视觉角度误差 24.29°，对照为基础几何 31.11°、同帧错位视觉 30.61°、另给中心三维位置 30.98°。三个按示范配对区间均支持视觉增益。H100 `7220836` 已提交，以原生 784 接口检查辅助目标是否在实际动作读取层给视频 LoRA 非零梯度，尚无新策略更新或闭环分数。[独立读出](alignment/v242_grip_surface_orientation/full/verified.json) · [GPU 资格](alignment/v242_grip_surface_orientation/gradient/submission.txt)

合并 37 套已完成原生接口设置的 5,180 条存量成绩。开发集单策略最高 72/120。按已知成败逐案例取事后并集为 82/120，背景 16/40；4 个任务的四个背景案例全部共同失败。24 个共同背景失败的 v184 物理回放中 10 个从未接触归档跟踪的目标物，1 个只碰到另一件，8 个碰到参考物却没有持续抓取或移动 2 cm，5 个已移动参考物。融合同族策略的事后覆盖仍有明显缺口，优先检查接触和定位相关的视觉监督。[完整成绩与事后并集](alignment/reports/native784_control_ceiling_20261121.json) · [归档物理阶段](alignment/reports/native784_persistent_background_physics_20261121.json)

固定夹爪滤波累计 60 个 Plus 为 40/60，对同权重 41/60，仍是同一传感器案例退化，零新增成功。背景 10/20 持平，光照 18/20 持平。剩余固定分片继续。[验收数据](alignment/v238_gripper_filter_direct/development/verified_filter_prefix_80.json)

相对深度和竖直高度两组全部 5,000 新增更新完成，实际 GPU 恢复与 CPU 独立终点验收通过。相对同预算原生，持出动作 MAE 分别 −0.060% 和 +0.167%，按示范区间均跨零。初次两组闭环未评分，容量程序把只写个人盘的法向 CPU 作业标成未登记任务，实测和预留低于 400 GB。保留旧作业与账本，已登记这些任务并从同一权重和清单启动 `7220741`、`7220742`。[终点及恢复回执](alignment/v235_geometry_checkpoint_recovery/README.md)

抓空开度反馈的 343 条 clean 示范和独立汇总已完成，339 条复现原终点。无接触命中 8/9，稳定双指类误报按示范等权 4.55%，其余接触报警 63.82%。无接触验证示范少于预锁门槛，未部署该规则。[真实独立结果](alignment/v241_proprio_grasp_feedback/verified.json)

## 2026-11-21 局部表面朝向试跑与滤波第二批

夹爪相对表面 12.5k 已独立验收。实际 2,500 次新增更新、625 次辅助，权重收据与落盘哈希一致。142 个持出窗的动作 MAE 比同预算原生低 0.092%，按示范配对区间跨零。表面误差相对自身起点由 40.273 降至 40.223 mm，闭环无本分支分数。[中点验收](alignment/v237_grip_relative_surface/production/verified_clean_12500.json)

从原始 clean 腕部已有米制深度检查夹爪坐标下的局部法向。粗网格持出只有 17 条示范，未达预锁门槛。独立细射线试跑在相同 165 个验证图块上得到 86 个标签，粗网格只有 3 个。细方式覆盖 8 条验证示范，粗方式 2 条。全量 CPU 数组 `7220615` 已分配，`7220616` 依赖十任务完成后复算原生动作首读取层在独立示范上的角度误差。仅复用 clean 和已存冻结特征。[两种几何标签与回执](alignment/v242_grip_surface_orientation/README.md)

固定滤波已独立验收前 40 个 Plus，累计 28/40 对同权重原策略 29/40，唯一翻转是一例传感器从成功到失败。该案前 228 条实际命令完全一致，首次差异只在夹爪。阈值和剩余案例固定。只用原始 clean 示范的开度反馈数组继续真实重放，替代汇总 `7220548` 用 Slurm 原始子任务号核对，不重跑任何示范。[滤波结果](alignment/v238_gripper_filter_direct/development/verified_filter_prefix_60.json) · [实际命令](alignment/v238_gripper_filter_direct/development/outcome_flip_command_audit_prefix60.json) · [汇总接续](alignment/v241_proprio_grasp_feedback/array_audit_submission.txt)

## 2026-11-21 滤波首批 Plus 与夹爪本体反馈

固定夹爪滤波首个 20 案 Plus 分片已独立验收。与同一 checkpoint 原策略均为 18/20，逐案零翻转。五条轨迹实际执行过编辑，其余十五条命令逐字节相同。第二个 Plus 分片 `7220422` 已分配。[Plus 首批逐案](alignment/v238_gripper_filter_direct/development/verified_filter_prefix_40.json)

新 CPU 抓空反馈只用原始 clean 的 279 条训练和 64 条隔离验证示范，复算第八步闭爪后的真实物体接触与现有夹爪开度。训练侧校准一个阈值，按预锁门槛核查独立示范。已通过时序合成测试，数组 `7220414` 开始实跑，汇总 `7220415` 等各任务成功。无额外策略训练或新评测提交。本次 32-token 接口和独立新动作头保持暂停。[方案与回执](alignment/v241_proprio_grasp_feedback/README.md)

60 条 v184 归档回放逐值复核显示，26 个共同背景失败中 10 案曾持续闭爪但最近三帧没有任务物体接触，其中 7 案此前也没有接触。20 个成功 clean 中 2 案同样出现并后来自行碰到任务物体。旧遥测未保存开度，只用于诊断机会和误干预风险。[原始回放复算](alignment/v241_proprio_grasp_feedback/archived_goal_contact_opportunity.json)

## 2026-11-21 滤波 clean 验收与同物体跨帧标签

夹爪短反转滤波 20 个 clean 已完整验收，与同 checkpoint v184 均为 20/20。五条轨迹实际执行过夹爪编辑，另外十五条执行动作数组与旧对照逐字节相同，650 个规划与发送的动作块哈希通过。首个真实 Plus 分片 `7220036` 已开始。[完整 clean 配对](alignment/v238_gripper_filter_direct/development/verified_filter_prefix_20.json)

`7220036` 在零动作的渲染 RGB 重置阶段退出，物理初态与本体读数一致。恢复控制器 `7220151` 保留原失败和已验收 clean，在实际已通过相同渲染合同的备用节点提交 `7220213`，权重、清单和重置断言保持。[零动作恢复](alignment/v238_gripper_filter_direct/recovery_submission.json)

接续 `7220213` 已通过全部四项严格重置和 IPC 动作检查，进入原首个 Plus 分片计分。[恢复后状态](alignment/v238_gripper_filter_direct/development/shard1/GPU_7220213/status.json)

夹爪相对表面对齐第 750 次更新后的 142 窗动作 MAE 比共同起点低 0.39%，近物体表面三维误差基本持平，按独立示范配对区间均跨零。该里程碑没有同预算原生读数，仍按 15k 固定终点执行。[首个中间验证](alignment/v237_grip_relative_surface/production/verified_clean_10750.json)

新 CPU 已从原始 clean 腕部画面锁定 200 对训练、41 对隔离图块。正例同一物体近似物理表面，负例同一物体不同部位。持出 14 条示范、6 个任务，正负间距中位数 10.0／36.6 mm。冻结 H100 `7220086` 和独立 CPU `7220087` 已提交，用于测量原生视觉特征是否保留这种局部区分。[原始数据与实际依赖](alignment/v239_object_surface_correspondence/README.md)

同物体跨帧冻结读出已验收。原始余弦在 14 条隔离示范等权的正确配对率为 86.8%，额外训练度量 79.3%，同网格近邻 60.1%，错位特征 48.2%。训练度量没有改善原始特征，本轮无策略更新。[独立评分](alignment/v239_object_surface_correspondence/verified_readout.json)

同步外部／腕部的局部物体表面覆盖也已完成。持出有 81 个同物体双视角观察，按双向误差和同物体干扰物理间距筛选后，只覆盖 5 条独立示范的 7 格；训练有 31 条原始示范的 46 格。当前保留为数据覆盖诊断。[配对统计](alignment/v240_stereo_object_surfaces/README.md)

## 2026-11-21 几何中点落盘、夹爪实训启动及固定滤波闭环

相对深度和竖直高度都已把累计 12.5k checkpoint 实际保存，并独立比对磁盘哈希。相对同预算原生，全段动作 MAE 分别下降 0.144% 和 0.151%，按示范重采样区间均跨零。深度新旧重放的中点验证逐字节一致。两组继续到 15k。夹爪相对表面已独立验收前 103 次真实更新和 25 次辅助，142 个起点持出动作窗与前三次普通损失均匹配原生。首次辅助直接作用于 6 个当前腕部图块，加权梯度到视频 LoRA，范数 0.000174。[深度中点](alignment/v229_wrist_depth_policy/production/verified_clean_12500_matched.json) · [高度中点](alignment/v232_wrist_height_policy/production/verified_clean_12500_matched.json) · [夹爪实训](alignment/v237_grip_relative_surface/production/verified_start_103.json)

CPU 独立解压两份 12.5k 存档，分别确认 336 个策略参数和 336 个有效 AdamW 槽位，全部优化计数为 12,500，并含 CPU/CUDA 随机状态。该复核确认文件可反序列化，终点仍执行真实 GPU 恢复和动作对比。[checkpoint 内容](alignment/v235_geometry_checkpoint_recovery/verified_midpoint_payloads_12500.json)

复用原始物理回放的 120 条归档轨迹，分析六套策略都失败的 26 个背景案。v184 有 11 案未碰到任何已记录的应移动物，1 案只碰到另一件，9 案碰到 clean 首个目标物却没有连续三步的闭爪双指接触或 2 cm 位移，5 案已移动该物。另从 v184 完整动作档复算固定短反转滤波，20 个已失败 Plus 案可触发，背景 15 个。相同 v184 checkpoint 和固定 20 clean／120 Plus 的直接控制器 `7219855` 已完成容量和 CPU 测试，首个 clean H100 `7219899` 已分配，尚无新成绩。[物理阶段](alignment/reports/shared_failure_grasp_stages_6arms_20261121.json) · [滤波实机协议](alignment/v238_gripper_filter_direct/README.md)

滤波首片已通过实际 IPC 和初态检查，前三条模拟器轨迹的 94 个动作块逐一通过过滤后与传输端哈希核验，三例均未触发编辑。该条证据只确认实际接口与初态，尚待整批验收。[实机动作核验](alignment/v238_gripper_filter_direct/development/verified_first_worker_trace.json)

夹爪相对表面实训前 750 次已全部通过有限值、窗口顺序和梯度核对，含 187 次实际辅助。首个中途持出仍在计算。[训练前缀](alignment/v237_grip_relative_surface/production/verified_start_750.json)

## 2026-11-21 夹爪相对目标物表面覆盖与八层新验收

相对夹爪的目标物 3D 标签已完成真实 CPU 验收。固定 276 条原始训练示范的 4,978 个腕部图块，以及 62 条独立示范的 1,063 个持出图块，两边均覆盖十任务。持出中有 671 格处于夹爪 12 cm 内，覆盖 50 条示范、9 个任务。标签来自原始数据的通过验证的目标物轮廓、深度和腕部外参。冻结读出和真实梯度 H100 7219574 已提交，独立 CPU 7219575 依赖其成功后复算。[标签源与方法](alignment/v237_grip_relative_surface/README.md)

相对夹爪读出和独立核验均已完成。全体独立示范上，正确腕部视觉的三维误差 40.27 mm，几何及错位对照 49.37 与 47.32 mm。夹爪 12 cm 内正确视觉 36.06 mm，对照 42.03 与 40.90 mm。四个配对比较的描述区间均支持改善，且十任务真实训练样本的损失梯度到达视频 LoRA。修正已有几何作业的容量登记名称后，重新准入 `7219740` 完成，含预留 399.295 GB。正式 5,000 步续训 `7219751` 已分配，固定闭环 `7219752` 等终点。[独立指标](alignment/v237_grip_relative_surface/verified_readout.json) · [实训与依赖](alignment/v237_grip_relative_surface/production/submission.json)

八层表面对齐全套完成，Plus 64/120 对匹配原生 66/120，6 例败转胜、8 例胜转败，任务配对净差区间 −8.33 至 +4.17 pp。clean 同为 20/20；共同的 v184 10k 为 72/120。相对深度与竖直高度重放的第 750 次更新持出文件已通过同原作业 SHA-256 等值验证，且分别有 1,244 和 1,131 条真实更新与旧轨迹逐字节相同。[完整评测](alignment/v223_all_reader_surface/development/matched_results.json) · [恢复复核](alignment/v235_geometry_checkpoint_recovery/verified_replayed_10750_1244_1131.json)

## 2026-11-21 共同背景失败复算与腕部历史随机项验证

六套使用原生接口、已完成整套开发评测的策略在同 120 个 Plus 案例上逐条配对，共同失败 43 例。背景纹理 26/40 六组全失败，传感器 14/40，光照 3/40。即使按事后结果为每案从六套策略里选一套，也只覆盖 77/120，其中背景 14/40。这个并集只用来判断方法互补性，没有部署这项选择。[逐案与检查点证据](alignment/reports/native784_shared_failures_6arms_20261121.json)

复用 v184、原生 15k 与单层表面对齐的存量动作，对 360 个首块核对相同初始物理状态、本体状态和随机数。共同背景失败在三组的第一条平移命令上相对于各自 clean 偏移中位数较大，但计算整个首个 8 步块时，偏移中位数反而略低。该事后结果没有提供可靠的首段偏移分流阈值。[实际动作](alignment/reports/native784_shared_failure_initial_commands_20261121.json)

腕部历史配准的第二项检查在相同的 142 个 held-out clean 窗口固定像素和动作随机数，分别重采当前 VAE、历史 VAE 或视频未来位置的噪声。H100 `7219393` 与独立 CPU `7219394` 都已完成。姿态投影后同时重采两帧的全动作段波动相对原生仅降 0.41%，区间跨零；44 个过去 8 帧腕部平移至少 2 cm 的触发窗变化 +0.05%，区间也跨零。该融合暂无稳定的去噪证据，未新增闭环。[独立验收](alignment/v236_wrist_history_reliability/verified.json)

八层表面对齐新验收至 80 个 Plus，45/80 对匹配原生 48/80，clean 各 20/20。两条几何重放的早期 652／541 次新增更新与旧日志逐行吻合，深度的 10,750 持出验证也已确切重现。两个终点评测均等待 15k 保存及恢复通过。[八层逐案配对](alignment/reports/verified_native784_prefix_140_140_140_140_140_100_20261121.json) · [实训前缀](alignment/v235_geometry_checkpoint_recovery/verified_live_652_541.json)

## 2026-11-21 腕部历史动作检查完成，几何 checkpoint 保存已修复并重放

腕部历史 H100 `7219175` 正常结束并通过独立 CPU 复算。142 个原生动作窗口逐值复现，姿态投影历史特征使 67 窗动作变化。按 71 条独立示范配对，姿态投影的全段动作 MAE 为 0.01205044，原生 0.01205063，同格历史 0.01204234。全段与首四步相对两条对照的区间均跨零。本轮这一方法没有闭环成绩。[动作复算](alignment/v234_wrist_history_screen/verified.json)

相对深度原作业完成 2,500 次更新和同预算持出验证后，保存遇到 `KeyError: 'sources'`，没有可恢复的中点权重。独立验收的动作 MAE 比匹配原生低 0.14%，示范配对区间跨零。竖直高度复用同一保存入口。独立适配已用实际 gzip 格式验证两份计划能保存并恢复非零优化器状态。两条按原预算重放的 H100 `7219300`、`7219302` 已逐值复现各自的 10k 起点及首批真实更新。旧高度作业及未启动的控制器已停止，原始记录保留。闭环控制器 `7219301`、`7219303` 等待恢复后的同一 15k 终点。[恢复证据](alignment/v235_geometry_checkpoint_recovery/README.md)

八层表面对齐前 60 个 Plus 为 33/60，同预算原生 36/60，两例败转胜、五例胜转败。clean 各 20/20，剩余固定分片继续。[逐案例](alignment/reports/verified_native784_prefix_140_140_140_140_140_80_20261121.json)

## 2026-11-21 双指接触与单层表面对齐完成，腕部历史读取开始核对

两个对齐候选的固定闭环都已验收。同预算原生 15k 和两个候选的 clean 均为 20/20。双指接触 Plus 67/120 对 66/120，5 例败转胜、4 例胜转败，按任务配对的净差区间为 −4.17 至 +5.00 个百分点。单层表面对齐也是 67/120 对 66/120，7 例败转胜、6 例胜转败，区间为 −3.33 至 +5.00 个百分点。同一批案例的旧 v184 为 72/120。八层表面对齐的首个 Plus 分片为 16/20，匹配原生为 17/20，完整评测继续。[独立汇总](alignment/reports/verified_native784_prefix_140_140_140_140_140_20261121.json) · [双指配对](alignment/v216_contact_direct/development/matched_15000_verified.json) · [单层配对](alignment/v221_surface_consistency/development/matched_results.json) · [八层已验收分片](alignment/v223_all_reader_surface/development/verified_plus_prefix20.json)

仅用原始 clean 持出示范，按实测腕部姿态把当前台面位置投到 8 帧前。在两条读取方式均落在已核验台面上的 135 个图块中，按 9 条独立示范平均的三维对应误差由 34.8 mm 降至 12.0 mm。通过 CPU 准入后，H100 7219175 已分配，固定 142 个 clean 窗口上比较原生输入、直接取旧网格和按姿态取旧网格的动作误差。只读现有权重。[几何复算](alignment/v233_wrist_geometry_transport/verified.json) · [动作验证](alignment/v234_wrist_history_screen/README.md)

竖直高度的前 750 次更新独立核验通过，其中 187 次确认有非零辅助梯度。相比共同的 10k 起点，持出的动作 MAE 降 0.28%，高度 MAE 从 46.042 mm 到 46.031 mm，两项按独立示范配对的区间均跨零。本步暂无同预算原生读数，两个几何分支继续按原有终点执行。[高度中间验证](alignment/v232_wrist_height_policy/production/verified_clean_10750.json)

## 2026-11-21 竖直高度实训与两条几何评测入口恢复

竖直高度 CPU 准入 7218794 正常完成，固定 521 个训练视角／220 条原始示范，持出 100 个视角、1,317 个图块对／50 条独立示范。H100 7218795 已分配，使用与腕部深度相同的普通训练窗和原生接口。[训练计划](alignment/v232_wrist_height_policy/README.md)

竖直高度当前前 107 次真实更新已独立验收，142 个起点持出动作窗和前三次普通损失逐值复现，首次辅助直接梯度覆盖 23 个当前腕部图块。八层表面对齐的首批 clean 已验收 20/20。双指接触前 100 个 Plus 为 64/100，对照同为 64/100；单层表面前 80 个为 49/80，对照 48/80。[高度启动](alignment/v232_wrist_height_policy/production/verified_start_7218795.json) · [八层 clean](alignment/v223_all_reader_surface/development/verified_clean_prefix20.json) · [已验收 Plus](alignment/reports/verified_native784_prefix_140_140_140_120_100_20261121.json)

集成测试复现了两条几何闭环共用旧入口的 TypeError。两个入口用已有 140 个固定案例核对后，未启动的控制器被替换。原计划、普通训练和评测范围签名均保留。新相对深度 7218884 和竖直高度 7218885 等实际训练终点。[闭环接续证据](alignment/v232_direct_recovery/README.md)

八层表面对齐完成实际 5,000 次更新和 checkpoint 恢复。与相同训练序列的原生 15k 比较，持出动作 MAE 高 0.13%，按示范配对区间跨零。闭环正在跑首批 clean。[终点验收](alignment/v223_all_reader_surface/production/verified_clean_15000_matched.json)

## 2026-11-21 深度实训继续，竖直高度读出完成

注意力残差完整 120 个开发 Plus 为 67/120，同 checkpoint 旧 v184 为 72/120，clean 均 20/20。双指接触前 80 个 Plus 降回与匹配原生持平的 48/80。腕部相对深度实训 7218410 的首次 750 步及 187 次辅助更新已独立核验。持出动作 MAE 相对旧 10k 降 0.62%，相对深度误差变化 +0.016%、区间跨零。该步无同预算原生记录。[最新闭环](alignment/reports/verified_native784_prefix_140_140_140_100_80_20261121.json) · [750 步持出](alignment/v229_wrist_depth_policy/production/verified_clean_10750.json)

竖直高度读出 7218554 正常完成。独立 50 条原始 clean 示范的 1,317 个配对上，真实腕部视觉的 MAE 为 46.05 mm，低于姿态坐标 52.27 mm 和错位视觉 52.59 mm。高低排序差 +1.70 个百分点，按示范区间跨零。已提交按任务固定取样、只读策略的 CPU 7218631 与 H100 7218632。[高度读出](alignment/v230_gravity_height_readout/verified.json) · [梯度作业](alignment/v231_gravity_height_alignment/submission.json)

竖直高度 H100 7218632 完成，十个任务各一个固定训练视角均确认非零视频 LoRA 梯度。原始辅助梯度相对于动作梯度的中位 3.67 倍，p95 14.76 倍。无策略更新。[梯度独立验收](alignment/v231_gravity_height_alignment/verified_gradient.json)

单层表面对齐与双指接触前 60 个 Plus 均为 38/60，匹配原生 36/60；当前单层净增来自传感器，双指来自背景和光照。八层表面对齐在同预算 12.5k 的持出动作 MAE 降 0.11%，配对示范区间跨零。[闭环配对](alignment/reports/verified_native784_prefix_140_140_120_80_80_20261121.json) · [八层中点](alignment/v223_all_reader_surface/production/verified_clean_12500_matched.json)

双指接触的 60 个已验收 Plus 开发案例为 38/60，对匹配原生 36/60。净增两例，新增的第三片没有额外变化。注意力残差的前 100 个为 63/100，同权重旧 v184 的对应范围为 69/100。[独立配对](alignment/reports/verified_native784_prefix_140_140_120_80_60_20261121.json)

相对深度实训 7218410 继续执行。新 CPU 7218554 用已核对的原始 clean 腕部相机外参，把 camera-Z 转到世界竖直方向后在固定独立示范上核对真实首读取层特征。人工几何及坐标方向已通过，无新增策略训练或闭环。[竖直高度方案](alignment/v230_gravity_height_readout/README.md)

## 2026-11-21 腕部深度配对训练与完整 Plus 分片

固定 Plus 开发 120 案已完整验收。原生 15k 与位姿先验均为 66/120，旧 v184 为 72/120，三者 clean 20/20。双指接触和单层表面对齐在前 40 案均为 26/40，对匹配原生 15k 的 24/40。双指两次败转胜为背景与光照。单层四次败转胜、两次胜转败，传感器净增两案。[逐案配对](alignment/reports/verified_native784_prefix_140_140_100_60_60_20261121.json)

腕部米制相对深度从同一 v184 10k 权重和 AdamW 接续 5,000 普通更新，复用已完成的原生 15k 对照。CPU 7218409 锁定 529 个腕部监督训练窗／225 条原始示范及 104 个腕部持出窗／50 条独立示范；普通目标仍覆盖 308 条训练示范。H100 7218410 已分配，直接闭环 7218411 等恢复验收终点。[实现与执行](alignment/v229_wrist_depth_policy/README.md)

H100 7218410 已写入真实更新。共同 142 个持出窗和首次三步动作／视频损失逐值匹配，10k 起点的辅助系数实测 0.0041905613；第 10,004 步产生非零的实际腕部监督和视频 LoRA 梯度。[训练日志](alignment/v229_wrist_depth_policy/train-7218410.log)

## 2026-11-21 已验收的前 100 个 Plus 与相对深度对齐

原生 15k、位姿先验和旧 v184 在同一前 100 个 Plus 分别为 64、63、69；残差前 60 个为 36 对 41。双指接触完成首 20 个 Plus，18/20 对匹配原生 15k 的 17/20，唯一差异为一个背景案例败转胜，旧 v184 同批也是 18/20。五种候选的 clean 均为 20/20。单层表面对齐首批 Plus 已分配。[五组逐案配对](alignment/reports/verified_native784_prefix_120_120_80_40_20_20261121.json)

完整深度标签接受 2,182/2,862 个视角。固定持出读出比较 50 条隔离示范、1,908 个同视角图块对。分相机拟合后，腕部的视觉 MAE 0.2820 对坐标 0.3228，深浅符号准确率差异区间跨零；外部相机视觉 MAE 0.0736 对坐标 0.0788，增量区间也跨零。无新策略训练。[标签审核](alignment/v227_clean_metric_geometry/admitted/verified.json) · [分相机读出](alignment/v228_action_metric_depth/verified_view_isolation.json)

v228 H100 7217995 正常完成。独立 CPU 验收了 20/20 个真实双视角案例，缓存逐值一致、监督有直接选中格梯度并传到视频 LoRA。腕部原始辅助梯度范数中位为动作梯度的 19.06 倍，显示未来实际训练需先校准损失量级。模型指纹前后一致。[梯度验收与尺度](alignment/v228_action_metric_depth/verified_gradient_7217995.json)

原生 15k、位姿工作台先验和旧 v184 在同批前 80 个 Plus 分别为 48/80、47/80、53/80，clean 均为 20/20。位姿相对同权重参考有 2 例败转胜和 8 例胜转败，原生 15k 分别为 1 与 6。注意力残差的前 40 个 Plus 为 25/40 对同权重 29/40，4 个退化中 3 个传感器、1 个背景。各方法后续分片继续按固定开发协议推进。[前 80 案配对](alignment/v224_pose_surface_prior/verified_prefix_pose100_native100.json) · [残差前 40 案](alignment/v226_anchored_workspace_attention/verified_prefix_current60_v184.json)

新增 v228 把米制相对深度放到真实首动作读取层做资格检查。CPU 已验证前向和历史读出逐值相同，监督梯度直接作用于当前同视角选中的格。依赖 v227 实际标签和持出读出的 CPU 7217994 及只读 H100 7217995 已提交。本轮新增策略训练为零。[接口与执行](alignment/v228_action_metric_depth/README.md)

双指接触 15k 的 clean worker 7217845 与单层表面对齐的 clean worker 7217929 均正常完成并独立验收。两个候选、匹配原生 15k、旧 v184 的同 20 个 clean 案例均为 20/20，逐案无翻转。双指首个 Plus 分片正在运行。[双指 clean 配对](alignment/v216_contact_direct/development/verified_contact_matched_prefix_20.json) · [表面对齐 clean 配对](alignment/v221_surface_consistency/development/verified_clean_prefix20.json)

## 2026-11-21 已验收的前 60 个 Plus 与 clean 深度检查

单层表面对齐 7215347 也完成固定 5,000 次更新。CPU 复核 checkpoint 和原日志，142 个同窗完整动作 MAE 比原生 15k 高 0.048%，首四步高 0.033%。四个深度标签分片都已分配并写入真实示范进度，后续 CPU 任务等待。[表面对齐验收](alignment/v221_surface_consistency/production/verified_validation_15000.json)

v226 注意力残差首 20 个 Plus 为 17/20，对同 checkpoint 参考 18/20。差异是一条背景案例由成功转失败。v216 双指接触与原生控制都完成实际 5,000 次更新，CPU 确认训练窗口顺序和两份 checkpoint SHA-256。独立 142 窗动作 MAE 分别为 0.0120731 与 0.0120610，差异 +0.10%，按 episode 配对区间跨零。双指直接闭环控制器已接续，未验收任何候选成功率。[v226 首批配对](alignment/v226_anchored_workspace_attention/verified_prefix_current40_v184.json) · [双指 15k 离线验收](alignment/v216_contact_direct/production/verified_matched_validation_15000.json)

近工作区深度逐视角门槛保持 3 mm。试跑 7217806 接受 21/26，接受项的最大视角 p95 为 2.17 mm。完整候选提取 7217825、独立核验 7217826 与 CPU 冻结读出 7217827 已提交，只写个人工作区。读出比较原生首动作读取层、任务和视角几何、以及空间错位特征，尚无测量分数。[试跑回执](alignment/v227_clean_metric_geometry/admitted/PILOT_7217806/admission_verified.json) · [固定读出方案](alignment/v227_clean_metric_geometry/admitted/readout_contract.json)

原生 15k 与位姿工作台先验分别为 36/60、34/60，同批旧 v184 为 41/60，三者 clean 20/20。两种变体对旧参考均无败转胜。前 60 案固定光照、背景、传感器各 20，旧参考分别 18、10、13；原生 15k 17、9、10；位姿先验 17、7、10。v226 残差首片 clean 20/20，与同权重旧参考逐案一致。[Plus 配对](alignment/v224_pose_surface_prior/verified_prefix_pose80_native80.json) · [残差 clean 验收](alignment/v226_anchored_workspace_attention/verified_prefix_current20_v184.json)

clean 深度首次试跑 7217389 因腕部误差未过门槛退出。5×5 内部像素复核 7217628 将误差定位到远墙。当前固定视角和标签网格保留，近工作区试跑 7217758 增加独立物理射线对照。无新策略训练，不使用 Plus 作为训练来源。[深度审计](alignment/v227_clean_metric_geometry/README.md)

## 2026-11-21 32-token clean 回归的第一条动作复核

仅 CPU 核对六组 120 条存量 rollout 的首块规划哈希和模拟器初始状态。同一无对齐 20k 权重切回原生 784 的 clean 结果仍为 5/20 → 20/20。执行第一步前，三组 learned32 各自 20/20 案的第一条平移和旋转指令已偏离恢复原生的参照，首条夹爪指令均相同。当前队列无 32-token 或独立新动作头作业，本次未新增训练或评测。[对照与可复算记录](alignment/clean_interface_diagnosis_20261118/latest_review_20261121.md)

## 2026-11-21 首批 clean 验收并开始 Plus

v226 H100 `7217112` 正常完成，142 个固定 clean 窗的零偏置动作与原生逐值相同，半权重使 82 个窗发生变化，两个 MAE 分别增加 0.234%／0.122%，通过原门槛。直接控制器 `7217113` 已实际分配。原生 15k 和位姿均已取得下一批 Plus 的 GPU。实训原始日志记录双指已超过 4,200 次、单层 3,699 次、全八层 1,319 次新增更新。三条固定 5,000 步终点尚待完成。 [残差实际动作](alignment/v226_anchored_workspace_attention/independent_action_readback.json)

两条已验收首批固定 20 个 Plus。位姿候选／原生 15k／原 v184 分别为 16／17／18 成功。光照皆 8/8，传感器皆 2/4，背景为 6/8、7/8、8/8。位姿两次退化均为 `plus_t01_c1_v0` 的两个初始化，均在 520 步终止。尚余 100 个 Plus，后续 worker `7217177`、`7217175` 已运行。八层实训首个 750 步验证独立核对，连续动作 MAE 相对起点下降 0.43%，工作台干预速度 MSE 下降 0.71%，目前无同点原生对照。 [首批 Plus 逐案](alignment/v224_pose_surface_prior/verified_prefix_pose40_native40.json) · [首段实际命令核验](alignment/v224_pose_surface_prior/first_chunk_readback_40.json) · [八层 750 步验证](alignment/v223_all_reader_surface/production/verified_clean_10750.json)

v226 CPU 已用实际注意力处理器验收原生加掩码残差的公式，零偏置逐值等于原生输出。H100 `7217112` 已提交固定 clean 核验，直接评测 `7217113` 按原 20 clean／120 Plus 开发合同等待。v225 的失败门槛保持原记录，没有修改结果。 [新实现与依赖](alignment/v226_anchored_workspace_attention/README.md)

位姿首段动作的同状态独立复算通过。20 个已验收 clean 的首块都触发并改变物理动作，规划命令哈希与实际发出的动作一致，XYZ RMS 差中位数 0.00106。软降权 v225 的真实零偏置掩码使 81 个窗口达到或超过 0.001 的物理动作差，按锁定门槛未执行 Plus。已保留 H100 产物，v226 残差实现将单独检查这一数值问题。原生 `7217036` 恢复后正在持续跟进此前已接受的首个 Plus worker。 [首块读回](alignment/v224_pose_surface_prior/first_chunk_readback_20.json) · [软降权未运行](alignment/v225_workspace_attention_bias/development/not_run.json) · [容错调度](alignment/v216_contact_direct/production/direct_resume_submission.json)

原生 15k、位姿先验与同 checkpoint 参考 v184 的 20 个固定 clean 案例均为 20/20。位姿先验触发并实际改变视觉值的动作块为 417/647，逐案无得失。位姿 `7216954` 和原生 `7216961` 的首批 Plus 均已实际分配。原生 CPU `7216783` 在首次 Plus 提交时收到 Slurm socket 超时而退出，但账本确认原 worker 已正常排入并运行。已核对完整提交参数，接管现有 worker，保留原 clean 证明和失败日志，不重跑。软降权验证 `7216962` 是同一超时中的第二个已受理作业，已补回执并接上固定评测 `7217034`。[clean 配对独立读回](alignment/v224_pose_surface_prior/verified_prefix_pose20_native20.json) · [原生超时接管证据](alignment/v216_contact_direct/development/matched_native/socket_timeout_adoption.json) · [软降权实验](alignment/v225_workspace_attention_bias/README.md)

## 2026-11-21 原生 15k 提前接入直接评测

截至 04:08 ET，修正后的原生 `7216802` 和位姿先验 `7216838` 均通过初始化并进入真实 clean 闭环。各有两条临时结果和 64 个实际动作块，首片尚未完成独立计分。固定的 120 个 Plus 案例在后续分片。 [原生恢复队列](alignment/v216_contact_direct/development/matched_native/dispatch.json) · [位姿直接队列](alignment/v224_pose_surface_prior/development/dispatch.json)

提前原生首个 GPU `7216665` 因评测锁对 `15k` 标签的纯字母断言在所有策略动作前退出。CPU 已复现并验证两个仅供内部锁使用的安全别名。原失败日志、锁定计划和已发布 15k 权重均保留。原生恢复 `7216783` 已运行；候选 `7216784` 等自身训练结束后使用同一修正。位姿 `7216600` 正常完成，142 窗中 82 窗动作实际被改变，完整／首四步动作 MAE 相对变化 +0.79%／+0.68%，通过锁定门槛。`7216646` 已实际分配。单层 v221 和 v216 原生的同 2,500 步动作 MAE 为 0.0120840／0.0120965，桌面干预速度 MSE 相对自身起点增加 3.63%。[原生恢复](alignment/v216_contact_direct/production/claim_recovery_submission.json) · [位姿动作](alignment/v224_pose_surface_prior/independent_action_readback.json) · [单层中点](alignment/v221_surface_consistency/production/validation_12500_matched_readback.json)

原生对照 `7213078_0` 完成全部 5,000 次清洁数据续训，覆盖原始 308 条示范。完整权重、AdamW、随机数和同一观测动作通过恢复，CPU 另核对 checkpoint 哈希。提前评测 `7216414` 已验收冻结计划并提交 H100 `7216665` 执行原定 clean 首片，实际完成数尚待。v223 八层候选前 167 次真实更新独立通过，首四步普通损失及起点 142 窗逐项一致。其中 41 个辅助更新，首个加权视频 LoRA 梯度范数 0.00024935。[八层实际更新与原生权重](alignment/v223_all_reader_surface/production/initial_independent_readback.json) · [原生直接调度](alignment/v216_contact_direct/development/matched_native/dispatch.json)

独立位姿先验 `7216530` 已从原始 clean 示范拟合。保守掩码在 248 个持出腕部视角中选中 3,297 格，3,281 个为纯桌面（99.51%）；209 个视角至少选两格。H100 `7216600` 已开始 142 窗真实动作检查，`7216646` 等通过后接同 checkpoint 的固定 20 clean／120 Plus。没有新策略权重或 Plus 样本进入拟合。[CPU 先验审计与方法](alignment/v224_pose_surface_prior/README.md)

冻结八层诊断 `7215839` 已成功完成并独立复算。56 条隔离验证示范上，原生／八层工作台／八层等量低工作台覆盖对照的动作 MAE 为 0.011359／0.011463／0.015765。20 条训练示范的八层辅助梯度全非零，中位范数比 4.36%，余弦中位数 −0.051。v223 `7216065` 已实际分配 H100，更新数以实训日志为准。[已验收 GPU 结果](alignment/v222_clean_surface_coverage/verified_probe_7215839.json)

原生对照的评测原先要等两条训练都结束。新控制器 `7216414` 已实际提交，仅依赖原生训练元素 `7213078_0`，继续调用原评测、固定案例、权重验收和结果目录。原控制器 `7213102` 串行接手并复用已独立验收的分片。候选和最终配对的原作业保留。CPU 测试核对了单元素正常结束、另一元素正在运行及错误节点／失败状态拒绝。签名训练和评测源文件未变。[提前调度](alignment/v216_contact_direct/production/early_native_dispatch.json)

## 2026-11-21 八层一致性与固定直接评测已提交

六任务补标两片均成功结束。CPU 全量复算确认新增 1,855 个合格视角，房间分割与旧结果逐格一致。合并工作台覆盖为训练 2,349 视角／276 示范、验证 513 视角／62 示范，覆盖全部十项任务。计划 181 条补标训练示范中有 180 条产生获准标签。正式审核 `7215821` 正常结束，与全量复算逐项相同。冻结诊断 `7215839` 已实际分配 H100，暂无结果。单层候选实际到 1,817 个新增更新。[正式标签](alignment/v222_clean_surface_coverage/verified.json) · [全量补标复算](alignment/v222_clean_surface_coverage/independent_complete_label_readback.json)

双指对齐和原生对照的共同 2,500 步中点已独立核验。142 个 clean 窗的动作误差为候选 0.01208821、原生 0.01209649，相差 −0.068%。32 个触点窗来自 27 条独立示范，候选平均 10.96812 px、原生 10.96732 px，触点读出暂未改善。补标分片 `7215820_1` 正常完成。三个任务的 795 个新视角全部复现旧房间分割且工作台有效，其中训练 651、验证 144。完整六任务覆盖仍等第二分片和独立审核。[中点配对指标](alignment/v216_contact_direct/production/verified_matched_validation_12500.json) · [三个任务复核](alignment/v222_clean_surface_coverage/shard1_independent_preview.json)

v223 的 CPU 前置核对已实际通过。训练 `7216065` 等补标后对冻结 v184 的真实 H100 梯度核验 `7215839`，随后独立执行与 v216 原生同起点、同 5,000 次主更新的全八层辅助。`7216066` 等固定 15k checkpoint，直接评测 20 clean 与 120 Plus；`7216067` 再等同预算原生结果配对。新 v223 暂无训练更新和分数。现有 400 GB 临界路径已复查，四个新补标与诊断作业按验证过的零团队写入登记，作业和依赖不变。实际占用 397.514 GB，计入 v216 等原预留和 v221/v223 两条完整发布预算合计 398.480 GB。[已提交依赖](alignment/v223_all_reader_surface/production/submission.json) · [队列登记](alignment/v222_clean_surface_coverage/scheduler_storage_registration.json) · [当前容量](alignment/v222_clean_surface_coverage/scheduler_live_capacity.json)

## 2026-11-21 桌面一致性实际更新与工作台覆盖

前 750 次实际更新中的 187 次使用桌面辅助。固定 142 个验证窗的连续动作 MAE 由 0.0120506 到 0.0119960，64 个持出视角的桌面干预速度 MSE 由 4.4876e−5 到 4.4454e−5，变化分别为 −0.45% 和 −0.94%。当前仅是候选相对于自身起点，须等同预算对照和直接闭环。六任务补标的两个 L40S 分片均已开始写出原始示范的配准记录。双指配对的最新独立复核为原生 3,437、候选 2,132 次新增更新。[750 步独立验证](alignment/v221_surface_consistency/production/validation_10750_readback.json) · [双指最新独立复核](alignment/v216_contact_direct/production/live_readback_cd10b8574bf933.json)

独立核对 v221 的前 430 次实际训练更新，其中 107 次加入桌面一致性，普通训练窗已覆盖 308 条原始 clean 示范。起点 142 个动作窗输出误差与 v216 原生逐值一致，首个辅助梯度应用前的四步动作及视频 loss 亦一致。32 条原始训练示范得到系数 51.30013，校准后辅助梯度相对普通动作梯度的中位比例为 10.0%，第 95 百分位为 24.35%。固定直接评测仍等待终点。双指触点同一轮独立复核为对照 2,759 步、候选 1,663 步，两组首 768 步逐字段复现。[桌面独立读回](alignment/v221_surface_consistency/production/independent_start_readback.json) · [双指独立读回](alignment/v216_contact_direct/production/live_readback_24a2dea39686ab.json)

八层零更新检查 `7215426` 正常结束。八条相同原始 clean 示范上，未加权辅助梯度比的中位数从首层的 0.155% 增到八层的 3.44%，逐例均更大。此检查尚无策略收益数据。原标签仅覆盖四个厨房任务，实际编译场景确认原选择器漏掉客厅 `living_room_table_vis` 与书房 `desk_vis`。独立 v222 锁定六个任务的 181 条原始训练、42 条隔离验证示范。`7215820` 补做原始标签，`7215821` 核对配准和房间分割，`7215839` 随后对冻结 v184 核查独立持出动作及辅助梯度。不更改正在执行的 v221 合同。[八层独立验收](alignment/v221_surface_consistency/reader_probe/independent_readback.json) · [修正和真实依赖](alignment/v222_clean_surface_coverage/README.md)

## 2026-11-21 桌面一致性提交 5,000 步与直接评测

桌面一致性 v221 的真实标签回放和独立 CPU 审核均已结束。扩大检查了 277 条训练及 62 条验证示范，实际合格的桌面等量对照为 836 个训练视角／96 条示范、171 个独立验证视角／20 条示范，覆盖任务 02、03、06、08。主动作／视频仍覆盖全部 308 个原始 clean 训练示范。训练 `7215347` 已实际取得 H100，正准备模型，尚无确认的优化器更新。候选从同一个 v184 10k 和 AdamW 起点，5,000 个主训练窗逐项复用 v216 对照。每四步加入桌面一致性项，附加梯度只更新视频 LoRA。评测 `7215348` 等 15k 终点，配对 `7215349` 等候选和 v216 匹配原生的实际结果。[真实标签和划分](alignment/v217_visual_proprio_reliability/static_context/population/support_manifest.json) · [CPU 合同核验](alignment/v221_surface_consistency/production/independent_preflight.json) · [实际依赖](alignment/v221_surface_consistency/production/submission.json)

全八个动作读取层的另一项零更新机制核查 `7215426` 已真实提交。共用单层试验的八条原始 clean 示范、同样的 VAE／动作种子和桌面选择。CPU 真缩小动作头检查了八层顺序、选定位置非零梯度、其他位置零梯度与种子不变。它与正在等待标签的单层策略训练分开记账。[八层实际作业](alignment/v221_surface_consistency/reader_probe/submission.json)

接触门控重采样的固定 20 clean 与 40 个暴露背景案例全部完成配对验收。原生、无门控和接触门控三臂逐案成功完全相同，均为 clean 19/20、背景 11/40。无门控在背景触发 19 案、采 62 个额外提案，接触门控触发 11 案、采 26 个，两条路线各在一案实际应用替换。分片 `7214008` 的 60 条实际结果已写全，只有渲染进程退出断言失败。保留其原 FAILED 和未记录的最终权重摘要，在全部 8,736 个完整动作块的独立复算中验证并纳入原始动作和终止，不重跑或补分。[完整结果](alignment/v217_visual_proprio_reliability/contact_observability/lift_policy/verified_60_287fb9841ba8.json) · [退出异常的归档凭证](alignment/v217_visual_proprio_reliability/contact_observability/lift_policy/verified_archive_7214008.json)

双指触点两臂已独立确认 2,266／1,290 步，资格段各 768 步完整逐字段复现。延续共同 5,000 步计划，暂无本轮闭环分数。[同噪声和真实更新核对](alignment/v216_contact_direct/production/live_readback_effe7dafe25be8.json)

## 2026-11-21 联合响应完整结果以及静态桌面一致性

H100 联合响应 v202 的 20 clean／120 Plus 全部实际完成。候选、同预算原生、v184 分别为 clean 20/20、20/20、20/20，Plus 70/120、62/120、72/120。候选相对原生十胜二负，光照 35 对 32，传感器 23 对 18，背景均 12。按任务做配对重采样的总体描述区间为 0 至 +15 pp，来自一个训练 seed 的暴露开发集。两种候选共同失败 43 个 Plus、26 个背景案例。按事后成功并集计算也只有 77/120、14/40，这个数没有对应部署策略。局部前景 v210 的全部 120 Plus 已验收，为 66/120 对原生 62/120、v184 72/120，背景为 12/40、12/40、13/40。该候选相对原生六胜二负，clean 三组均 20/20。[联合完整配对](alignment/v202_joint_response_training/development/paired_verified_prefix_plus120.json) · [差值与成功并集](alignment/reports/joint_response_vs_wrist_full_20261121.json) · [局部前景完整配对](alignment/v210_foreground_direct_trial/development/paired_verified_prefix_plus120.json)

静态桌面的一层与八层对照均已实际完成。51 个原始视角用相同掩码和种子，原生误差逐样本复现。八层时原生／桌面／同视角低覆盖格的独立完整动作误差为 0.012170／0.012462／0.017529。验证只来自两条示范。扩充标签已锁 277 原始训练和 62 独立验证示范，各取最多五个登记时点。两片 `7214955` 已运行，CPU `7215105` 等完整后检查并保存原生格索引。第一次 H100 `7214986` 在加载前因 CUDA 设备不可用退出。更换节点后的 `7215018` 正常完成，同噪声桌面速度一致性在八条原始训练示范上全部有非零视频 LoRA 梯度，直接梯度限制在选定格。未加权梯度对原始动作梯度的比例中位数为 0.155%，后续需按原始 clean 校准。本试验没有策略更新或新增 rollout。[八层比较](alignment/v217_visual_proprio_reliability/static_context/multi_reader/independent_readback.json) · [完整标签独立审核调度](alignment/v217_visual_proprio_reliability/static_context/population/audit_submission.json) · [真实梯度独立验收](alignment/v217_visual_proprio_reliability/static_context/velocity_qualification/independent_qualified.json)

双指触点对照和候选已分别独立复核 1,397 和 694 个真实新增步骤，两组实际采样都已触及全部 308 条原始 clean 训练示范。共同预算仍为每组 5,000 次动作更新，随后直接 Plus。背景接触重采样已验收 23 个案例，原生和两条干预均 10/23，各干预只有一个案例实际执行替代块，完成关系未改变。背景两片继续。[双指实际更新](alignment/v216_contact_direct/production/live_readback_f819377c885c8d.json) · [接触重采样实测](alignment/v217_visual_proprio_reliability/contact_observability/lift_policy/verified_43_6a89c32c23d4.json)

## 2026-11-21 完整三臂闭环、双指实际更新与静态背景标签

L40S 同状态三臂完成固定 20 clean、120 Plus，独立核对 19,126 个完整动作块。原生、短反转过滤、视觉投影依次为 clean 19/20、19/20、20/20，Plus 62/120、63/120、61/120，背景 11/40、12/40、10/40。相对于原生，过滤三胜二负，投影四胜五负。归档 clean 分片的退出错误和缺失的最终退出后模型摘要保留，计分轨迹来自退出前已真实执行并验证的记录。此批是一个 seed 的暴露开发案例，无新可信的总体提升。[完整 140 案](alignment/v218_proprio_memory_projection/paired_anchored/verified_140_1d044095ce8a.json)

H100 联合响应 v202 已验收 Plus 前 100 案，候选、原生、v184 腕部分别 67/100、60/100、69/100，背景 12/32、12/32、13/32。局部前景 v210 前 80 案为 47/80、44/80、53/80，背景 10/28、10/28、11/28。两套的 clean 三方皆 20/20。剩余评测保留原权重和冻结清单。[联合响应前 100](alignment/v202_joint_response_training/development/paired_verified_prefix_plus100.json) · [局部前景前 80](alignment/v210_foreground_direct_trial/development/paired_verified_prefix_plus80.json)

接触门控重采样正式验收全部 20 个 clean 三臂，均 19/20。两个重采样分支分别额外抽 64 与 42 次动作提案，均仅 2 个案例实际采用替代命令。两片固定背景 `7214008`、`7214009` 正在运行。双指热图长训的两臂均已开始真实优化器更新，独立核对当时保留 549／111 条记录与各自资格段逐字段一致，起点验证和首四次普通损失完全相同。双指第四步训练辅助梯度到当前腕部所读的视频 LoRA，范数 0.03698。冻结预算仍是各 5,000 次额外 clean 更新与直接评测。[接触 clean 全部分片](alignment/v217_visual_proprio_reliability/contact_observability/lift_policy/verified_20_37bb12878269.json) · [真实训练独立复核](alignment/v216_contact_direct/production/live_readback_f7695f533e9648.json)

静态场景诊断从 20 条原始 clean 训练示范和 10 条隔离验证提取标签。分割数组 `7214581` 两片正常完成，独立验收 143 个视角。初始计划的两类表面没有任何同视角的等数量可用样本，`7214634` 正常结束并写入无合格动作输入的凭证。依据覆盖独立提交工作表面高／低覆盖的等数量对照 `7214759`，得到 43／8 个 train／validation 视角，当前等待实际资源。此时只有标签覆盖，没有动作指标、增强图像、Plus 训练、策略更新、计分或团队盘写入。[静态背景方法与实际作业](alignment/v217_visual_proprio_reliability/static_context/README.md)

接触重采样背景先独立验收 7 个三臂案例，均为 5/7，两条重采样路线均没有接受候选命令。完整 40 案仍在执行。[7 个配对背景案例](alignment/v217_visual_proprio_reliability/contact_observability/lift_policy/verified_27_eb5e66daa9e1.json)

## 2026-11-21 原生输入的配对结果、接触干预和训练队列

联合响应 v202 已独立验收 clean 20/20 和 Plus 前 80 案。候选、同预算原生、v184 腕部依次为 51/80、44/80、53/80。对原生九胜二负，背景 10/28 对 10/28，传感器 15/24 对 11/24，光照 26/28 对 23/28。局部前景 v210 三方 clean 20/20，Plus 前 60 案分别为 35/60、35/60、41/60，候选相对原生一胜一负。局部前景的新汇总最初把实际字段和 canonical 文件路径直接比较，纠正为解析该路径后重新逐案核对。原 rollout 已复用。依据同协议实测最长 18:03，把两项的已分配后续分片 `7214067`、`7214116` 时限由 80 分钟调为 45 分钟，释放 70 GPU 分钟的预约。联合响应 `7214067` 正常结束，下一分片 `7214364` 已运行。模型和评测协议保持锁定。[联合响应 80 案](alignment/v202_joint_response_training/development/paired_verified_prefix_plus80.json) · [局部前景 60 案](alignment/v210_foreground_direct_trial/development/paired_verified_prefix_plus60.json)

原 clean 分片 `7213659` 已写完全部 54 个固定策略结果，之后渲染进程退出断言失败。CPU 对 54 条的起点、种子、命令和终止独立复核，1752 个完整动作块匹配。保持原 FAILED，缺少退出后的最终权重摘要，正确计入经验证的实际 rollout。未重跑。预动作首帧问题的同节点 30 次独立探测均精确；重新配对的 `plus_t02_c0_v0_i07` 三臂均从一致首帧开始并实际跑到失败上限，无图像替换。去重后的三臂验收已到 clean 20 案、Plus 113 案。原生／短夹爪反转过滤／视觉投影分别为 clean 19、19、20，Plus 60、62、59。三臂使用同一 v184 权重和 L40S，不能与 H100 的旧完整结果互换。[原异常的归档凭证](alignment/v218_proprio_memory_projection/paired_anchored/verified_archive_shard0_7213659.json) · [三臂验收](alignment/v218_proprio_memory_projection/paired_anchored/verified_133_165bcca9b3ab.json)

原始 clean 冻结的接触读出在 40 个历史背景案例、两套策略的 80 个物理回放上得到 AUROC 0.958、均衡准确率 90.0%。等到已计划上抬才触发的规则覆盖 v184 背景失败 2/27。已验收的 14 个 clean 三臂各为 13/14，各重采样组仅 2 案接受了替代命令。背景新评分等待 clean 作业。原始示范统计显示，首次测为空的闭合段后来在原段抓住的有训练 121/140、验证 27/31。重开并在接下来的 48 步由下一段转为稳定的仅 10／2 个，无法确认同一物体。锁定的 8／16 步预测独立验证只有 4 个阴性，暂不拟合重抓策略。双指热图对照训练数组 `7213078_0` 是原生对照，已在实际 H100 验证并暂存 C0；双指候选仍等 PACE 用户 GPU 运行分钟额度。本快照尚未确认新训练更新。[背景复算](alignment/v217_visual_proprio_reliability/contact_observability/lift_policy/README.md) · [14 案闭环](alignment/v217_visual_proprio_reliability/contact_observability/lift_policy/verified_14_1ba15030a131.json) · [双指训练 Slurm 启动](alignment/v216_contact_direct/train-7213078_0.log)

## 2026-11-21 低 clean 专项复核：固定权重切换视觉输入

本轮仅 CPU 读取存量实验。重新计算了旧 32-token 无对齐 20k 的 252,263,469 字节 checkpoint SHA-256，与原有部署锁和 20 个配对案例一致。三组 learned32 的 clean 为 5/20、12/20、10/20；旧原生 warm 20k 为 20/20。同一 learned32 无对齐 checkpoint 零更新切回 H17 原生 784 后为 20/20，15 例败转胜。固定 20 窗动作 FM 从 0.057978 降至 0.003233。该干预同时恢复时空路由、空间粒度及特征分布，无法拆分各因素。[同权重闭环](alignment/v69_native_regression/findings.md) · [固定输入对照](alignment/v68_interface_audit/findings.md)

核对同一 142 验证窗和末 1,000 个训练窗，三组 learned32 的 142 窗动作 FM 均劣于旧 warm；三组均值 0.06054–0.06351，warm 为 0.004293。旧组只更新发布动作 DiT 的 475,136 个 Q/V LoRA 参数，另训练新预测器、投影及视频 LoRA。旧 warm 也采用 LoRA，保留原生输入和多层残差。独立全新多层动作头的 clean 18/20 与 Plus 开发 20/120 属于另一套结构和训练设置，验证 FM 在 10k 至 20k 回升。[训练与旧基线](alignment/clean_interface_diagnosis_20261118/warm_baseline_readback_20261120_et1050.md) · [独立新头对照](alignment/v112_fresh_head_evaluation/full_results/matched_native_comparison.md)

现场复算九个设置的 180 个已执行首块，确认相同起点与首块哈希；另对其中八个设置的 160 条轨迹校验 6,346 个完整动作块，全部匹配。105 个提前结束的尾块只保留执行前缀。已有恢复、归一化、采样、重规划及有限 train/eval 检查没有发现足以解释退化的推理问题。暂停旧 32-token 与独立新动作头加步数，原生 784 保持为 clean 参照。本轮新增训练、GPU 作业和 rollout 均为零，表内为单 seed 开发案例。[推理与逐块证据](alignment/clean_interface_diagnosis_20261118/verified_clean_regression_20261120.md)

## 2026-11-21 同节点首帧保护的剩余问题

01:39 ET，新协议已在历史图像不同的 `clean_t02_i07` 和 `plus_t00_c0_v1_i07` 完成三臂。另一个分片 `7213661` 在 `plus_t02_c0_v0_i07` 的 native 第一次读入前发现同一节点上两次锚定的外部图像与实际评分首帧不一致，腕部、本体、指令和物理状态逐值一致。该案没有执行策略动作，记为基础设施错误。保留已验证配对，复原仍需比较实际 RGB 像素差后再安排。冻结读出背景诊断 `7213799_0` 已运行。联合响应 `7213400` 正常运行。[新异常现场](alignment/v218_proprio_memory_projection/paired_anchored/GPU_7213661/cases/plus_t02_c0_v0_i07/native/canonical_start_guard.json) · [已复核逐案结果](alignment/v218_proprio_memory_projection/paired_anchored/verified_19_477aab363c2c.json)

## 2026-11-21 同节点首帧锚定与抓取状态读出

局部前景 `7213133` 已完成首批 20 个固定 Plus。前景、同预算原生和 v184 均 18/20，逐案成功完全一致。光照 8/8，背景 8/8，传感器 2/4。累计 clean 20/20。第二批 `7213686` 已提交，原模型和清单不变。联合响应第三批 `7213400` 已实际开始评分流程。[首 20 案逐案结果](alignment/v210_foreground_direct_trial/development/independent_paired_prefix_plus20.json) · [联合响应调度](alignment/v202_joint_response_training/development/dispatch.json)

L40S 旧分片 `7213414` 和 `7213415` 在向新案例发出动作前因历史 H100 图像哈希不同退出。旧记录保留。独立新协议为每个待跑案例做两次同节点零动作重置，要求原始物理初始化精确、热身后物理差 ≤1e−10、本体和指令与历史一致。两个锚及三臂的实际双图、本体、指令和状态指纹须逐值一致。旧分片每个已完整且经复核的三臂案例直接复用。七个接续作业已提交，01:37 ET 四个在运行。曾失败的 `plus_t00_c0_v1_i07` 已完成两次锚定和三臂实际评分。[旧问题日志](alignment/v218_proprio_memory_projection/paired_recovery/paired-7213415.log) · [新首帧锚](alignment/v218_proprio_memory_projection/paired_anchored/GPU_7213660/anchors/plus_t00_c0_v1_i07.json) · [接续作业](alignment/v218_proprio_memory_projection/paired_anchored/dispatch.json)

已独立验收的 19 个 L40S 案合计核对 2,104 个完整动作块。原生／夹爪过滤／视觉投影，clean 8/9、8/9、9/9，Plus 7/10、7/10、8/10。视觉投影的 Plus 新成功 `plus_t01_c2_v0_i08` 属传感器，暂 3/5 对原生 2/5。在这批不完整的固定案例中无投影退化，夹爪过滤触发两个 Plus 案但成功关系不变。不得外推至完整三类开发集。[逐案和实际动作复核](alignment/v218_proprio_memory_projection/paired_anchored/verified_19_477aab363c2c.json)

十任务原始 clean 接触重放和 CPU 拟合均正常完成，256 训练／56 持出示范。适配动作策略实际 8 步重规划的单独复算使用 254／56 示范、3,280／732 窗，持出只有 46 个空夹窗。运行时历史比单开度 AUROC 0.94803 对 0.66124，均衡准确率 87.14% 对 63.27%，示范配对 bootstrap 的 AUROC 差区间 [0.1764,0.3998]。固定 clean 模型后，只用 Plus 背景旧动作检查信号移植。第一任务作业 `7213799` 已启动，其余和汇总 `7213800/7213801` 有依赖。只读检验，零新评分、Plus 拟合或策略更新。[细粒度结果](alignment/v217_visual_proprio_reliability/contact_observability/verified_contact_readout.json) · [8 步可部署读出](alignment/v217_visual_proprio_reliability/contact_observability/replan_readback.json) · [Plus 只读诊断调度](alignment/v217_visual_proprio_reliability/contact_observability/background_transfer/submission.json)

## 2026-11-21 L40S 恢复完成与完整分片释放

`7213413` 已在 L40S 正常结束。恢复 job 在四个冻结当前观察上独立确认权重加载、投影条件结束后的原生动作恢复和 336 个张量的固定名称摘要，未运行新 rollout。对旧 15 条的独立复核确认 604 个完整执行命令块。截至 01:23 ET，完整开发分片 `7213414`、`7213415` 和 `7213417` 已实际启动，另四个等待 L40S 资源。所有分片都排除了已验收的五个 smoke 案例。局部前景在完全相同的 Plus 案例已验收过的 H100 上已写入首批计分过程，完整分片待结束后配对核对。[实际恢复结果](alignment/v218_proprio_memory_projection/paired_recovery/PAIRED_7213413/completed.json) · [五案独立核验](alignment/v218_proprio_memory_projection/paired_recovery/paired_coc_verified_5_3de9539fd6.json) · [完整分片调度](alignment/v218_proprio_memory_projection/paired_recovery/paired_coc_dispatch.json) · [前景节点记录](alignment/v210_foreground_direct_trial/development/job_node_request_7213133.json)

## 2026-11-21 完整 smoke 归档的指纹核验恢复

L40S `7213032` 实际执行完 15 条配对闭环。三臂均为 clean 2/2、Plus 2/3，共 4/5。传感器三臂均实际到 520 步上限。五案中夹爪过滤零触发，本体视觉投影作用于 113 个动作块。CPU 已核对相同初态、随机数、计分元数据和 604 个完整动作块。Slurm 仍把原作业保留为 FAILED。终点旧指纹按 `requires_grad` 选择张量，冻结后只哈希空集合。CPU 最小复现证明固定初始参数名的核验保留冻结前摘要，并能发现实际参数变化。[原始逐案](alignment/v218_proprio_memory_projection/PAIRED_7213032/progress.json) · [故障与归档复核](alignment/v218_proprio_memory_projection/paired_recovery/recovery_plan.json)

原七个依赖分片均被 Slurm 取消，均未开始评测。GPU 恢复 `7213413` 已真实运行，使用原 checkpoint 和四个固定当前画面核验改正后的权重守卫，零新 rollout。七个替代分片 `7213414`、`7213415`、`7213417`–`7213421` 已实际提交，仅在恢复成功后运行。原 15 条保留且在大评测中不再重复。局部前景 Plus `7213133` 已在该批案例历史上通过严格校验的 H100 节点启动。双指训练 `7213078` 及两条评测和汇总依赖已完整提交，两个训练元素仍等 COE GPU 额度。[恢复后的固定链](alignment/v218_proprio_memory_projection/paired_recovery/paired_coc_dispatch.json) · [前景作业](alignment/v210_foreground_direct_trial/development/dispatch.json) · [双指作业](alignment/v216_contact_direct/production/submission.json)

新本体读出从原始 clean 示范验证，仅用当前和过去夹爪开度、末端运动与闭合命令历史，判断双指是否已稳定接触同一个可移动物体。训练标签来自经原动作和本体校验的 clean 回放。回放 `7213458` 已在十任务启动，CPU `7213459` 等候独立 episode 评估。未来值修改不影响读出输入，基础指标的并列行为已 CPU 验证。没有新策略更新或闭环成绩。[研究说明](alignment/v217_visual_proprio_reliability/contact_observability/README.md) · [真实提交](alignment/v217_visual_proprio_reliability/contact_observability/submission.json)

## 2026-11-21 联合响应前 40 个 Plus 已验收

前 40 个固定 Plus 案例来自任务 00 至 03 的部分或全部，联合响应 27/40，匹配原生 25/40，v184 29/40。光照三路为 14/16、12/16、14/16；背景为 7/12、9/12、8/12；传感器为 6/12、4/12、7/12。相对原生共有四案改善、两案退化，两案退化均为背景。固定清单仍评测余下 80 案。局部前景的第一个 Plus 分片 `7213133` 已提交，使用同步缩短的时间申请。[前 40 案证据](alignment/v202_joint_response_training/development/paired_verified_prefix_plus40.json) · [前景 Plus 调度](alignment/v210_foreground_direct_trial/development/dispatch.json)

`7213032` 的两个 clean 与一个光照已在同一 L40S 节点真实执行三臂，每组这三个案例都成功。所有已执行的 316 个完整动作块逐字节核对。夹爪过滤在这三个案例没有触发。视觉投影分别作用于 3、26、4 个动作块。背景和传感器的 smoke 仍继续，后续七分片等全部 smoke 结束。[运行中的逐例记录](alignment/v218_proprio_memory_projection/PAIRED_7213032/progress.json)

## 2026-11-21 前景 clean 完成与同节点推理闭环

局部前景 `7212725` 已正常结束并独立核对 20 个 clean 初态。局部前景、同预算原生和 v184 均 20/20。前景减原生的步骤中位数为 +2。下一批固定 Plus 等控制器提交。双指 `7213078` 的两个训练元素已实际取得编号，调度时尚未开始优化。[完整 clean 配对](alignment/v210_foreground_direct_trial/development/independent_paired_clean_readback.json) · [双指实际链](alignment/v216_contact_direct/production/submission.json)

旧 L40S 严格渲染检查 `7212830` 保留为失败。已对齐的第一个 clean 画面对和本体读入逐值一致，123 个值的物理状态中 73 项末位不同，最大差 1.91924e−14。Plus 在评测前因 ImageMagick 动态库未进入环境退出。新的独立 COC 协议修正依赖，仍严格要求旧记录中的初始双图与本体读入相等、物理状态差不超过 1e−10，而且每个新案例的三臂全部起点字节相等。CPU 用实际两种存档重现，并确认同节点的更改即便处于参考容差内也会拒绝。旧协议和分数保持原样。[旧失败证据](alignment/v218_proprio_memory_projection/RENDERER_7212830/qualification.json) · [新冻结协议](alignment/v218_proprio_memory_projection/paired_coc_plan.json)

同节点三臂用同一个只训练过原始 clean 的 v184 10k 权重，比较原生、夹爪短反转过滤和单视角本体修正。L40S `7213032` 已运行 5 个预选案例的 15 次直接闭环烟测。140 案完整轮次包含这 5 案，后续任务 `7213079`–`7213085` 以 smoke 正常结束为依赖。先以执行错误作基础设施验收，真实失败全部计分。评测临时录像只在节点上，个人项目保留动作、重置和逐案计分凭证。零共享写入，训练更新为零。[实际任务](alignment/v218_proprio_memory_projection/paired_coc_dispatch.json) · [独立验收入口](alignment/v218_proprio_memory_projection/paired_coc_readback.py)

## 2026-11-21 局部前景终点、本体修正和动作短反转

局部前景 H100 `7209965` 正常结束。5,000 新增更新、308 条原始训练示范均逐项验收，10k checkpoint 的压缩和解压哈希一致，GPU 已精确恢复权重、优化器、RNG 和实际动作。71 条持出示范的动作 MAE 原生 0.01203009、候选 0.01202155，配对区间跨零。原计划 clean 分片 `7212725` 在 PACE 等候。联合响应第二批 Plus `7212605` 已运行。两项原 80 分钟排期调整到 45 分钟，保留 35 分钟最低和所有模型及案例。参考同协议最长已完成分片 18:03。[终点独立核验](alignment/v210_foreground_direct_trial/production/independent_checkpoint_readback.json) · [局部前景实际调度](alignment/v210_foreground_direct_trial/development/dispatch.json) · [联合响应实际调度](alignment/v202_joint_response_training/development/dispatch.json)

本体修正 `7212404` 在 L40S 完成 284 窗，71 条独立原始 clean 示范。实际 clean 动作改变 20 窗，连续 8 步动作 MAE 0.01260529 到 0.01260406。错时腕部对照的首四步 MAE 0.01620814 到 0.01620566，改动 126 窗；离线达到预定准入，量级很小。现有 L40S 渲染资格 `7212830` 已实际提交，用四个 clean 重置和两份原始 Plus 存档动作确认渲染兼容，零新策略、计分或共享写入。[复算](alignment/v218_proprio_memory_projection/independent_action_readback_7212404.json) · [Slurm 资格编号](alignment/v218_proprio_memory_projection/renderer_qualification_job.txt)

v219 逐条检查原始 308 训练和 71 留出示范，以及两个旧策略的全 40 个配对背景案例。持续 1–3 步的完整短反转出现在 5 条原始训练示范和零条留出示范。相同 clean／背景执行长度内，旧原生是 14 对 72 次，v184 是 30 对 83 次。新 v220 只过滤八步计划内可见明确回归的短反转，原始训练 82,651 步修改 7 条指令，留出 18,818 步修改 0 条。存档 v184 的 21/40 背景与 5/20 clean 轨迹触发。无新增闭环分数。短反转的次数与真实接触和成功分别记录。[全量命令时序](alignment/v219_gripper_timing_audit/audit.json) · [离线干预](alignment/v220_gripper_chunk_filter/archived_action_screen.json)

00:54 ET，本体修正的 L40S 仿真资格 `7212830` 已实际运行并进入 clean 重置。局部前景 clean `7212725` 复用已完成原协议的备用 H100 节点，改派时余 8 个 CPU 核与 2 张 H100，仍等 COE GPU 运行额度。夹爪滤波部署钩子已实际通过 CPU 复核，逐试验清空上一步命令历史。[实际节点申请](alignment/v210_foreground_direct_trial/development/job_node_request_7212725.json) · [已测试策略钩子](alignment/v220_gripper_chunk_filter/policy.py)

## 2026-11-21 联合响应首批真实 Plus 与独立 PACE 分配

联合响应 `7212061` 正常结束并完成首批 20 案逐例复核。Clean 三路 20/20。Plus 联合响应 17/20、同预算原生与 v184 各 18/20。光照均 8/8，传感器均 2/4，背景联合响应 7/8 对两参考 8/8。首批仅覆盖任务 00 和 01，剩余固定案例继续。唯一回归 `plus_t01_c1_v0_i07` 的三份物理初态完全相同，联合响应 520 步超时，原生与 v184 在 360 和 376 步成功。实际动作和录像显示候选在物体附近反复切换夹爪命令，需按命令和真实接触区分。[配对结果](alignment/v202_joint_response_training/development/paired_verified_prefix_plus20.json) · [原始动作复算](alignment/v202_joint_response_training/development/background_regression_t01_c1_v0_i07_actions.json) · [录像帧](alignment/v202_joint_response_training/development/background_regression_t01_c1_v0_i07.jpg)

`ece` 的独立 `coc-ice` 分配已经 Slurm 核实。两项实际提交为 `7212403` 和 `7212404`。前者已在 COC CPU 节点运行，仅接续冻结 v216 的 COE H100 训练数组提交，不占 COE 自己的提交条目。后者等待 COC 的 L40S GPU，v218 的两臂都用同卡同随机数，另记录相对 v217 同窗 H100 存档特征的差异。诊断仍只读清洁原始数据，零新增策略更新和共享盘写入。[CPU 交接编号](alignment/v216_contact_direct/coc_queue_job.txt) · [GPU 诊断编号](alignment/v218_proprio_memory_projection/submission_job.txt)

00:38 ET，局部前景 v210 已把 5,000 次新增更新全部落盘，独立核对全部步骤与锁定数据一致。覆盖 10 任务、308 条原始训练示范和 4,880 个不同动作窗。1,250 次实际辅助监督覆盖 277 条原始训练示范。GPU 仍在终点验证、恢复和保存流程，评测控制器等待正式终态。[逐更新验收](alignment/v210_foreground_direct_trial/production/independent_5000_update_readback.json)

## 2026-11-21 原生接口 Plus 实评开始与提交接续

联合响应首个 20 案 Plus 分片 `7212061` 已在 H100 执行原评测并写入中间记录，待完成及逐案审核。已验收的 clean 为候选和原生各 20/20。局部前景 v210 的 `7209965` 写入总步数 9,365，其中 4,365 是本轮续训更新，10k checkpoint 及其闭环结果尚待。旧 32-token 和独立新动作头保持暂停。[联合响应实际状态](alignment/v202_joint_response_training/development/shard1/GPU_7212061/status.json) · [局部前景更新](alignment/v210_foreground_direct_trial/production/GPU_7209965/updates.jsonl)

v216 原 CPU 提交程序 `7211714` 已保存冻结计划并通过容量预检。确认它无子作业、无训练更新后取消这一个等待作业，改由本地提交程序接续原两项数组。去重实占 397.346 GB，含剩余预留 398.070 GB，低于 400 GB。v218 修正动作验证入口中多余的一元 `+`。CPU 实际调用新的缓存接线，验证两个替换都生效且动作后恢复原方法。截至 00:23:58 ET，PACE 每用户提交上限 50，双元素数组和单卡动作诊断仍无 GPU 作业编号。此时 Plus 首分片写入 6/20 个案例的过程记录，前景实训写入 4,443/5,000 次新增更新，正式终点均待验收。[调度交接](alignment/v216_contact_direct/production/queue_handoff.json) · [交接容量复核](alignment/v216_contact_direct/production/capacity_after_queue_handoff.json) · [v218 动作验证入口](alignment/v218_proprio_memory_projection/screen.py)

## 2026-11-21 全量夹爪状态读出与动作投影

联合响应 v202 的第一个真实闭环分片 `7211461` 已结束并独立验收。20 个 clean 案例的候选与原生均为 20／20，候选减原生步数的配对中位数为 −1。待后续直接 Plus 分片，暂无新 OOD 成绩。[已验收 clean 案例](alignment/v202_joint_response_training/development/verified_shard0.json)

v217 的 H100 `7211850` 全部完成。CPU 独立读回 1,232 个训练窗和 284 个独立验证窗，预测结果数值匹配。原始 clean 开度 MAE 为任务／阶段基线 19.68 mm、外部 13.60 mm、腕部 7.08 mm。固定训练阈值在原始腕部触发 5／284，错时真实 clean 记忆触发 116／284。单独错时腕部且外部正常为 113／284。v218 已实现单侧本体约束修正，CPU 证实修改仅进入首个动作读入的该视角当前槽，其余位置逐值保留。尚无 v218 的真实动作或 Plus 结果。[完整读出核验](alignment/v217_visual_proprio_reliability/independent_readback_7211850.json) · [触发复核](alignment/v218_proprio_memory_projection/held_camera_disagreement_readback.json)

## 2026-11-20 数组审核恢复与夹爪状态可靠度

2026-11-21 00:01 ET 联合响应原作业 `7211461` 已在经过精确复现的备用 H100 运行，模型资产暂存和原始仿真正在加载。夹爪视觉可靠度 `7211850` 已真实把原生策略传入 H100。均暂无新的闭环得分。v216 已通过数据与存储准入，仍等实际训练数组提交名额。[实时评测调度](alignment/v202_joint_response_training/development/dispatch.json) · [容量和调度状态](alignment/v216_contact_direct/production/scheduler_wait.json)

双指短训首次审核 `7210886` 在记录节点断言失败，其原始数组编号取到了兄弟项的节点。Slurm 自身在实际数组项、batch 与 extern 三条独立记录上的节点一致。CPU `7211705` 按真实元素修正审核内存视图，保留所有训练文件并独立完成其他原检查。两组各 768 更新，触点误差差值 +0.00039 px、描述区间跨零。新正式准入 `7211714` 通过原始输入和容量检查，含登记写入的预计量 398.070 GB，计划已经冻结。控制器正在等待每用户提交名额。其 GPU 节点查询已改用数组元素名称，拒绝多记录返回。没有重跑训练或改变目标。[原始错误](alignment/v215_contact_policy/verify-7210886.log) · [节点核验](alignment/v215_contact_policy/array_node_recovery_7211705.json) · [实际容量](alignment/v216_contact_direct/production/capacity_at_admission.json)

联合响应 v202 的首个 clean 分片 `7211461` 未重提。三个同协议 clean 分片实际历时 8:28、8:36、8:58，因此请求由 80 分钟调整为 45 分钟，保留 35 分钟的调度最低时限。原指定 H100 节点只余 4 个 CPU 时，将尚未执行的同一作业改派到有 8 个空余 CPU 与 2 张 H100 的已完成精确复现节点，模型与案例不变。v210 仍在做真实更新。[时限实证](alignment/v202_joint_response_training/development/clean_eval_time_request_7211461.json) · [改派凭证](alignment/v202_joint_response_training/development/clean_eval_node_7211461.json)

v217 将夹爪状态用作当前视觉可靠度候选。已冻结原始 clean 的 308 训练和 71 独立验证示范，时间四分位共 1,516 帧。先用已核验的原始 clean 触点前画面做独立 CPU 筛查，154 条训练与 27 条独立验证。腕部视觉开度 MAE 6.62 mm，任务和时间基线 10.45 mm，差 −3.83 mm。双视角全量作业 `7211850` 已实际获得 H100 节点，阈值依然只用原始训练示范。无新策略、共享写入或直接分数。[真实缓存筛查](alignment/v217_visual_proprio_reliability/cached_wrist_aperture_readback.json) · [方法实现与固定清单](alignment/v217_visual_proprio_reliability/README.md)

## 2026-11-20 联合响应 checkpoint 已保存与触点长训调度

联合响应 v202 的 `7208744` 正常结束。连续 5,000 个训练样本更新、308 条原始 clean 训练示范、完整权重／AdamW／实体动作恢复和文件 SHA 独立回读通过。候选和同预算 10k 原生的验证动作 MAE 为 0.0120363 与 0.0120301。直接评测已锁原协议，首批 clean 作业 `7211461` 已提交，当前等 PACE 每用户 GPU 运行分钟分配。未计入新的 Plus 成功率。[训练后独立核对](alignment/v202_joint_response_training/production/verified_full_training_readback.json) · [实际提交](alignment/v202_joint_response_training/development/dispatch.json)

双指 v215 两臂各真实完成 768 次更新，完整权重、优化器、随机数和原始动作恢复通过。CPU 单独复算 142 个验证动作窗和 27 条持出触点示范，动作 MAE 原生 0.0119794、候选 0.0119716，触点误差差值 +0.00039 px，描述区间跨零。Slurm 独立审核 `7210886` 仍运行。扩大的 v216 已编写 5,000 步两臂训练、完整保存与升至 15k 后配对闭环。Slurm 首次因每用户 50 个提交条目上限拒绝，空出名额后 `7211332` 已进入 `7210886` 的依赖队列。读数 397.34 GB 去重实占，旧账本含历史预留预计 400.344 GB。按检测到的活跃写入者重新核算，保留 v202／v210 的剩余上限后，两份完整权重及直接评测预检约 398.07 GB。正式准入时重新全量去重测量。未删除旧资产或改其他工作区。[短训独立回读](alignment/v215_contact_policy/matched_short_readback_20261120.json) · [正式流程](alignment/v216_contact_direct/README.md) · [活跃预留核对](alignment/v216_contact_direct/live_writer_reconciliation_preview.json)

## 2026-11-20 双指触点进入配对策略训练

v214 的真实 H100 核对完成。九个有监督任务的当前腕部特征和之前归档逐值相同，双指热图的辅助梯度直接作用在当前腕部并到达视频 LoRA，范数 0.02325–0.05102。v215 从同一个 v184 10k 和 AdamW 状态建立两组，预锁各 768 次更新。普通动作及视频训练计划覆盖 308 条原始示范，192 个额外热图窗覆盖 154 条有标签的原始训练示范。已经核实两臂起点和前四步普通损失逐值一致，分别实际记录至少 186／246 次更新。候选首次训练辅助梯度为 0.03698，直接仅作用于当前腕部。资格段零新增共享盘预留。[阶段真实更新](alignment/v215_contact_policy/first_updates_crosscheck.json) · [真实资格](alignment/v214_bilateral_contact_alignment/GPU_7210664/completed.json)

动作选择 v191 最终完整开发评测已通过逐案复核。Clean 两侧 20/20，Plus 64/120 对 62/120，光照 35/40 对 32/40，背景 11/40 对 12/40，传感器 18/40 对 18/40。原始闭环相同，最佳 v184 仍为 72/120。三种完整候选逐案取成功并集为 76/120，背景 14/40。这个回顾性上界只描述已测方法的互补案例。26 个三方共同失败的背景中，v184 有 20 个未形成双指接触，21 个未实现首物体 2 cm 位移。仅使用已有 rollout 和机械诊断，0 新计分。[动作选择最终](alignment/v191_motion_choice_policy/development/verified_paired_10k_clean20_plus120.json) · [三臂互补逐案](alignment/reports/native_reader_complementarity.json) · [物理重放](alignment/v208_query_free_background_mechanics/verified_mechanics.json)

前置容量工具先有调用入口错误，随后原始按路径相加为 498.26 GB，抓到了现有硬链接被重复统计。去重核算实际 397.25 GB，三个本项目临时暂停作业 (7208744、7208663、7209925) 已经恢复，无删除。新的容量预检 `7211166` 同时核对去重占用与剩余在用预留。v202 已记录全部 5,000 个实际更新，仍在走 10k 的验证、保存与恢复，v210 继续实训。未产生新的长训闭环成绩。[去重复核](alignment/v215_contact_policy/shared_scan_crosscheck_20261120.json) · [去重预检编号](alignment/v215_contact_policy/capacity_dedup_job.txt)

## 2026-11-20 稠密轮廓双臂验收与触点诊断

稠密轮廓 v205 的恢复 GPU 和独立 CPU 都已完成。已完成的原首臂 512 个更新字节一致，两臂各 512 个新更新完整验收。89 个独立窗的定位排序均为 64.52%，完整动作 MAE 为四格 0.011929、全轮廓 0.011956。全轮廓未达到长训准入。[恢复证明](alignment/v205_dense_motion_attention/restore_recovery_verified.json) · [配对验收](alignment/v205_dense_motion_attention/verified.json)

原始 clean 示范的双指接触标签 v212 已通过十任务独立验收。277 个训练、62 个验证示范中，有 154／27 个示范留下 216／40 个合格抓取前画面，含 180／32 个唯一接触事件。按同一物体的接触持续、后续 2 cm 位移、机械臂状态和可见轮廓配准确认。v213 从当前腕部的首个实际动作读取层提取特征，比较同轮廓几何、平均视觉特征、局部触点热图和空间错位控制。CPU 合成热图检查已执行，实际只用原始 clean 数据。项目盘零新增预留、零新增策略更新。[原始标签独立验收](alignment/v212_clean_bilateral_grasp_targets/verified.json) · [冻结动作读出](alignment/v213_bilateral_contact_readout/README.md)

v188 已验收固定全部 120 个 Plus，候选 64/120 对原生 62/120，clean 19/20 对 20/20。光照 33/40 对 32/40，背景 10/40 对 12/40，传感器 21/40 对 18/40。v191 的前 100 个 Plus 已验收，动作选择 61/100 对 60/100，clean 均 20/20，最后分片继续。v210 的 `7209965` 与 v202 的 `7208744` 已在各自预锁的 5,000 次新增更新中写入连续实训记录，终点待运行。旧 32-token 和独立动作头保持暂停。[v188 完整配对](alignment/v188_inference_grounded_policy/development/verified_paired_10k_clean20_plus120.json) · [v191 配对](alignment/v191_motion_choice_policy/development/verified_paired_10k_clean20_plus100.json) · [v210](alignment/v210_foreground_direct_trial/production/GPU_7209965/updates.jsonl) · [v202](alignment/v202_joint_response_training/production/GPU_7208744/updates.jsonl)

v213 已完成全部 212 个预锁窗口的原生动作读取特征。首个 CPU 在迭代上限停止，提高上限的结果也未通过嵌套目标验收。保持原目标，重参数化求解器的 `7210564` 已通过方向导数、梯度和嵌套目标检查。局部腕部视觉在 27 条独立示范上将指尖定位误差降低 0.633 px，描述区间 [0.330,0.918] px。平均视觉特征误差差值的区间跨零。这是离线定位信号，暂无策略收益。[数值核验后结果](alignment/v213_bilateral_contact_readout/conditioned_spatial_verified.json) · [原错误](alignment/v213_bilateral_contact_readout/audit-7210395.log) · [第一轮恢复](alignment/v213_bilateral_contact_readout/optimizer_recovery_verified.json)

v214 双指热图的可微实现通过 CPU 合成腕部梯度检查。按固定规则从原始 clean 九个有标签任务各选一窗，H100 `7210664` 已运行，检查实际动作读取、原始缓存对照、直接当前腕部和视频 LoRA 梯度。新增策略优化器更新为零。之后的策略比较仍以独立 clean 和直接 Plus 的闭环计分验收。[v214 实现与回执](alignment/v214_bilateral_contact_alignment/README.md)

## 2026-11-20 32-token 回归的首段动作配对复核

相对同权重恢复原生 H17 的参照，三组 learned32 在同一批 20 个 clean 案例中，每一案的首个 8 步动作块平移和旋转 RMS 差都大于旧原生 warm 20k 的对应差值，三组首块夹爪命令均一致。无对齐同权重切换为原生 784 后，clean 由 5/20 恢复至 20/20，15 例败转胜。检查只复用已保存的逐案数据，旧 learned32 和独立新动作头保持暂停，新增训练、GPU 作业和 rollout 均为零。[首块逐案记录](alignment/clean_interface_diagnosis_20261118/warm_baseline_readback_20261120_et1050.csv) · [闭环与训练核验](alignment/clean_interface_diagnosis_20261118/verified_clean_regression_20261120.md)

## 2026-11-20 背景机械回放完整验收与时序范围分解

40 个背景 Plus 的原始两策略机械回放完整验收，连同配对 clean 两侧共 120 个归档动作，无新增计分。25 个共享失败中，v184 无查询腕部有 19 个未形成双指接触，20 个未将 clean 首物体移动 2 cm；同原生为 18 和 19。三个 v184 新成功案例中原生都能移动首物体，说明背景还包含操作后段失败。[完整物理比较](alignment/v208_query_free_background_mechanics/verified_mechanics.json)

时序 v209 两 GPU 与恢复 CPU `7209970` 已完成。几何 93.44%，加视觉 96.00%，全视角没有通过原 3 pp 门槛；腕部 88.07% 到 98.28%，原视觉余弦 97.41%；外部 97.69% 到 92.90%。真实不同物体几何 100%。独立腕部纯视觉对照 `7210017` 已提交，训练只使用原 clean 特征。[时序实测](alignment/v209_temporal_foreground_correspondence/verified.json) · [纯腕部对照](alignment/v211_wrist_temporal_identity/plan.json)

局部前景直接试验 v210 已实际通过新容量准入，**399,950,286,208 B**，保留完整 optimizer。训练 H100 `7209965` 已提交，仍待资源；5,000 步与直接评测结果未填。旧 v207 的停止判定保留。v202 已写出累计 7,500 次联合响应更新，正在中途固定验证。[容量](alignment/v210_foreground_direct_trial/production/capacity_at_admission.json) · [实际调度](alignment/v210_foreground_direct_trial/production/submission.json)

独立纯腕部时间身份 CPU `7210017` 已结束。61 个实际不同物体的验证配对上，学习视觉度量 **93.89%**、原余弦 **89.44%**、错位查询 **53.89%**。差 +4.44 pp，配对区间 [0.00,+10.00] pp。原阈值严格要求下界为正，尚未提名额外策略训练，无新增计分。[结果](alignment/v211_wrist_temporal_identity/verified.json)

## 2026-11-20 两臂局部前景验收与第二项直接试验

局部前景 v206 两臂各 512 更新完成，原生及候选的权重、Adam、RNG、实际动作都完整恢复。独立 62 示范排序 **94.088% → 94.167%**，排序损失变化 −4.39e−6 且区间跨零，原 v207 准入未通过。独立 142 窗动作误差略降。单独锁 v210 直接试验 `7209924`／`7209925`，全部 308 条原始 clean 训练示范、固定 5k 和原 120 Plus，保留原停止收据。完成分支的保守容量预检 **399,950,340,992 B** 含新完整 checkpoint，可保留优化器；不会在此预检计入新分支尚未获得的评测空间。[独立短训](alignment/v206_local_foreground_policy/verified.json) · [直接续训](alignment/v210_foreground_direct_trial/submission_chain.json) · [容量预检](alignment/v207_local_foreground_continuation/capacity_preview_7209775.json)

v188 验收前 60 个 Plus 为 36/60 对 35/60，clean 19/20 对 20/20。v191 前 40 个 Plus 为 24/40 对 25/40，clean 20/20 对 20/20。两者按原协议继续。v209 两路真实提取均完成，等待独立按示范拟合，尚没有上线候选。两路背景回放中第二半的 60 条归档动作已独立验收。[v188 前 60](alignment/v188_inference_grounded_policy/development/verified_paired_10k_clean20_plus60.json) · [v191 前 40](alignment/v191_motion_choice_policy/development/verified_paired_10k_clean20_plus40.json) · [回放半片](alignment/v208_query_free_background_mechanics/part1/verified.json)

## 2026-11-20 十任务原始 clean 时序物体匹配与前景实训

v209 从原始未改动的 clean LIBERO-10 锁定 1,631 训练画面对和 363 独立验证对，共 272／60 条互斥示范、十任务。正例在相同时段物体新位置，负例为严格排除其他注册物体后的旧位置；进一步保留 707／151 个同画面其他物体对照。从已验收 v184 的 10k 提取原生动作读取层，`7209712` 两项实际运行，独立 CPU `7209713` 等待。尚无新策略或 Phase 终点评分。[时序实现](alignment/v209_temporal_foreground_correspondence/README.md) · [实际作业](alignment/v209_temporal_foreground_correspondence/submission.json)

72/120 策略全部 5,000 实际更新逐步复核，常规及 1,250 辅助标签都属于原始训练划分。十任务中 4 个净增、6 个持平。背景机械回放首轮两片均运行，在同协议复现到 47／120 条归档动作，未产生新增计分结果。v206 原生首臂 512 次更新完整恢复通过，候选真实视频 LoRA 辅助梯度 0.0248466、直接作用只在当前帧。v202 联合响应到实际 7,011 更新。[训练来源与十任务](alignment/reports/query_free_clean_lineage_and_per_task_120.json) · [背景回放作业](alignment/v208_query_free_background_mechanics/worker_dispatch.json) · [前景训练](alignment/v206_local_foreground_policy/GPU_7209342/local_foreground_updates.jsonl)

为局部前景后续优先保存可恢复完整优化器，加入独立终态及旧账本核验；CPU `7209775` 为不增加训练或写团队盘的真实容量测量，后续仍按提交时实际容量再判定。[实际预检作业](alignment/v207_local_foreground_continuation/capacity_preview_job.txt)

## 2026-11-20 完整 Plus 更新为 72/120，背景仍是短板

无查询腕部 10k 的 **72/120（60.0%）** 为同固定、完整已验收开发清单当前最高，匹配原生 10k **62/120（51.7%）**，两者 clean 都 **20/20**。14 增益、4 退化，差 +8.33 pp，任务描述区间 +1.67 至 +15.83 pp。光照 36/40 对 32/40，背景 13/40 对 12/40，传感器 23/40 对 18/40。此前腕部 10k 的 69/120 低 3 个成功，配对描述区间跨零。全部 120 个开局真实动作块的扰动-配对 clean 方向中，新增成功 14 案有 7 案动作差减小。现有证据不支持开局扰动幅度普遍下降。[完整三方](alignment/reports/query_free_vs_correspondence_plus120.json) · [原评分与任务区间](alignment/v184_query_free_wrist_policy/development/summary.json) · [同起点实际动作复算](alignment/reports/query_free_ood_clean_first_actions_plus120.json)

轮廓注意力 v205 首臂 512 个真实更新完成，恢复序列化读取字段名失败。保留原日志并提交 `7209585`、`7209586`，只适配现有计划来源哈希字段，固定序列前缀逐值匹配。局部前景 v206 和联合响应 v202 仍实际运行；条件长训与直接评测调度 `7209419`、`7209420` 等独立验证与容量。无查询腕部对应 40 个完整背景的存档动作分析已进入调度，不产生新增评分。[轮廓恢复](alignment/v205_dense_motion_attention/restore_recovery_submission.json) · [前景继续](alignment/v207_local_foreground_continuation/scheduler_submission.json) · [背景重放](alignment/v208_query_free_background_mechanics/dispatch_submission.json)

## 2026-11-20 局部前景 5k 条件准入与背景阶段分析

两项轮廓 GPU 已实际写出训练更新。v205 首臂四格到 5,325，v206 匹配原生首臂到 5,175，联合响应长训 v202 到 6,184。已固定 v207 的完整 5,000 步与 20 clean／120 Plus 配对，全部 308 原始 clean 训练示范，和短训前缀逐字段绑定；调度 `7209419` 等真实 v206 独立准入、`7209420` 等完整权重与容量。当前 v207 无 GPU 训练提交。[条件准入](alignment/v207_local_foreground_continuation/README.md)

对前 100 个真实 Plus 的实际首八步命令重新计算其与对应 clean 的 XYZ 变化。在完全相同物理起点，v184 比原生的整体差值为 0.000049（动作命令坐标），任务聚类区间 −0.000107 至 +0.000199；12 个新增成功中有 6 个减小。背景纹理的开局动作变化中位数约为 0.122，两组相近，支持继续检查抓取与放置过程。已提交 CPU `7209456`，仅在完整评分后固定 40 背景、20 clean 两组旧动作做阶段分析。该分析不增加评分或训练数据。[100 案首段](alignment/reports/query_free_ood_clean_first_actions_plus100.json) · [阶段计划](alignment/v208_query_free_background_mechanics/README.md)

## 2026-11-20 完整轮廓验收、局部前景及真实查询两项实验

v204 真实双相机提取和独立验证已全部完成。前景与邻近未标注格的排序为 **94.10%**，只有位置为 **82.03%**，错位视觉 **56.38%**。在独立 62 条示范上的增益 +12.07 pp，描述区间 +10.33 至 +13.94 pp。基于此实际证据，v206 从共同 5k 启动前景对齐与无对齐各 512 次的同窗口更新，H100 `7209342`、CPU `7209343`，尚无新控制成绩。v205 的真实轮廓／四格比较 `7209110` 已取得另一节点的 H100；无查询腕部末片 `7209119` 已实际运行。v191 验收前 20 clean 均成功。[v204 独立读出](alignment/v204_local_foreground_alignment/verified.json) · [v206 作业](alignment/v206_local_foreground_policy/submission.json) · [v191 clean](alignment/v191_motion_choice_policy/development/verified_paired_10k_clean20_plus0.json)

无查询腕部进一步完成前 100 个 Plus，**69/100**，同期原生 **60/100**，此前完整评测最好的腕部对应策略在同样 100 案为 **65/100**。无查询与原生 clean 都为 20/20。背景、传感器分别为 13/32 对 12/32、22/32 对 17/32。末片 `7209119` 已按固定协议提交。直接注意力 v188 前 20 个 Plus 为 17/20 对原生 18/20。[逐案三策略对照](alignment/reports/query_free_vs_correspondence_plus100.json) · [v188 首批 Plus](alignment/v188_inference_grounded_policy/development/verified_paired_10k_clean20_plus20.json)

v204 原始训练切片 `7209003_0` 实际完成，验证恢复到 `7209108_1`，CPU `7209109` 仍等待同一固定验证。v205 初次在 CUDA 初始化失败、零更新，已保持计划提交 `7209110`、验收 `7209111`。记录保留两条实际失败日志。联合响应长训 v202 已持续通过 5,500 次累计更新。[v204 回执](alignment/v204_local_foreground_alignment/validation_qualified_retry.json) · [v205 接续](alignment/v205_dense_motion_attention/recovery_submission.json)

原始十任务共验收 **10,706 个训练和 2,382 个验证单视角轮廓**，覆盖 277／62 条严格互斥的原始示范。四条重放终点未通过的示范无标签。89 个实际独立验证窗的腕部注意力中，完整轮廓移动物体排序 64.52%，同窗四格 55.95%，按示范等权差 +8.57 pp，描述区间 +0.89 至 +17.08 pp。四格覆盖约 65.4% 的实际面积。[标签终验](alignment/v201_clean_foreground_support/verified.json) · [同注意力比较](alignment/v203_foreground_attention_audit/verified.json)

v204 从原始 277／62 示范锁定 1,602 个训练／356 个验证窗，实际提取第一动作读取层当前两相机的局部前景与相邻未标注格。基于同画面、同坐标等严格对照，不增加 RGB。CUDA 初始化失败的验证项单独换分配 `7209086`，保留原训练 `7209003_0`，独立 CPU `7209087`。v205 已提交 H100 `7209070` 与独立 CPU `7209071`，从同一原生 5k 比较四格和完整轮廓的每组 512 个真实更新。两项新增团队盘预留为零。[局部外观](alignment/v204_local_foreground_alignment/README.md) · [同一动作查询对比](alignment/v205_dense_motion_attention/README.md)

此前跨视角腕部 v180 已完整验收，Plus **62/120 对原生 62/120**，clean 都 20/20。无查询腕部 v184 前 80 Plus 为 **53/80 对 44/80**，有 12 胜 3 负，背景 11/28 对 10/28。联合响应 v202 已实际写出优化器更新，后续评测依赖固定 10k。v191 完成 5,000 次实际更新并完整恢复，已开始固定 clean 首片。[完结的 v180](alignment/v180_dense_wrist_policy/development/verified_paired_10k_clean20_plus120.json) · [v184 八十](alignment/v184_query_free_wrist_policy/development/verified_paired_10k_clean20_plus80.json) · [v191 训练](alignment/v191_motion_choice_policy/production/GPU_7206340/completed.json)

## 2026-11-20 腕部 20k 全量结果，联合响应启动与轮廓逐示范恢复

原始固定的 20 clean 和 120 Plus 已完成三路配对。腕部对齐 20k、同预算原生 20k、同方法 10k 的 clean 均为 20/20，Plus 分别为 **66/120、68/120、69/120**。腕部 20k 较同方法 10k 的传感器 17/40 对 23/40，背景 13/40 对 12/40。旧 32-token 和独立动作头保持暂停。[完整三路逐案](alignment/v146_wrist_correspondence_scale/development/verified_scaling_prefix_clean20_plus120.json)

v200 两条分支 128 步完成独立验收。移动误差只降 0.0034 mm，描述区间跨过零，动作和视频损失原生复现通过，候选的真实辅助梯度到视频 LoRA。释放已完成 v146 评测的 96,466,624 B 未用预留。没有删除资产，实际新准入预计 399,961,918,848 B。原生联合响应 `7208744` 已实际运行并加载 C0，计划从共同 5k 增加固定 5,000 次原始 clean 更新，独立控制器 `7208663` 等价配对评测尚待该训练终点。[独立验收](alignment/v200_joint_response_alignment/verified.json) · [实际准入](alignment/v202_joint_response_training/production/capacity_at_admission.json) · [训练回执](alignment/v202_joint_response_training/production/submission.json)

v201 的七个成功标签分片已核对 9,182 个训练和 2,006 个验证的单物体单视角轮廓，覆盖 204 和 44 条独立示范。三个分片重放终点有拒收，`7208823` 正实际恢复任务 03、08、09。失败示范只能计入排除，不产生标签。原始图像、相机和空间核验不变。独立验收 `7208824` 后，`7208825` 复用已有注意力图，对比真实完整轮廓和四个中心格，逐示范评估移动物体选择。[恢复作业](alignment/v201_clean_foreground_support/endpoint_rescue_submission.json) · [预锁注意力比较](alignment/v203_foreground_attention_audit/plan.json)

跨视角腕部 v180 的前 100 个 Plus 与原生各为 60/100，clean 各 20/20；无查询腕部 v184 前 40 个为 29/40 对 25/40，clean 各 20/20。v188 恢复训练完成真实 5,000 次新增更新，固定 10k 已进入 clean 首片评测。[v180 前百案](alignment/v180_dense_wrist_policy/development/verified_paired_10k_clean20_plus100.json) · [v184 前四十案](alignment/v184_query_free_wrist_policy/development/verified_paired_10k_clean20_plus40.json) · [v188 训练完成](alignment/v188_inference_grounded_policy/production/GPU_7206006/completed.json)

随后验收了无查询腕部的前 60 个 Plus，为 **41/60 对 35/60**，7 例改善、1 例退化，背景 10/20 对 9/20。较早的跨视角腕部前百案尚无净变化。动作推理注意力 v188 首批 clean 为 **19/20 对 20/20**，首个 Plus 分片已经运行。上述均使用同一批暴露开发初态。[v184 前六十](alignment/v184_query_free_wrist_policy/development/verified_paired_10k_clean20_plus60.json) · [v188 clean](alignment/v188_inference_grounded_policy/development/verified_paired_10k_clean20_plus0.json)

## 2026-11-20 32-token 与原生动作头回归复核

CPU 复算同一批 clean 开发案例及 76 个验证点。固定无对齐 20k 权重，只恢复原生 784-token 输入，5/20 升至 20/20。三组 learned32 共同失败的 7 例都由原生恢复，分布在四个任务。训练在最早共同完整 2k 记录已出现三组动作 FM 为原生 warm 的 40.2–48.3 倍，20k 仍为 14.1–14.8 倍。完整发布动作头在旧 32 实验中只有 Q/V LoRA 更新，实际首块重放及命令记录已核对。维持旧 32 和独立多层动作头暂停。本次新增训练更新、GPU 作业和 rollout 均为零。[CPU 汇总](alignment/clean_interface_diagnosis_20261118/task_and_loss_recheck_20261120.json) · [闭环、训练和执行证据](alignment/clean_interface_diagnosis_20261118/verified_clean_regression_20261120.md)

## 2026-11-20 联合短训实际完成更新与 clean 物体轮廓

联合响应 v200 两臂均实际写入 128 次连续更新。原生动作和视频损失全部复现，候选辅助梯度实际到达视频 LoRA，范数 0.000464465，直接位置仅当前视觉。同一 H100 仍在隔离验证和恢复检查。固定 5,000 次的条件准入 `7208504` 与直接评测控制器 `7208505` 已提交，只在独立短训和现有团队盘硬限额实际满足后提交训练。[实际候选更新](alignment/v200_joint_response_alignment/GPU_7208100/joint_response_updates.jsonl) · [长训与评测依赖](alignment/v202_joint_response_training/submission.json)

v201 已锁原始 343 条示范、十个任务的可见轮廓标注。保持当前物体和已存原图真实配准检查、像素面积及空间位置一致性，只保存 14×14 面积标签。H100 `7208452` 首四项已产生运行中的真实配准记录。独立 CPU `7208453` 等最终标签，零策略更新和新增团队盘预留。[干净轮廓方案](alignment/v201_clean_foreground_support/README.md) · [实际作业](alignment/v201_clean_foreground_support/submission.json)

## 2026-11-20 动作响应交互与独立采样

腕部对应 20k 前 60 个固定 Plus 已完成。对齐 20k **35/60**，同预算原生 **36/60**，同方法 10k **37/60**。背景 9/20 对 7/20 和 9/20；传感器 8/20 对 11/20 和 11/20。无查询腕部定位 10k 的 20 clean 与匹配原生均 20/20，首个 Plus 仅把原待运行作业 `7207755` 调至已验收备用 H100。[60 案三向结果](alignment/v146_wrist_correspondence_scale/development/verified_scaling_prefix_clean20_plus60.json) · [无查询 clean](alignment/v184_query_free_wrist_policy/development/verified_paired_10k_clean20_plus0.json) · [同一作业调度](alignment/v184_query_free_wrist_policy/development/node_update_7207755.json)

v197 保留 v196 同一原始 clean 视觉特征，固定对比视觉与动作交互、原相加和同规模本体交互，置换命令匹配无真实物体坐标。CPU `7207757` 等待真实视觉缓存。v198 固定同一视觉记忆，运行实际仅换动作噪声的三个原生候选。独立 CPU 用 clean 学到的目标位移与候选动作的预测位移排序，保护原生夹爪并设低运动回退。H100 `7207836` 和 CPU `7207837` 已真实提交，新策略更新与共享盘预留为零。[交互对照](alignment/v197_visual_control_interaction/README.md) · [实际候选入口](alignment/v198_response_guided_actions/README.md)

v196 和 v197 均已独立验收。在 397 个移动、479 个静止窗上，加入真实动作和当前视觉的误差为 2.423 和 1.909 cm，相同本体＋动作是 2.728 和 2.094 cm。v197 视觉＋动作相加的移动误差为 2.477 cm；同样保留视觉主项时，加视觉×动作为 2.189 cm，加本体×动作为 2.035 cm。v199 CPU `7208011` 以同规模本体交互并在训练折外拟合视觉残差，隔离视觉边际收益。v198 原首跑 CUDA 初始化失败且无结果，保留并按同一计划换 H100 `7207895`，已验收两个历史首块和 RNG；CPU `7207896` 等真实完整候选，同时 `7208012` 做更强的动作选择对照。[v196](alignment/v196_visual_action_response/verified.json) · [v197](alignment/v197_visual_control_interaction/verified.json) · [v199](alignment/v199_visual_response_residual/submission.json) · [v198 同权重回执](alignment/v198_response_guided_actions/GPU_7207895/initial_readback.json)

v199 残差方案已结束，移动误差 2.166→2.014 cm，静止 1.584→1.627 cm，未通过。联合拟合保留强本体×动作并加入当前视觉，移动 2.166→2.035 cm、静止 1.584→1.565 cm。锁定该联合读出并提交 v200 两臂真实 128 步训练，含全部原动作损失复现、实际辅助梯度、持出验证和完整恢复。CPU `7208099`、H100 `7208100`、独立验收 `7208101`，不新增团队盘占用。[clean 残差](alignment/v199_visual_response_residual/verified.json) · [联合训练计划与回执](alignment/v200_joint_response_alignment/README.md)

腕部 20k 已验收前 100 案 **62/100**，原生 20k **66/100**，同方法 10k **65/100**。背景 13/32 对 11/32 和 12/32；传感器 15/32 对 21/32 和 21/32；末片按原顺序。跨视角腕部 v180 前 80 案已核验，第五个 Plus 分片 `7208138` 在相机严格校验、零动作时退出。CPU `7208245` 已提交备用同协议恢复，正常计分不重跑。[20k 100 案回读](alignment/v146_wrist_correspondence_scale/development/verified_scaling_prefix_clean20_plus100.json) · [v180 恢复回执](alignment/v180_dense_wrist_policy/development/restore_7208138_submission.json)

v198 全部 837 个原始 clean 候选窗口已验收。移动组视觉交互替换 271 个原生动作块，完整和前四步 MAE 0.012358／0.012464，原生 0.012347／0.012468，共识 0.012309／0.012422。未通过固定门槛，0 新闭环。v200 CPU 复现联合读出预测，实际单卡已分配，训练步数待记账。[固定候选检验](alignment/v198_response_guided_actions/verified.json) · [更强交互控制](alignment/v199_visual_response_residual/verified_candidate_control.json) · [实际资源](alignment/v200_joint_response_alignment/actual_single_gpu_7208100.json)

v200 H100 实际复现全部 876 个物体窗，最大误差 1.41×10⁻⁸ m，20 个训练窗实测校准权重 0.11012。已复算原生臂的 128 个实际更新，完全复现历史动作和视频损失。候选更新和独立短训结论尚待完成。[真实前向与校准](alignment/v200_joint_response_alignment/GPU_7208100/initial.json) · [原生臂实际更新](alignment/v200_joint_response_alignment/GPU_7208100/matched_native_updates.jsonl)

无查询定位 v184 前 20 Plus 两臂各 18/20，clean 均 20/20。全部 40 条存档动作的首块和完整数组均不同，首块六个连续分量 RMS 的 Plus 中位数 0.001010。跨视角定位 v180 前 80 案为 **44/80 对 44/80**，背景 9/28 对 10/28。两组继续按原固定案例执行。[v184 首批](alignment/v184_query_free_wrist_policy/development/verified_paired_10k_clean20_plus20.json) · [执行动作复核](alignment/v184_query_free_wrist_policy/development/verified_action_change_clean20_plus20.json) · [v180 前 80](alignment/v180_dense_wrist_policy/development/verified_paired_10k_clean20_plus80.json)

## 2026-11-20 完整物体位移对照与 clean 动作选择

v168 20 clean 和 120 Plus 已全部完成。Clean 均 20/20。Plus **64/120 对 62/120**，七胜五退，任务配对描述区间 −4.17 至 +7.50 个百分点。光照 33/40 对 32/40，背景 11/40 对 12/40，特定传感器扰动 20/40 对 18/40。末片及控制器均正常结束。[完整对照](alignment/v168_clean_object_motion_alignment/development/summary.json) · [独立逐案回读](alignment/v168_clean_object_motion_alignment/development/verified_paired_10k_clean20_plus120.json)

全任务运动 v173 已完成完整固定开发集。Clean 双方 **20/20**，Plus **68/120 对 62/120**（10 胜 4 退），按任务配对描述区间为 −1.67 至 +13.33 个百分点。光照 35/40 对 32/40，传感器 21/40 对 18/40，背景均 12/40。和腕部对应 69/120 完整配对，腕部独有八个、全任务运动独有七个，事后并集 76/120，背景并集 15/40，仅描述两条既有轨迹的可见上限。[全任务位移统计](alignment/v173_full_motion_alignment/development/summary.json) · [完整逐案复算](alignment/v173_full_motion_alignment/development/verified_paired_10k_clean20_plus120.json) · [两策略逐案重叠](alignment/reports/verified_wrist_gated_motion_overlap_plus120.json)

v194 在三份原生接口 10k 权重上测量同一 clean 输入的动作一致性，按锁定规则从 308 条原始训练示范拟合动作选择，保持 71 条隔离验证。Plus 数据不参与拟合。首次作业发现冻结参数使旧校验读取空参数集合，未产出完整前向数据，证据保留。CPU 修正并验证预期散列后，原案原种子重提 H100 数组 `7207415`、独立验收 `7207416`，待真实结果。[方案](alignment/v194_clean_policy_arbitration/README.md) · [作业](alignment/v194_clean_policy_arbitration/submission.json)

替代数组三个 H100 均已恢复各自 336 个已调参数，权重冻结后哈希一致，按历史逐字节复现三份真实开局动作并验证 RNG 一致。三个分片均进入真实 clean 前向。v168 已闭合评测实占 41,326,592 B，在现有 100,000,000 B 预留内尚有 58,673,408 B 可由后续准入按现有逻辑复用，原资产保留。[选择器权重及首动作核验](alignment/v194_clean_policy_arbitration/README.md) · [v168 终态](alignment/v168_clean_object_motion_alignment/development/dispatch.json)

腕部对应 20k 的第二片 `7207047` 原节点无 CPU 槽，同一待运行作业迁到已验收的备用 H100。20 个新增案例全部结束，前 40 Plus 对齐 20k 和同预算原生均为 **25/40**，同方法 10k 为 **26/40**。背景分别为 7/12、6/12、8/12，clean 三组仍为 20/20。[40 案三向核验](alignment/v146_wrist_correspondence_scale/development/verified_scaling_prefix_clean20_plus40.json) · [同一 Slurm 作业迁移](alignment/v146_wrist_correspondence_scale/development/node_update_7207047.json)

v184 无查询腕部定位已完成额外 5,000 次原始 clean 更新，独立核对 10k 端点 SHA 和完整恢复。动作 MAE 原生 0.0120301、对齐 0.0120506，持出定位各为 241/466。首个 clean 分片已提交 `7207562`。v180 已验收前 40 Plus **22/40 对 25/40**，三个净退化均来自背景纹理 6/12 对 9/12。[无查询端点](alignment/v184_query_free_wrist_policy/production/GPU_7205171/completed.json) · [跨视角 40 案](alignment/v180_dense_wrist_policy/development/verified_paired_10k_clean20_plus40.json)

新动作条件探针在移动持出窗的平均误差为原状态 3.245 cm、加真实八步动作 2.639 cm、加相近其他示范动作 3.057 cm。移动误差有所降低，静止误差上升。CPU `7207545` 完成且 876 个结果已复算。当前相对物体坐标为离线特权输入，已提交 H100 `7207604`、CPU `7207605` 用实际当前动作视觉表示替换坐标，分开验收视觉、动作及置换控制。整个路径只用未增强 clean 示范。[动作条件实测](alignment/v195_clean_action_response/completed.json) · [视觉替代作业](alignment/v196_visual_action_response/submission.json)

三策略选择器 v194 的 616 训练和 142 独立验证窗均完成。选择器完整／首四步动作 MAE 为 0.012159／0.012030，原生为 0.012172／0.011980，固定动作一致性选择为 0.012140／0.011960。73 个动作块换用另一原生策略的完整输出，夹爪一致性通过。未达到固定资格，无新 Plus rollout 或策略更新。[独立核验](alignment/v194_clean_policy_arbitration/verified_clean.json)

## 2026-11-20 原生接口 10k 与 20k 闭环接续

20k 腕部对应的首片 `7206363` 在零动作时被作业租约名称校验拦截。仅兼容内部注册名，原 checkpoint、模型名、数据及协议保持一致。替代 H100 `7206616` 正常结束，三向逐案核验中对齐 20k、原生 20k、对齐 10k 均为 **20/20 clean**，首片 Plus `7206779` 已分配。v180 独立完成从原生 5k 开始的 5,000 次 clean 更新，累计 10k，持出动作 MAE 0.0120196 对原生 0.0120301，定位准确率 61.59% 对 61.80%。固定案例首个 H100 已运行，新分数待验收。[腕部 20k 恢复](alignment/v146_wrist_correspondence_scale/development/claim_key_recovery.json) · [20k clean 同案](alignment/v146_wrist_correspondence_scale/development/verified_scaling_prefix_clean20_plus0.json) · [v180 端点](alignment/v180_dense_wrist_policy/production/GPU_7204406/comparison_clean.json) · [v180 调度](alignment/v180_dense_wrist_policy/development/dispatch.json)

物体位移 v168 固定前 100 个 Plus **60/100 对 60/100**，背景 11/32 对 12/32，传感器 19/32 对 17/32。全任务运动 v173 前 80 个 **49/80 对 44/80**，八胜三退，背景均 10/28，传感器 15/24 对 11/24。两项及各自的原生 clean 均为 20/20。v180 跨视角腕部定位 10k 已独立验收 clean **20/20 对 20/20**。完整开发集分数待余下分片。[v168 配对](alignment/v168_clean_object_motion_alignment/development/verified_paired_10k_clean20_plus100.json) · [v173 配对](alignment/v173_full_motion_alignment/development/verified_paired_10k_clean20_plus80.json) · [v180 clean](alignment/v180_dense_wrist_policy/development/verified_paired_10k_clean20_plus0.json)

v192 的旧 12 条动作全部验收。三个背景失败均先完成奶油奶酪入篮，也接触并移动了黄油，但第二次交互未达入篮谓词。v193 用六项多物体任务的原始 clean 示范检验可用运动阶段标签，严格双相机配准筛得 34 个训练和 8 个独立验证配对。由外部相机检查暂不移动物体，同时保持移动物体双相机验证，筛得 **115 个训练、26 个独立验证配对**。奶油奶酪与黄油任务的独立验证为零。H100 `7206754` 已开始比较视觉历史、当前视觉、任务步数和本体历史，只读 clean 示范。CPU `7206755` 等实际结果。[旧物理重放](alignment/v192_shared_background_regression/mechanics.json) · [原始 clean 资格](alignment/v193_clean_object_handoff/external_context_coverage.json) · [探针调度](alignment/v193_clean_object_handoff/submission.json)

v193 H100 和 CPU 已完成。仅本体历史与再加当前视觉，两个时点均正确的示范各为 26/26，Brier 损失分别 0.01613、0.00544。加入过去视觉变化为 25/26、0.01217，相对当前视觉的损失增加 0.00674，描述区间 [+0.00042,+0.01608]。据此不将该过去视觉变化读出扩大成策略训练，按既定计划继续实际动作监督和直接 Plus 的在途路线。v193 无新策略更新或 rollout。[独立探针结果](alignment/v193_clean_object_handoff/verified_probe.json)

腕部对应续训 20k 第一片完成。固定前 20 Plus 对齐 20k **16/20**、同预算原生 **16/20**、同方法 10k **17/20**。相对原生一胜一退，均为背景纹理。相对同方法 10k 仅一个背景退化。第二片 `7207047` 已提交。[20k 双对照首片](alignment/v146_wrist_correspondence_scale/development/verified_scaling_prefix_clean20_plus20.json)

## 2026-11-20 20k 恢复端点、直接 Plus 与下一物体注意力续训

v146 H100 7203284 正常结束，从安全保存的 15k 真实重放后 5,000 步。独立核对整条 10,000 条记录除时间逐值一致，15k 源权重不变，20k checkpoint 和全量恢复通过。141 个持出窗动作 MAE 0.02420，CPU 7203285 接续直接评测，当前无 20k 策略分数。[完整恢复](alignment/v146_wrist_correspondence_scale/training/GPU_7203284/endpoint_independent_readback.json)

全任务运动 v173 首 20 Plus **17/20 对 18/20**，唯一退化 `plus_t01_c1_v0_i08` 同 v168 首片。v190 36 条原动作已完成；九个共败中抓取对齐 6 案、腕部对应 5 案未移动第一件目标物。两者都未移动者 4 案。初次 CPU 汇总错传遥测外层记录，已在独立核验迹线上修复，无第二次重放。[v173 首片](alignment/v173_full_motion_alignment/development/verified_paired_10k_clean20_plus20.json) · [v190 当前策略物理证据](alignment/v190_shared_background_mechanics/mechanics.json)

v191 监督真实首步动作注意力在同帧移动物体与静止物体之间分配。CPU 已通过 5,000 个原生常规窗口、1,250 个额外配对及原 140 个直接评测病例合同，实际准入 7206281 开始，控制器 7206282 等待。先预留原始可恢复 checkpoint，评测单独核实容量。无新更新或分数。[训练方案及真实作业](alignment/v191_motion_choice_policy/scheduler_submission.json)

随后 v191 CPU 准入完成，含训练预留实算 399,971,868,416 B，原文件保留。H100 7206340 已实际开始加载，评测控制器 7206282 等端点。v146 clean 首片 7206363 已提交。发现两个位移对齐与抓取对齐均在同一个奶油奶酪病例由成功转为 520 步失败，v192 已实交此前保存的十二条动作重放 7206356 和 CPU 7206357，非新评分。[v191 实测容量](alignment/v191_motion_choice_policy/production/capacity_at_admission.json) · [20k 直接计划](alignment/v146_wrist_correspondence_scale/development/plan.json) · [真实物理重放](alignment/v192_shared_background_regression/submission.json)

v191 GPU 7206340 已从原 5k 实际执行前 25 次更新。首四步遗留动作和视频损失精确对照，第 5004 步动静配对辅助梯度 0.14138 到达视频 LoRA，直接当前腕部，来源为原生噪声首步。固定 10k 无实际成绩。v180、v184 的 7.5k 均对同样 233 窗离线回读，检索输出格相对原生 10k 分别 464/466 和 466/466 一致，步数不等。[v191 真实更新](alignment/v191_motion_choice_policy/production/GPU_7206340/initial_updates_readback.json) · [v180 中途](alignment/v180_dense_wrist_policy/production/GPU_7204406/midpoint_independent_readback.json) · [v184 中途](alignment/v184_query_free_wrist_policy/production/GPU_7205171/midpoint_independent_readback.json)

## 2026-11-20 抓取区域完整 Plus、全任务位移端点和动静注意力

抓取区域两个控制策略的固定 20 clean＋120 Plus 已全部完成。Clean 20/20 对 19/20；Plus **65/120 对 64/120**，七增六退，按任务配对描述区间 −5.0 至 +7.5 个百分点。光照 34/40 对 33/40，背景 10/40 对 11/40，噪声 21/40 对 20/40。此前 69/120 的腕部对应与抓取对齐共有 27 个背景失败。在这 27 案上旧原生 20k 的既有真实物理轨迹均失败，其中 20 案未移动第一物体。独立复算确认两组已闭合评测实占 82,944,000 B，可复用 117,056,000 B 未用预留，原文件保留。[完整配对](alignment/v159_carried_region_alignment/development/plus_prefix120_paired_readback.json) · [共同背景](alignment/v159_carried_region_alignment/development/verified_grasp_wrist_overlap_full120.json) · [容量凭证](alignment/v159_carried_region_alignment/development/completed_evaluation_storage_readback.json)

位移 v168 前 40 Plus **24/40 对 25/40**，背景 7/12 对 9/12，光照各 12/16，传感器 5/12 对 4/12。第三片 7206023 已按原顺序提交。全任务运动分解 v173 的 10k 已完整恢复，持出移动误差 2.429→2.379 cm，静止 0.700→0.725 cm，动作 MAE 0.0120301→0.0120122。首 20 clean 已实际分配 7205954。[位移前 40](alignment/v168_clean_object_motion_alignment/development/verified_paired_10k_clean20_plus40.json) · [分解端点](alignment/v173_full_motion_alignment/production/GPU_7203534/endpoint_paired_readback.json)

v188 第一次候选 optimizer 恢复因传入外层 checkpoint record 退出，零更新。修复包装仅索取同一已验证 SHA 的原 gzip receipt，保留原计划和模型，实际恢复 CPU 7205899 已提交和运行。v189 的 H100 7205891 与 CPU 7205893 正常验收，107 个原始 clean 窗中 56 个首步偏向即将移动物体，示范等权 54.61%，区间 43.61%–64.94%。真实辅助梯度到视频和动作 Query LoRA。零优化更新和新 rollout。[恢复链](alignment/v188_inference_grounded_policy/restart_scheduler_7205696.json) · [动静真实读出](alignment/v189_action_attention_intent/verified.json)

恢复 CPU 7205899 完成，同一实验计划、同一原 5k 权重和优化器。容量含预留实测 399,997,577,984 B，替代 H100 7206006 及端点评测 7205900 已实际运行，尚无新策略成绩。[恢复凭证](alignment/v188_inference_grounded_policy/production/checkpoint_restore_recovery.json)

替代 H100 已真实写入第 5004 步，四个初步常规损失与匹配原生对照逐值一致。第 5004 步视频 LoRA 辅助梯度范数 0.119166，直接只当前腕部，输入来自实际首动作采样噪声。[独立恢复更新](alignment/v188_inference_grounded_policy/production/GPU_7206006/recovery_live_start_readback.json)

全任务运动分解 clean H100 7205954 已独立配对为 **20/20 对 20/20**，首个直接 Plus 7206057 已实际运行。位移第三片 7206023 仅在零动作渲染 reset 退出，提交恢复 CPU 7206061。两种对齐策略共有背景任务的 36 条原物理动作已锁定并实交重放 H100 7206059、CPU 7206060，未产生新策略评分。[分解 clean](alignment/v173_full_motion_alignment/development/verified_paired_10k_clean20_plus0.json) · [位移恢复](alignment/v168_clean_object_motion_alignment/development/restore_shard3_submission.json) · [背景重放](alignment/v190_shared_background_mechanics/submission.json)

## 2026-11-20 位移 10k clean 完成，首个真实动作 Query 的对齐验证通过

位移 v168 20 个 clean 已独立逐例配对，候选和原生 10k 均 **20/20**。已提交原协议 Plus 首片 7205629，尚无该分支 OOD 分数。[实际 clean](alignment/v168_clean_object_motion_alignment/development/clean_paired_readback.json)

抓取区域第五片真实完成，前 100 个 Plus 配对 **64/100 对 60/100**，仍七增三退。光照 33/36 对 31/36，背景 10/32 对 11/32，传感器 21/32 对 18/32。最后二十案例的两臂 7205664、7205665 已提交。[100 案逐例](alignment/v159_carried_region_alignment/development/plus_prefix100_paired_readback.json)

H100 7205455、CPU 7205456 实测 233 个独立 clean 窗，932 次动作采样。条件在当前腕部，任务物体邻域注意力 3.88%，等面积错位 3.27%，均匀 3.24%，前两项示范配对差区间为 +0.38 至 +0.85 个百分点。H100 7205547、CPU 7205548 验证六窗首步 Q/K 与真实推理逐值一致，没有专家动作输入，真实视频及动作 Q LoRA 梯度均非零。CPU 7205570 复算 42529472 B 已闭合训练的未用预留，原文件计入。独立 v188 已提交真实容量准入 7205627 与固定评测 7205628，尚无更新。[真实注意力](alignment/v186_action_attention_grounding/verified.json) · [真实首步梯度](alignment/v187_inference_query_grounding/verified.json) · [续训链](alignment/v188_inference_grounded_policy/scheduler_submission.json)

随后 7205627 正常结束，连全部既有占用和在途预留实算 **399,998,307,584 B**，H100 7205696 已开始从共同原生 5k 恢复。7205628 仍等待真实 10k。v159 最后对齐臂 7205665 只移同一待运行作业到同案例已验收的 H100 节点。[v188 实际准入](alignment/v188_inference_grounded_policy/production/capacity_at_admission.json) · [v188 实际 GPU](alignment/v188_inference_grounded_policy/production/submission.json) · [v159 调度](alignment/v159_carried_region_alignment/development/node_update_7205665.json)

## 2026-11-20 位移 10k 端点恢复，抓取区域前 80 案完成

位移对齐 H100 7202783 正常完成 5,000 次续训。独立读取 checkpoint 90,758,012 B 与回执 SHA 相符，权重、AdamW、RNG 及物理动作恢复已经原作业验证。持出 107 个物体窗的移动误差相对同一模型 5k 初值为 2.915→2.904 cm，静止 1.758→1.750 cm，两个变化的示范配对区间均包含零。142 窗动作 MAE 0.0119424→0.0120255。固定 10k 的 clean 分片 7205449 已真实分配并执行，Plus 待固定调度。[恢复回执](alignment/v168_clean_object_motion_alignment/production/GPU_7202783/completed.json) · [端点验证回读](alignment/v168_clean_object_motion_alignment/production/GPU_7202783/endpoint_validation_readback.json)

抓取区域固定前 80 个直接 Plus 已配对核验。aligned 48/80、detached 44/80，七增三退。光照 25/28 对 23/28，背景 8/28 对 9/28，传感器 15/24 对 12/24。剩余四十按原清单。第五片两臂 7205463、7205464 正在执行，其中 aligned 仅修改原待运行作业到已通过同协议节点，未重提。[80 案逐例](alignment/v159_carried_region_alignment/development/plus_prefix80_paired_readback.json)

新的直接动作注意力路线依原腕部空间证据，固定 233 个独立 clean 窗测量实际推理的 Q/K 分配，并在六任务查辅助梯度。H100 7205455 运行，CPU 7205456 等实测，当前无新策略更新或闭环。[注意力合同](alignment/v186_action_attention_grounding/README.md)

## 2026-11-20 无查询腕部定位通过真梯度，原生续训已分配

H100 7204903 与独立 CPU 7204904 正常结束。233 个验证置信图逐值复现，六个原始训练窗的辅助梯度都到达视频 LoRA，范数 0.01310–0.04359，直接只落在当前腕部。CPU 7205028 实测含在途预留 399,835,519,104 B，低于 400 GB；H100 7205171 已保存原生 10k 的 142 动作窗、233 定位窗，恢复共同 5k 后开始真实更新。第 5004 步辅助梯度到视频 LoRA，范数 0.037692。原始动作／视频窗覆盖 308 示范，辅助槽 1,250 个覆盖 179 示范。7205029 从实际 10k 恢复证明接入 20 clean＋120 固定 Plus。暂无新策略分数。[真梯度](alignment/v183_wrist_object_alignment/verified.json) · [真实更新](alignment/v184_query_free_wrist_policy/production/GPU_7205171/updates.jsonl) · [容量实测](alignment/v184_query_free_wrist_policy/production/capacity_at_admission.json)

抓取区域第三片对齐臂 7204896 在相机 reset、零策略动作时退出。CPU 7204958 只恢复该臂。替代 7204982 和原 7204895 均完成并通过严格复算。固定前 60 个 Plus 是 aligned 36/60、detached 34/60。光照各 17/20，背景各 7/20，传感器 12/20 对 10/20。两项传感器增益是同一 noise_39 的两个初态。第四片 7205217、7205218 正在执行。十二条已录动作的 v185 物理重放已完成 GPU 步进，等待独立 CPU 验收。[60 案实际成绩](alignment/v159_carried_region_alignment/development/plus_prefix60_paired_readback.json) · [恢复](alignment/v159_carried_region_alignment/development/recovery_plus_shard3.json) · [已录动作重放](alignment/v185_grasp_sensor_replay/submission.json)

v185 CPU 7205178 已独立通过全部十二条。noise_39 的初态 7 对照未形成双指接触，对齐抬起 6.37 cm 并完成。初态 8 双方都夹住并移动了壶，仅对齐完成放置。另一噪声设置两臂都超时，对齐虽然碰壶和移动超过 2 cm，仍未完成。该机制证据来自固定一项任务的旧动作，无新增策略评分。[逐步物理证据](alignment/v185_grasp_sensor_replay/paired_mechanics.json)

全任务运动分解已实际产出 7.5k 验证。142 动作窗及 876 物体窗上，相对原生 10k 移动误差 2.429→2.406 cm，静止 0.700→0.711 cm，动作 MAE 0.0120301→0.0119706。两 checkpoint 步数不同，固定 10k 评测未完成。[配对中途回读](alignment/v173_full_motion_alignment/production/GPU_7203534/midpoint_paired_readback.json)

## 2026-11-20 无查询任务物体定位已验收

H100 7204752 和 CPU 7204753 完成。六任务 40 条独立 clean 示范上，动作实际读取的当前视觉网格把腕部物体定位误差由 53.77 降到 46.51 像素，错置同一修正为 54.41。命中计数 193/466、242/466、189/466。外部改善较小且示范配对区间包含零。物体中心只做 clean 训练目标与验证评分，不作为该读出位置输入。只针对腕部的合成梯度与函数等价性测试通过，真梯度 H100 7204903 已实际运行，CPU 7204904 等核验，暂无本目标的策略更新或 OOD 成绩。[定位真实结果](alignment/v182_joint_object_localization/verified.json) · [对齐作业](alignment/v183_wrist_object_alignment/submission.json)

抓取区域固定前 40 个 Plus 已独立验收，aligned 25/40、detached 23/40，三增一退。光照各 13/16，背景各 6/12，传感器 6/12 对 4/12。全网格腕部训练已写入 5,968 步，未到 10k 与后续评测。[40 个配对案例](alignment/v159_carried_region_alignment/development/plus_prefix40_paired_readback.json)

## 2026-11-20 三次采样完整验收，双相机无已知查询定位开始

同腕部对应 10k 权重的三次采样与单次采样在固定 120 个已暴露 Plus 上为 **67/120 对 69/120**，5 改善、7 退化。背景 14/40 对 12/40，光照 33/40 对 34/40，传感器 20/40 对 23/40。双方 clean 均 20/20。Plus 规划耗时中位 0.758 秒对 0.253 秒。主对照保留单次采样。六个 Plus writer、clean writer 和控制器均终态，实占 44,798,464 B，另有 80,201,536 B 未使用预留可在后续容量核算中复用。已有文件全部保留。[完整配对](alignment/v163_correspondence_consensus/evaluation/verified_plus_full120_readback.json) · [未用预留核验](alignment/v163_correspondence_consensus/evaluation/completed_storage_readback.json)

抓取区域两臂第一批同 20 案 Plus 实际均 16/20，背景一增一减，下一固定片 7204612、7204613 已运行。腕部全网格 7204406 已写过累计 5,500 步，尚无该策略闭环结果。[抓取逐案配对](alignment/v159_carried_region_alignment/development/plus_prefix20_paired_readback.json) · [腕部真实更新](alignment/v180_dense_wrist_policy/production/GPU_7204406/updates.jsonl)

双相机物体定位锁定 1,022 个原始 clean 训练窗和 233 个独立验证窗，覆盖六个有双物体标签的任务。读取实际第一动作层的当前特征，定位时两相机都不给真实物体位置。H100 7204752 已恢复原生权重并提取特征，CPU 7204753 等单独核验。仅拟合独立读出，本次无新策略训练、Plus 样本输入或闭环计分。[只读合同和 Slurm](alignment/v182_joint_object_localization/README.md)

## 2026-11-20 腕部全网格真实更新开始，摩卡壶 clean 机制已复验

v180 H100 7204406 完成匹配原生 10k 的 142 个动作窗与 466 个定位查询，恢复共同原生 5k 后已写实际更新。第 5004 步真实定位辅助梯度到视频 LoRA，直接路径限当前腕部，尚无新策略分数。[真实训练](alignment/v180_dense_wrist_policy/production/GPU_7204406/updates.jsonl)

7204470/7204471 两条旧动作及严格起点、步数、终止复现。唯一 clean 增益 clean_t02_i08 两臂同在第 85 步开炉；detached 只单指接触，首次未移动 2 cm、最大抬起 0.74 cm；aligned 第 176 步双指接触、第 188 步移动达 2 cm、最大抬起 10.87 cm，第 232 步达放置谓词。该选例没有新计分或训练。[物理证据](alignment/v181_grasp_clean_paired_replay/paired_mechanics.json)

## 2026-11-20 唯一 clean 得失案例的物理重放已锁定

抓取区域的 clean_t02_i08 是完整 20 对中的唯一得失。固定两条已存 actions.npy，在原物理环境复验首次触碰、抬起与炉灶／放置谓词。7204453 GPU、7204454 独立 CPU 已提交，不调用策略或产生新计分。所有真实 Plus 仍独立运行。[动作清单与回执](alignment/v181_grasp_clean_paired_replay/README.md)

## 2026-11-20 抓取区域通过配对 clean，全网格腕部策略已分配

抓取区域 20/20 对 19/20，唯一增益 clean_t02_i08。对齐 232 步完成，无对齐 520 步超时；每个起点、种子与权重核验。首批 Plus 7204404、7204405 已直接运行。[完整 clean 对照](alignment/v159_carried_region_alignment/development/clean_full_paired_readback.json)

全网格腕部策略分支 v180 获得实测容量准入 399,711,037,568 B，H100 7204406 运行，直接闭环控制器 7204283 等实际 10k。CPU 用原始真值本体复现全部 466 个既有持出几何预测，归一化最大差 8.88e-16，本次无验证拟合。新的对齐更新和成绩还没出现。[作业](alignment/v180_dense_wrist_policy/production/submission.json) · [先验复现](alignment/v180_dense_wrist_policy/geometry_readback.json)

## 2026-11-20 六任务全网格腕部梯度真实通过

H100 7204185 和独立 CPU 7204186 完成。六个原始训练样本的辅助梯度均到视频 LoRA，范数 0.06687–0.09779，直接作用域仅当前腕部。实际 75 维几何先验与跨相机视觉映射已保存，损失系数 0.0002210463。v180 准入等待容量提交，本核验无更新或闭环成绩。[独立梯度](alignment/v179_dense_wrist_alignment/verified.json)

## 2026-11-20 全网格腕部策略训练与固定闭环已接入依赖

v180 复用经过验收的 5k 原生动作/视频更新顺序和 AdamW，交叉视角定位损失只在原始 clean 的当前腕部直接反传。CPU 实测 5,000 常规窗、1,250 辅助槽和相同接口的真实公式梯度，因果比较用同序原生 10k。准入 7204282 等六任务 H100 独立核验 7204186，闭环 7204283 等依赖。暂无本分支权重或成绩。较早物体位移 v168 的 7.5k 同策略 clean 复算为移动态 2.903 cm，起点 2.915 cm，同窗动作 MAE 0.01198 对 0.01194；无闭环推论。[实际链](alignment/v180_dense_wrist_policy/scheduler_submission.json) · [中途验证](alignment/v168_clean_object_motion_alignment/production/GPU_7202783/midpoint_verified_readback.json)

## 2026-11-20 抓取区域对齐首组 clean 已验收

对齐 H100 7203836 已完成 20 个 clean，独立核验成功 20/20。无对齐重试 7204140 已取得 H100，保持原重置和案例，当前没有匹配差值或 Plus 成绩。[真实 clean](alignment/v159_carried_region_alignment/development/aligned/verified_shard0.json)

## 2026-11-20 清洁跨视角全网格定位改善，已进入真实损失核验

独立 466 个 held-out 查询中，几何一格内 214，视觉单独 146，融合 284。示范等权像素误差 24.63→21.25；训练数据为原始 clean，腕部真值只计分，外部查询位置属诊断特权。v179 使用当前腕部 196 网格的软定位损失，CPU 7204184 完成，六任务 H100 7204185 已运行，CPU 7204186 待核验。没有新策略更新或 OOD 分数。[实测](alignment/v178_dense_cross_view_retrieval/verified.json) · [实际核验](alignment/v179_dense_wrist_alignment/submission.json)

抓取区域对照的首次 CPU 恢复在写任何分片前因字段大小写退出。修正后 7204124 真实提交 detached 7204140，候选 7203836 保持。相机严格校验和原案例不变。[回执](alignment/v159_carried_region_alignment/development/recovery_first_clean.json)

## 2026-11-20 三次采样前 100 Plus 实测及抓取对照零动作恢复

同权重三次采样 64/100、单次 65/100，四例改善、五例退化。背景 14/32 对 12/32，光照 31/36 对 32/36，传感器 19/32 对 21/32。最后 20 案待独立验收。[逐案配对](alignment/v163_correspondence_consensus/evaluation/verified_plus_prefix100_readback.json)

抓取区域 detached 首片 7203835 在零动作严格 reset 因两相机 RGB 哈希不同退出，物理状态、本体、指令仍一致。健康 aligned 7203836 通过 reset 并继续执行。已提交恢复 CPU 7204088，只恢复没有成绩的失败对照，不放宽任何起点条件。[恢复回执](alignment/v159_carried_region_alignment/development/clean_recovery_cpu_submission.json)

## 2026-11-20 扩展至 26 对的运动起始验证完成

几何 23/26、几何加当前动作读取 24/26、纯视觉 16/26，前两者 Brier 0.09825 和 0.11697。19 对同示范中分别 18、19 和 13。训练/验证重新匹配并增加了原始时间相位，先前十对纯视觉的弱优势没有复现在扩大后的配对。没有据此新增策略训练或 Plus 成绩。[独立实测](alignment/v175_shifted_clean_registration/expanded/verified.json) · [逐案增减](alignment/v175_shifted_clean_registration/expanded/paired_comparison_readback.json)

## 2026-11-20 跨视角配对完成、密集定位启动、抓取区域进入直接 clean

同帧跨相机物体配对独立验收 233 个持出窗口。原生余弦 170/233，清洁训练拟合 217/233，给了两个候选腕部位置的几何参照 232/233。v177 固定准入未通过，实际没有 GPU 续训。作为下一场更接近定位的诊断，v178 已提交 H100 7203960 和独立验收，给定外部查询后搜索全部 196 个腕部当前位置，验证目标位置只供最后计分。[跨视角结果](alignment/v176_cross_view_object_correspondence/verified.json) · [密集定位](alignment/v178_dense_cross_view_retrieval/README.md)

抓取区域 10k 原 clean 配对作业 7203835/7203836 已在符合相同物理起点协议的备用 H100 开始运行。原受限节点导致两项请求等待，原作业 ID、评测协议、模型和案例均保留。尚无正式新增成功数。[调度恢复](alignment/v159_carried_region_alignment/development/node_repair_clean_20261120.json)

## 2026-11-20 严格 clean 对照扩大，跨视角策略已提交依赖链

第二时间相位的十个 H100 子任务全数完成，CPU 7203475 独立按前定条件复算。严格原始配对训练 63→148，隔离验证 10→26；验证为 23 个起始示范和八任务，19 对发生在同一示范。扩展读出只在有实际新增独立窗口后启动，尚无策略成绩。[真实扩展](alignment/v175_shifted_clean_registration/verified.json)

跨相机物体对应的策略训练入口和全 140 案直接评测入口已经过 CPU 合同与梯度测试。CPU 7203872 等独立可见性读出 7203743，只有超越原生 cosine 和图像位置／本体参照且容量实测通过才发起实际 5k→10k GPU，评测控制器为 7203873。辅助梯度在当前腕部读取位置，外部目标停止直接梯度。当前策略更新与新闭环均为零。[任务与作业](alignment/v177_cross_view_action_alignment/README.md)

## 2026-11-20 两臂抓取区域 10k 恢复验收，真实物体跨视角对应启动

抓取区域 detached 和 aligned 都执行并保留完整 5,000 次更新，原生共计 10k，两个终点通过参数、AdamW、RNG、物理动作恢复。隔离区域 NLL 从 detached 2.832919 到 aligned 2.831476，17/22 示范有改善。完全 clean 动作 MAE 0.012108 对 0.012128，描述区间跨零。首 clean 分片 7203835、7203836 已提交，尚无新闭环。[逐示范复核](alignment/v159_carried_region_alignment/production/independent_10000_readback.json) · [实际调度](alignment/v159_carried_region_alignment/development/dispatch.json)

全任务运动分解 7203534 已保存匹配原生的 142 动作及 876 物体窗验证，并真实进入 5k→10k 更新。第 5004 步的实际视频 LoRA 辅助梯度约 1.965×10⁻⁵，直接限当前两视角。独立新跨相机任务固定 1,022 训练／233 隔离验证原始帧，同画面两个目标的对应互换作反例。H100 7203742 运行、CPU 7203743 待独立评分，暂无新闭环。[真实续训](alignment/v173_full_motion_alignment/production/GPU_7203534/updates.jsonl) · [跨视角真值](alignment/v176_cross_view_object_correspondence/README.md)

## 2026-11-20 三次采样组合已验收前 80 个 Plus

同权重三次采样与单次成功为 48/80 对 49/80。逐案四例改善、五例退化，背景 12/28 对 10/28、光照 23/28 对 24/28、传感器 13/24 对 15/24。规划耗时中位数 0.759 对 0.253 秒。固定第五片 7203598 已提交，余下 40 例尚未打分。[实际配对及耗时](alignment/v163_correspondence_consensus/evaluation/verified_plus_prefix80_readback.json)

## 2026-11-20 全任务运动分解实际获得 H100

CPU 7203206 实查含保留 399,506,237,248 B，通过 400 GB。5k→10k 新候选 7203534 已取得 H100。训练前用原成功评测的匹配原生 10k 单独验证同 142 个动作窗和 876 个物体窗，然后恢复共同原生 5k。真实全 140 案控制器 7203207 等终点。暂未生成新闭环成绩。[实际作业](alignment/v173_full_motion_alignment/production/submission.json) · [容量](alignment/v173_full_motion_alignment/production/capacity_at_admission.json)

## 2026-11-20 全任务运动分解通过真实数据梯度验收

H100 7203121 与 CPU 7203122 完成。876 个原预测复现最大误差 1.55×10⁻⁷，20 个按任务、阶段固定的梯度窗都到达视频 LoRA，未来位置直接梯度为零。续训容量准入 7203206 已实际执行。严格近似位姿的独立清洁诊断也已完成，10 对中几何 8 对、视觉单独 9 对、两者拼接 7 对。同示范六对几何 6、视觉 5。证据混合，未据此启动该局部路线策略训练。扩大原始第二相位的十任务数组在运行。[运动梯度](alignment/v172_motion_gated_alignment/verified.json) · [严格配对](alignment/v174_clean_motion_onset_pairs/verified.json)

## 2026-11-20 严格物体运动起始配对与恢复训练实测前缀

同任务、同物体且过去八步未明显移动的近似位姿配对已实际锁定，训练 63 对／57 个起始示范、独立验证 10 对／10 个起始示范覆盖六任务。保持原像素、位姿和相位距离限制，配对观察帧不重复。冻结 H17 和第一动作读取层的 H100 `7203426` 已运行，CPU `7203427` 核查将独立计数。为扩覆盖，CPU `7203473`、H100 数组 `7203474`、独立核验 `7203475` 已提交，只在 345 条已核验原始 clean 示范补第二个非重叠相位。未新增训练或闭环。[固定起始配对](alignment/v174_clean_motion_onset_pairs/README.md) · [第二相位](alignment/v175_shifted_clean_registration/README.md)

腕部 20k H100 已从 15k 重播，CPU 逐值复算至少前 141 个实际更新；常规动作、视频及辅助损失与旧轨迹完全一致。较早物体位移对齐长训实际复现全部 512 步资格前缀并到 6,278。此检查未产生新的 Plus 结果。[独立在途复算](alignment/v146_wrist_correspondence_scale/recovery_20261120/independent_inflight_replay_20261120.json)

## 2026-11-20 腕部 20k 精确恢复已取得 H100

CPU 容量准入 7203205 已完成，含已在用／预留 399,506,352,448 B。H100 7203284 已分配，只读取保留的 15k 权重并重播到 20k，7203285 等实际恢复完成才直接评测。旧 20k 141 窗 MAE 0.02420 高于原 10k 的 0.01495。没有新的闭环成绩。新运动分解 5k→10k 仍依赖真实梯度独立验收。[真实恢复](alignment/v146_wrist_correspondence_scale/recovery_20261120/submission.json)

## 2026-11-20 扩展运动分解续训链和腕部 20k 恢复

新全任务运动分解分支复算了 5,000 个完全匹配原生的常规更新及额外 1,250 次辅助曝光，辅助覆盖 279 个原始训练示范。真实梯度核验之后会锁定并准入 5k→10k，包含同一 142/876 clean 验证与固定 20 clean＋120 Plus 直接配对。CPU 准入 7203206 和评测 7203207 已提交，尚无更新或分数。已完成 v119 20k 两支 14 评测分片及控制器均终止，复算其 567,867,136 B 未用预留；所有文件保留并继续计量。[新分支](alignment/v173_full_motion_alignment/README.md)

腕部对应 20k 的 7197621 执行完全部更新和验证，但末端 checkpoint 因旧容量 400,022,481,152 B 在写前断言退出。实读 15k checkpoint 为 90,907,620 B，原计划、AdamW、步数与覆盖通过 CPU 核对。准入 7203205 已提交，只从 15k 恢复并严格重播最后 5,000 次，保留原失败日志和验证。没有可用新 20k 权重或新成绩。[原失败及恢复](alignment/v146_wrist_correspondence_scale/README.md)

同权重三抽样的固定第四 Plus 分片 7202703 在同协议已经验证的备用 H100 节点实际开始，作业号、案例和权重不变。[节点回执](alignment/v163_correspondence_consensus/evaluation/node_update_7202703.json)

## 2026-11-20 全任务运动分解已进入原生梯度验证

冻结读出的可微版本通过 CPU 数值及梯度测试。已提交 `7203120`、`7203121`、`7203122`。先复现全部 876 个已存预测，再从每任务一动一静的原始训练窗核查辅助梯度到视频 LoRA。GPU 未产生实际验证；无新策略更新或闭环。旧 32-token 仍暂停。[作业和复现范围](alignment/v172_motion_gated_alignment/README.md)

## 2026-11-20 全任务的运动概率／位移分解通过独立 clean 读出

H100 `7202606` 和 CPU `7202607` 已完成，独立验证 876 窗／64 条原始示范。采用同一分解，加入动作实际读取的当前特征后，移动误差从纯位姿 4.71 cm 降到 2.42 cm，静止从 1.06 cm 降到 0.71 cm。相对直接视觉回归的 2.65／1.81 cm，两项也改善。任务 03 没有移动验证。这里没有策略更新或 Plus 成绩。[完整指标](alignment/v170_clean_motion_presence/verified.json)

## 2026-11-20 腕部加权完整 Plus 已验收，同画面局部读出达到几何对照上限

腕部变化加权和均匀 20k 的 clean 均 20/20，完整固定 Plus 为 64/120 对 68/120。背景 17/40 对 12/40，光照 30/40 对 35/40，传感器 17/40 对 21/40。全部 120 个起点、种子和结果逐案验收。保持存量权重，不追加同一定权训练。[完整逐案](alignment/v119_wrist_change/paired_eval/20000/verified_plus_full120_readback.json)

同场景物体诊断 v171 在 30 条隔离 clean 示范、107 对上，几何和加局部特征均为 100%。只互换两物体读取位置时，准确率降为 63.22%。局部读出的位置敏感性已实测，但该集合的几何参照已满分，不能证明额外控制收益。首次 CPU 导入报错后只修复 CPU 核验，复用已完成 H100 7202962 的相同预测。没有新训练或 rollout。[独立复算](alignment/v171_same_scene_object_motion/verified.json)

## 2026-11-20 物体位移短训通过固定准入，三次采样完成 60 个配对

物体位移对齐与原生对照各 512 步已实际完成并独立验收。移动误差 0.02913324／0.02913924 m，改善约 0.006 mm，配对区间跨零，其余验证指标在预设门槛内。存储含预留 399,860,980,480 B，候选从共同原生 5k 执行 5,000 次 clean 续训的 `7202783` 已取得 H100。闭环继续等待终点。[配对指标](alignment/v168_clean_object_motion_alignment/verified.json) · [真实提交](alignment/v168_clean_object_motion_alignment/production/submission.json)

现有十任务几何标签共核验 2,791／606 个训练／独立验证移动窗口，覆盖 248／54 条示范。任务 03 摩卡壶无独立移动示范。新同画面一动一静对照固定 457 个训练和 107 个验证配对，两边分别覆盖 131／30 示范、同样六个任务。三个作业 `7202961`、`7202962`、`7202963` 已提交，检验动作读取层局部特征能否超过几何并对位置互换敏感。无新权重或评测。[全任务验收](alignment/v169_clean_object_coverage/README.md) · [配对诊断](alignment/v171_same_scene_object_motion/README.md)

原生腕部对齐 10k 在同权重配对的前 60 个 Plus 上，三次采样 39/60，单次 37/60。三例改善、一例退化。光照 18/20 对 17/20、背景 10/20 对 9/20，传感器均 11/20。Clean 均 20/20。整套 120 待继续。[前 60 逐案复算](alignment/v163_correspondence_consensus/evaluation/verified_plus_prefix60_readback.json)

## 2026-11-20 32-token 接口与原生 warm 基线的逐窗复算

本次只读 CPU 复算 76 份原始验证文件，原文件 SHA-256 全部吻合。共同的 19 个里程碑（2k–20k）上，三组 learned32 每组每点的 142 个 clean 验证窗口动作 FM 都高于 warm 原生基线。同一个无对齐 20k 权重只切换视觉输入，20 个配对 clean 由 5/20 到 20/20。其 20 个固定离线窗口里，直接池化 32 和 learned32 的动作 FM 及采样 MSE 也逐窗高于原生 784。旧 32 实际只微调 475,136 个原动作头 Q/V LoRA 参数。维持训练暂停，本次新增训练、GPU 作业和 rollout 均为零。[逐窗复算和来源](alignment/clean_interface_diagnosis_20261118/paired_window_recheck_20261120.json) · [执行路径与完整对照](alignment/clean_interface_diagnosis_20261118/verified_clean_regression_20261120.md)

## 2026-11-20 全任务的运动／静止读出已提交

旧冻结读出在移动段更准，静止段有误差代价。v170 已提交比较直接位移回归与分开预测运动概率和位移，分别使用本体或第一动作读取层。全任务原始 clean 几何验收完成后，先冻结共同窗口，H100 读取原生 5k 当前特征，再由 CPU 独立逐示范、逐任务复算。依赖作业 7202605／7202606／7202607，无策略更新或 Plus 成绩。[固定比较](alignment/v170_clean_motion_presence/README.md)

## 2026-11-20 同权重采样前 40 结果，clean 物体标签扩大到十任务

腕部运动对齐 10k 的三次采样已完成前 40 个固定 Plus，同权重单采样 26/40，三次采样 28/40。三次采样的三例改善与一例退化逐案起点和种子核对；背景 9/12 对 8/12，光照 14/16 对 13/16，传感器双臂 5/12。重规划中位数 0.765 对 0.254 秒。[逐案和耗时](alignment/v163_correspondence_consensus/evaluation/verified_plus_prefix40_readback.json)

腕部变化加权 20k 已验收前 100 个固定配对。加权／均匀总计 64/100、65/100。背景 17/32 对 12/32，五例改善、零退化；光照 30/36 对 33/36，传感器 17/32 对 20/32。其余 20 个固定案例尚无成绩。[前 100 逐案](alignment/v119_wrist_change/paired_eval/20000/prefix100_readback.json)

v169 的八项 CPU 子任务已实际完成，235/54 个训练／验证示范全部唯一匹配原始动作。与前两项合并共完整匹配 308/71 个示范。动作凭证独立逐值复算。H100 数组 7202418 继续检查本体和双相机几何，待统计可用物体位移覆盖。独立验收 7202419 已提交。未改正在运行的 v168 清单。[八任务范围](alignment/v169_clean_object_coverage/README.md) · [逐值动作验收](alignment/v169_clean_object_coverage/matches_verified.json)

v168 原生匹配对照的 512 次更新已真实完成并逐步验收。原动作和视频损失与历史逐值相同，128 个额外 clean 辅助窗仅诊断。两组最终比较与直接闭环仍待实际执行。[对照前缀](alignment/v168_clean_object_motion_alignment/matched_prefix_verified.json)

v168 候选也已开始实际更新。第 5004 步首次检查到视频 LoRA 的物体位移辅助梯度范数约 0.00477，直接梯度只作用于当前双相机 token。仍需两臂独立验证比较。v169 首三个完整任务已经验收，共有 669 个训练和 160 个独立验证移动窗口，通过双端点本体和双相机检查，覆盖 79/17 个示范。[候选实际追踪](alignment/v168_clean_object_motion_alignment/GPU_7202231/object_motion.jsonl) · [首三任务独立计数](alignment/v169_clean_object_coverage/first_three_geometry_verified.json)

既有抓取区域 v159 两臂的累计 7500 步验证已复算。对齐与对照的区域 NLL 为 2.83044／2.83171，动作 MAE 为 0.0120987／0.0121114，两项配对区间均跨零。两臂继续至预锁终点，暂无闭环成绩。[中点独立复算](alignment/v159_carried_region_alignment/production/independent_7500_readback.json)

## 2026-11-20 真实物体运动读出通过，配对训练与条件直接评测

抓取热图 10k 已完成 20 clean 和 120 Plus 的双臂闭环及独立验收。Clean 均 20/20，Plus 65/120 对 63/120，增量 +1.67 个百分点，任务聚类区间 [−2.5,+6.67]pp。以相同顺序计算，光照 34/40 对 34/40，背景 11/40 对 12/40，传感器 20/40 对 17/40。该方法没有提高背景纹理鲁棒性，也未刷新完整开发集的 69/120。[完整配对结果](alignment/v143_spatial_grasp_policy/development/summary.json) · [逐起点独立复算](alignment/v143_spatial_grasp_policy/development/verified_plus_full120_readback.json)

抓取残差 10k 也已完成全部开发案例，对照与候选共享 5,000 次训练采样。候选／对照 clean 19/20、20/20；Plus 66/120、63/120，增加 2.5pp，任务聚类区间 [−1.67,+6.67]pp。光照 35/40、34/40，背景 10/40、12/40，传感器 21/40、17/40。[完整配对结果](alignment/v145_grasp_residual/development/summary.json) · [逐案独立复算](alignment/v145_grasp_residual/development/verified_plus_full120_readback.json)

抓取热图与完整开发集目前最佳的腕部对应模型起点一致。其中 48/120 个 Plus 两者共同失败，包括 27/40 个背景案例。成功仅归一方的案例分别为热图 3 个、腕部 7 个。这是已曝光开发集同起点比较。[逐案交集](alignment/reports/grasp_heatmap_vs_best_wrist_full_20261120.json)

7202125、7202126 正常结束。10 个隔离移动示范中，位姿与任务参照的八步物体误差 4.91 cm，动作实际读取特征 2.91 cm，示范配对差的描述区间约 −2.61 至 −1.28 cm。静止段从 1.40 到 1.76 cm。摩卡壶无移动验证样本。v168 CPU 7202230 已锁定全 5k 原生顺序；两组各 512 更新的 GPU 7202231 和独立核验 7202232 已提交。条件 5k→10k 及固定直接 Plus 由 7202268、7202269 接续。无新闭环成绩。[冻结读出](alignment/v166_clean_object_motion_readout/verified.json) · [新方法回执](alignment/v168_clean_object_motion_alignment/README.md)

v168 GPU 已在共同 5k 起点复现冻结读出。实际标定权重 0.024953，原生对照已执行 100 次以上，动作和视频目标逐步匹配历史。待两臂完整运行再做独立判断。[实测初态](alignment/v168_clean_object_motion_alignment/GPU_7202231/initial.json)

腕部变化加权 20k 新验收前 80 条，候选 48/80、均匀 50/80。背景 15/28 对 10/28，光照 22/28 对 25/28，传感器 11/24 对 15/24。背景五例败转胜，每一对起点、扰动和 RNG 均核验。当前背景收益未转为整体 OOD 净收益，其余固定案例继续。[前 80 逐案](alignment/v119_wrist_change/paired_eval/20000/prefix80_readback.json)

把腕部加权与均匀的 5k 和 20k 放在同一前 80 案，四组起点和种子逐项相同。加权自身从 50/80 到 48/80，背景从 11/28 到 15/28。5k 相对均匀的总差是 +2 例，20k 是 −2 例。背景的加权净增从 +2 到 +5 例，光照和传感器净降抵消该收益。[跨训练步数复算](alignment/v119_wrist_change/paired_eval/weighted_5k_vs_20k_matched_prefix80.json)

## 2026-11-20 同权重组合首片与 20k 腕部加权前 60 案

腕部运动对齐 10k 加三抽样的第一批直接 Plus 为 18/20，对原同权重单抽样 17/20。唯一变化是一个背景案例转成功。两组 clean 仍为 20/20。Plus 重规划中位耗时 0.786 对 0.252 秒。后续沿原固定清单继续。[同权重前 20](alignment/v163_correspondence_consensus/evaluation/verified_plus_prefix20_readback.json)

腕部变化加权 20k 与均匀对照前 60 案为 38/60 对 39/60。加权背景增至 13/20 对 9/20，光照为 14/20 对 17/20，传感器 11/20 对 13/20。两组 clean 20/20。逐案起点和随机数已核。固定前缀仍不足以判断整套收益。[腕部前 60](alignment/v119_wrist_change/paired_eval/20000/prefix60_readback.json)

冻结物体运动读出 7201928 在模型加载前因为缺少导入而退出，样本和成绩未产生变化。原计划与源码已留存，修复后 7202125 和核验 7202126 已提交，437/107 窗与指标相同。[恢复记录](alignment/v166_clean_object_motion_readout/recovery_submission.json)

## 2026-11-20 热图 100 案、残差 80 案，摩卡壶漂移新对照

抓取热图已验收固定前 100 个 Plus，对齐 62/100、匹配对照 59/100。传感器 19/32 对 15/32，背景 11/32 对 12/32，光照双臂 32/36。残差也已验收前 100 个，候选 63/100、对照 59/100。传感器 20/32 对 15/32，背景 10/32 对 12/32，光照 33/36 对 32/36。在共同前 80 案中，两条路线共同修复四例，其中三例同一任务传感器噪声，两种方法也都在同一个背景案例中由成功变失败。[热图 100](alignment/v143_spatial_grasp_policy/development/verified_plus_prefix100_readback.json) · [残差 100](alignment/v145_grasp_residual/development/verified_plus_prefix100_readback.json) · [同起点交集](alignment/reports/grasp_alignment_overlap_prefix80_20261120.json)

摩卡壶完整动作重放结果已独立核对。33 个训练和 8 个验证中，28/7 个到达原任务终态。在通过终态的示范中，重放有 173/42 个移动至少 2 cm 的八步候选，位姿匹配后只剩 7/0，剩余训练片段来自同一示范并通过双相机。已实际提交 v167 CPU 7202034、GPU 7202035，用相同清单的原始存档状态逐帧恢复检查累计漂移。原标签不被替换，尚无新训练。 [摩卡壶复算](alignment/v165_clean_transport_registration/moka_verified_counts.json) · [独立状态恢复](alignment/v167_clean_moka_state_anchor/README.md)

入篮全部 40/9 个原始训练／验证示范重放完成，奶油奶酪和黄油分别有 310/68、182/35 个双端点各两相机通过的移动窗口。冻结动作读出已锁定 437 个训练窗和 107 个验证窗，覆盖 70/18 个示范，对应 H100 7201928 已运行。此处只拟合诊断读出，没有新增策略训练。[入篮标签](alignment/v165_clean_transport_registration/basket_verified_counts.json) · [动作读出清单](alignment/v166_clean_object_motion_readout/plan.json)

摩卡壶存档状态对照 7202035 正常完成，训练 1,111／验证 264 个取样帧中只有 46／14 个通过位姿、11／3 个再通过两相机。经两端点检查的 6／2 个窗口均未达到 2 cm 位移。本对照未新增可用移动标签。[实际复算](alignment/v167_clean_moka_state_anchor/verified.json)

## 2026-11-20 两个 clean 任务动作全量匹配，冻结物体运动读出已提交

原始 clean 动作匹配 CPU 7201820 完成，单壶 33/8 和入篮 40/9 个训练／验证示范均唯一对应官方 raw，未匹配数为零。两个 H100 已开始双相机核验。v166 固定使用两个端点都通过的八步标签，比较位姿与冻结 H17、第一动作读取层对同一未来物体运动的预测。真实抽屉演示的准备流程已复跑。CPU 7201927、GPU 7201928、验收 7201929 等待两项 clean 重放完成。不使用 Plus 或真实未来作策略输入。[两项实配记录](alignment/v165_clean_transport_registration/plan.json) · [新读出](alignment/v166_clean_object_motion_readout/README.md)

## 2026-11-20 抓取残差 60 案验收及 clean 物体级配准

抓取残差的固定前 60 个 Plus 已验收，候选 36/60、对照 34/60。两次改善都来自同一任务的光照，背景双臂 8/20，传感器双臂 10/20。Clean 候选 19/20、对照 20/20。[完整已验收前缀](alignment/v145_grasp_residual/development/verified_plus_prefix60_readback.json)

组合 v163 的首批 clean 7201371 正常完成并逐案验收。组合与同权重单次采样均为 20/20，重规划耗时中位数分别为 0.759 和 0.253 秒。组合在 613 个计划中有 393 个选择非原始抽样。第一批固定 Plus 7201727 已提交，尚无组合 OOD 分数。[同权重 clean 对照](alignment/v163_correspondence_consensus/evaluation/clean_matched_readback.json) · [实际 Plus 调度](alignment/v163_correspondence_consensus/evaluation/dispatch.json)

v164 只读物体配准 7201687 用 65 秒正常完成。固定的五条原始抽屉示范中，训练 53/93、验证 43/64 帧通过本体和双相机的物体局部检查。八步双端点通过的 50/41 个窗口里，有 16/15 个重放物体移动至少 2 cm。保持完整重放失败的旧结论，现有坐标为视觉核对后的估计。v165 已提交两项背景退化任务的原始动作匹配和条件渲染，CPU 7201820，GPU 7201821、7201822。没有策略训练或新成绩。[物体配准](alignment/v164_clean_object_registration/verified.json) · [双任务扩展](alignment/v165_clean_transport_registration/README.md)

## 2026-11-20 抓取残差 40 案配对，密集 clean 标签及组合闭环提交

累计 10k 抓取热图的固定前 80 个 Plus 已双臂验收，对齐 46/80、同序对照 44/80。5 例败转胜，3 例胜转败。传感器 13/24 对 10/24，三次改善均同一任务；光照 24/28 双臂打平，背景 9/28 对 10/28。Clean 都为 20/20。其余 40 个固定案例继续既有调度。[匹配 80 案](alignment/v143_spatial_grasp_policy/development/verified_plus_prefix80_readback.json)

累计 10k 抓取残差与同序对照的固定前 40 个 Plus 为 24/40 对 22/40，两次败转胜均在光照，背景仍为 6/12 对 6/12，传感器为 4/12 对 4/12。起点、随机数及逐案结果均已验收。后续按已锁定清单进行。[匹配 40 案](alignment/v145_grasp_residual/development/verified_plus_prefix40_readback.json)

密集 clean 放置跟踪 v162 CPU 7201190 正常完成。固定三帧几何前只减小跟踪间隔后，合格示范覆盖由 49/9 到 65/15，按夹爪位姿选三帧为 54/15。两种方法仍未补齐背景重放所指的两个任务。保留无训练的真实数据结果。[固定窗口及结果](alignment/v162_transport_geometry/README.md)

将已有腕部对应 10k clean 训练权重与已验证的三次未来视频噪声共识进行单次抽样同权重对照。CPU 7201291 的完整容量实测含预留为 399,642,142,144 B，通过 400 GB 限额。固定 20 clean 首片 7201371 已获 H100，尚无新分数。后续 120 Plus 使用原开发清单，不运行最终留出。没有新权重或数据上传。[固定组合评测](alignment/v163_correspondence_consensus/README.md) · [实际容量](alignment/v163_correspondence_consensus/capacity.json)

抓取区域对齐 v159 的配对长训 7201044、7201045 已分到 H100，从同一原生 5k 启动并开始写入实际更新。首批累计步数已逐条匹配其各自短训记录，尚无新长训终点或闭环分数。[续训提交](alignment/v159_carried_region_alignment/production/submission.json)

## 2026-11-20 背景重放完成，抓取对齐前 60 案及新 clean 放置标签检查

抓取热图 v143 的累计 10k 两臂均为 clean 20/20，固定配对的前 60 个 Plus 均为 34/60。相对对照两个胜转败、两个败转胜。光照 16/20、背景 8/20、传感器 10/20，各类别也均打平。全部起点、扰动、动作种子和归档元数据已复核，后 60 案继续按既定清单评分。[逐案配对与来源](alignment/v143_spatial_grasp_policy/development/verified_plus_prefix60_readback.json)

v160 归档物理重放 7200699、独立验收 7200700 和指标 7200740 均完成。28 条实际动作序列精确复现原起点和终止，无新策略评分。四次原结果败转胜来自三个背景案例，两次对照没有移动 clean 中首件物体，两次对照已经移动首件物体、但没有完成后续放置目标。`plus_t02_c1_v0_i07` 的四条失败轨迹均未接触摩卡壶，且炉灶已打开。这是有意选取的差异诊断样本，无法估计全部失败的占比。[物理目标与时序](alignment/v160_control_change_replay/milestone_pairs.json) · [逐条独立复算](alignment/v160_control_change_replay/physical_readback_20261120.json)

v159 两组各 512 次实际 clean 更新和恢复均验收。对齐／对照的抓取定位 NLL 为 2.831900／2.832087，22 条验证示范配对差 −0.000187，描述区间 [−0.001222, +0.001034]。两组都略差于共同起点 2.829929，142 窗 clean 动作 MAE 基本一致。预锁门槛按匹配对照的方向判定通过，最新含预留预计 399,539,094,656 B。配对 5k→10k 续训 GPU 7201044、7201045 已提交且排队。短训没有新增闭环成绩。[短训验收](alignment/v159_carried_region_alignment/verified.json) · [示范级复算](alignment/v159_carried_region_alignment/independent_episode_readback_20261120.json) · [实际续训提交](alignment/v159_carried_region_alignment/production/submission.json)

clean 放置阶段跟踪 CPU 7201046 已完成。原始 308/71 示范中，49/9 个示范具有至少一个双点轨迹，仅覆盖四项任务。重放指出的单壶放炉上和奶油奶酪／黄油入篮均未获得可用标签。CPU 7201129 已完成。9 个独立验证示范中，任务中位数放置误差 11.74 像素，加入跟踪对象当前点的位姿模型为 12.75，位姿模型为 14.14。本轮证据不足以扩展此标签的策略训练。无 Plus 输入、无新增共享资产。[按指令核验](alignment/v161_clean_placement_tracks/coverage_by_instruction.json) · [离线误差](alignment/v161_clean_placement_tracks/visual_target_readback.json)

## 2026-11-20 对齐梯度通过实际核验，背景改变的物理重放已提交

将已完成的加权腕部 5k（68/120）与腕部运动对应 10k（69/120）逐案配对。两者共同成功 64、共同失败 47、分别独有 4 和 5；按场景取既有结果的并集为 73/120。背景纹理同时失败 26/40，同场景原生 20k 也均失败，其中 19 条原生轨迹没有将 clean 配对中第一件需移动物体移动至少 2 cm。该物理观察只来自原生 20k 的归档重放。结果支持继续检查抓取过程，而不是把不同实验的成功数相加。[两策略逐案重合](alignment/reports/weighted_5k_vs_correspondence_10k_overlap_20261120_et1435.json) · [原生物理归档对照](alignment/reports/common_background_failure_overlap_readback_20261120_et1435.json)

v159 对照 512 步记录齐全，隔离定位 NLL 2.832087、动作 MAE 0.0120957，参数、AdamW、RNG 和物理动作恢复精确。对齐训练已写实际更新，首个已核验定位标签的视频 LoRA 梯度范数 0.112121，直接梯度限于第一动作读层的当前外部位置。独立 CPU 7200405 待 GPU 终态。容量新扫描 7200625 COMPLETED，含两臂预留预测 399,533,465,216 B，低于 400 GB，未改写原资产。长训条件控制器 7200534 尚等待短训练验收。[两臂程序和证据](alignment/v159_carried_region_alignment/README.md) · [容量新实测](alignment/v159_carried_region_alignment/capacity_forecast_7200625.json)

v160 锁定两族前 40 个已暴露 Plus 中全部三个背景结果改变的场景、一个四组共同失败和三个对应 clean 起点。共 28 条原动作序列均匹配哈希。H100 7200699、独立验收 7200700、物理对照 7200740 已提交。关注第一物体接触／移动和每个目标谓词，预计只产生数值诊断，不计作新增模型分数。[范围和作业](alignment/v160_control_change_replay/README.md)

v145 10k 抓取残差的第一批固定 Plus 7200365 已完成，与同序训练的对照逐案核验 20/20 起点。两者均成功 16/20，背景均 6/8，全部逐案结果相同。后续分片仍按原清单执行。[首片配对](alignment/v145_grasp_residual/development/verified_plus_prefix20_readback.json)

## 2026-11-20 两种新对照前 40 案核验，完成复用容量核查

v143 抓取热图的前 40 条固定 Plus 配对结果为对齐 23/40、对照 22/40，背景 7/12、6/12。总计两胜一负。v119 两个 20k 策略的前 40 条为变化加权 27/40、均匀 28/40；背景 11/12、8/12，但光照 11/16、13/16 和传感器 5/12、7/12 抵消了背景差异。都是按预定次序得到的前 40，正在运行剩余案例。[热图配对](alignment/v143_spatial_grasp_policy/development/verified_plus_prefix40_readback.json) · [20k 腕部配对](alignment/v119_wrist_change/paired_eval/20000/prefix40_readback.json)

v159 初次实测 7200476 将两组 410 MB 加入旧预留后预测 400,178,497,792 B。回查发现 5k 均匀腕部成果完全复用 v117 七个已结束分片，从始至终没有 5k 均匀评测写入，新旧 20k 目录独立。旧公式仍给空槽预留 650,000,000 B。核验全部七份原始回执后只扣该空槽，同快照重算 399,528,497,792 B，实际新扫描 7200625 已提交。原容量脚本和初次扫描均留存，未删除共享文件，后续提交还需当场通过硬上限校验。[初次扫描](alignment/v159_carried_region_alignment/capacity_forecast_7200476.json) · [空预留核验](alignment/v159_carried_region_alignment/capacity_revisions/empty_reuse_reservation_amendment.json)

## 2026-11-20 腕部加权 5k 全量对照及下一阶段实际调度

v119 5k 的 280 条配对开发 rollout 已完整核验。变化加权／均匀腕部 clean 为 19/20、20/20，OOD 为 68/120、66/120，背景为 13/40、11/40。OOD 相对匹配对照有四胜两负，背景三胜一负，净改善集中于任务 5。OOD 配对任务描述区间 [0,+5.0]pp，背景 [0,+15.0]pp，两者均触及零。20k 尚未完成两臂第二批，不把其部分成绩混入 5k 表。[完整 5k 配对](alignment/v119_wrist_change/paired_eval/05000/summary.json)

v146 腕部对应监督的续训在同 141 个 clean 验证窗中，10k→15k 的动作 MAE 由 0.014948 变为 0.025701，动作 FM 由 0.004654 变为 0.012129，辅助边际由 0.05591 上升至 0.31338。按 71 个示范配对的 MAE 劣化区间 [0.00931, 0.01223]。固定 20k 继续按既定进程，15k 辅助读出增益不作为控制增益。[10k/15k 实测对照](alignment/v146_wrist_correspondence_scale/validation_paired_10000_15000.json)

v159 H100 7200404 已严格恢复原生 5k、重现冻结定位结果并写出对照实际优化更新。两臂各 512 步资格仍在运行。CPU 7200476 实测两臂合计 410MB 的 checkpoint／录像预算，条件 CPU 7200534 等待两个验收，代码和评测接线的 CPU 检查均通过；长训及闭环 GPU 尚未提交。[运行状态](alignment/v159_carried_region_alignment/README.md) · [条件链](alignment/v159_carried_region_alignment/followup_submission.json)

## 2026-11-20 原生动作读层定位信号已核验，两组真实训练已提交

v157 H100 7200246 与 CPU 7200247 均 COMPLETED。22 条独立 clean 示范中，位姿网格 NLL 3.06748、加 H17 为 2.82993、加第一实际动作读取层为 2.82993。后者相对位姿的差为 −0.23755，示范配对描述区间 [−0.32910, −0.14340]。相同来源支持定位，但控制提升尚无证据。v158 CPU 7200338 加入非竖直移动，覆盖变为 113 条原 clean 训练及 23 条隔离验证示范，任务 8 仍缺标签，首轮策略保留原已实测 106／22 锁。[冻结读出](alignment/v157_clean_carried_regions/region_verified.json) · [任意方向覆盖](alignment/v158_clean_transport_regions/README.md)

v159 已通过 CPU 测试，锁定原始 clean-only 每组 512 更新，共用原生 5k/AdamW，主动作和视频目标相同。区别仅是定位误差是否反传到第一动作读层的当前外部格点。计划对齐组的 128 次监督覆盖 106 条训练示范；未来帧只提供清洁标签，固定读出从训练集拟合。首次 CPU 锁缺部分示范，已用独立连续基础采样下标修复并重跑。H100 7200404 和 CPU 7200405 已提交，尚无新策略成绩。[匹配训练和修复](alignment/v159_carried_region_alignment/README.md)

抓取热图两组首个固定 Plus 20 案逐案完全相同，均 16/20，其中背景 6/8。抓取残差 10k 修复后 clean 完成 19/20，锁定对照 20/20，唯一差异在 `clean_t02_i08`；继续原定 Plus。（均为已暴露开发案例，不是最终留出。）[抓取热图 OOD 首片](alignment/v143_spatial_grasp_policy/development/verified_plus_prefix20_readback.json) · [抓取残差 clean](alignment/v145_grasp_residual/development/verified_clean_pair_readback.json)

## 2026-11-20 腕部 DINOv2 完整固定开发闭环已验收

v117 末片 H100 7199789 正常结束，逐案重算固定 120 Plus 和两条原生对照。腕部为 66/120，原生 5k 为 65/120，原生 20k 为 68/120。三组 clean 均 20/20。腕部分项光照 34/40、背景 11/40、传感器 21/40；原生 5k 为 32/40、12/40、21/40，原生 20k 为 36/40、11/40、21/40。腕部相对同预算原生六胜五负，按任务配对重采样的描述区间为 −4.17 至 +6.67 个百分点。背景一胜两负。最高完整固定开发成绩仍为 clean 20/20 和 OOD 69/120。[完整逐例对照](alignment/v117_wrist_spatial/closed_loop/verified_plus_prefix120.json) · [按任务配对](alignment/v117_wrist_spatial/closed_loop/full_plus_task_readback.json)

## 2026-11-20 冻结区域读出已提交，修复两条原生评测的锁标识

v157 严格同图配对 CPU 7200107 完成，实际覆盖 18 条训练和 5 条验证示范，未达到 45/10 条预设要求，未提交该对照 GPU。额外锁定每条示范最早通过的真实跟踪区域，106 条训练／22 条隔离验证。无图位姿网格、加 H17、加实际第一动作读层三组冻结读出已提交 H100 7200246 和独立 CPU 7200247，不读取 Plus，不更新策略。[读出详情](alignment/v157_clean_carried_regions/README.md)

v145 在 7198038 完成 10k（此次新增 5,000 clean 更新）。与 v143 detached 逐条核对全部训练窗口相同。142 个隔离验证窗的动作 MAE 0.01212150 对 0.01213377，首四步 0.01184857 对 0.01184011，两项示范级配对区间均跨零。首次 clean 7200115 在执行 0 动作前被命名锁拒绝。真实 CPU 锁测试证明修正别名仍拒绝重复写入，原协议保留，替代 H100 7200213 已 RUNNING。v146 复用同一修补，只替换原 CPU 调度（0 评测作业已提交），原 20k GPU 7197621 未中止，替代 CPU 7200193 正常等待训练完成。[验证配对](alignment/v145_grasp_residual/validation_paired_10000_readback.json) · [v145 修复回执](alignment/v145_grasp_residual/development/lock_repair_7200115.json) · [v146 调度更换](alignment/v146_wrist_correspondence_scale/development/lock_repair_submission.json)

v143 Plus 对照首片 7200010 因两路画面与固定初态不同，在 0 动作时退出。替代 7200118 保持原病例和 checkpoint、已实际运行；对齐组 7200011 正常完成首片，原正常结果保持。[恢复回执](alignment/v143_spatial_grasp_policy/development/recovery_7200010.json)

## 2026-11-20 真实 clean 夹取前景标签检查已运行

v157 使用原版 clean 外部相机视频。用夹取后两端帧和夹爪位姿三角化随动点，留中间帧验证、排除已知手部表面，再稳定追踪到闭爪前 8 帧。首事件 CPU 7199890、独立 7199911、续事件 7199927 已正常完成并逐条复算。共得到 128 个训练事件／106 条训练示范、25 个隔离验证事件／22 条验证示范；训练／验证的标注事件分别 81.25%／80% 集中在任务 4、5、7，任务 8 未覆盖。候选标签没有物体身份，本轮未提交策略训练或增加共享资产。[完整检查与覆盖](alignment/v157_clean_carried_regions/README.md)

抓取热图对齐替代 GPU 7199778 已 COMPLETED。10k 两组 clean 均为 20/20，逐案起点和随机数规则已复核；继续按既定计划评测 Plus。v119 两个 20k Plus 首片均独立验收，变化加权 18/20、均匀 17/20、同案例原生 20k 16/20；变化加权相对均匀唯一改善出现在背景纹理。只覆盖前 20 案。v117 末片 7199789 已经 RUNNING。最高完整开发 OOD 保持 69/120，clean 20/20。[抓取热图 clean 配对](alignment/v143_spatial_grasp_policy/development/verified_clean_pair_readback.json) · [腕部首片配对](alignment/v119_wrist_change/paired_eval/20000/prefix20_readback.json)

## 2026-11-20 腕部一致性 128 步两组已完成，抓取热图对照已完成 clean

v117 的前 100 个 Plus 开发案例已重新验收。腕部 DINOv2 64/100，原生 5k 63/100，原生 20k 66/100，背景纹理分别 11/32、12/32、11/32。第六片 7199789 已提交，当前待节点。旧前缀和固定病例清单保留。[固定 100 案核验](alignment/v117_wrist_spatial/closed_loop/verified_plus_prefix100.json)

v156 H100 7199561 与独立 CPU 7199562 均正常结束，两组各 128 步和恢复验证完成。原生 128 步逐窗动作／视频 loss 与历史完全一致，候选梯度确认到达视频 LoRA。142 个隔离窗的遮蔽速度 MSE 原生 0.001314814、候选 0.001320717（+0.45%），完整动作 MAE 0.01200637、0.01200757，71 示范配对区间跨零。未达到离线准入门槛，未提交 5k 续训或闭环。不改原 32-token 的训练暂停状态，也不记录新 OOD 成绩。[实际核验与配对](alignment/v156_wrist_message_consistency/README.md)

v143 固定 10k 的抓取热图对照 `detached` clean 20/20 已通过独立文件核验。与旧原生 10k 的 20 个 clean 案例初始 RGB、物理状态、动作种子和评测协议一致，两者逐案全部成功。对齐组 7199457 的初始物理状态通过，但两路相机哈希与锁定画面不同。在 0 动作、0 有效样本时退出。恢复控制器 7199769 已核验并保存失败原件，替代 GPU 7199778 正在通过同一画面守卫的节点重跑相同 checkpoint、相同案例。[抓取热图对照 clean](alignment/v143_spatial_grasp_policy/development/detached/verified_shard0.json) · [对应恢复回执](alignment/v143_spatial_grasp_policy/development/recovery_7199457.json)

v119 20k 均匀腕部和变化加权的 clean 均已完成且独立验收，各 20/20，20 案物理起点和种子逐条匹配。均匀腕部 Plus 首片 7199582 同样在 0 动作的画面守卫退出，原控制器已提交备用 7199755，正运行。变化加权 Plus 首片 7199756 等待调度。现有最高已完成 OOD 开发成绩仍为 69/120。[加权 clean 核验](alignment/v119_wrist_change/paired_eval/20000/change_weighted_wrist/verified_shard0.json) · [原控制器状态](alignment/v119_wrist_change/paired_eval/dispatch.json)

## 2026-11-20 腕部特征一致性已启动，腕部 DINOv2 前 80 个 Plus 案例已核实

v155 同像素负样本的几何复测已有独立结论。H100 7199411 与 CPU 7199412 均 COMPLETED。两个分支各 128 次更新，恢复校验通过。461 个隔离点上，对照→候选的损失为 4.819706→4.818790，平均名次 51.46→51.59，Top-1 112→111，前四动作 MAE 0.011780→0.011800。更低的损失未转化为更好的匹配排名，本候选未通过原定资格条件，暂无该方法的闭环结果。[独立复核](alignment/v155_wrist_same_pixel_negative/verified.json)

v156 H100 7199561 正在运行，独立 CPU 7199562 等待成功结束。两组从同一个原生 5k 和 AdamW 状态出发，固定同序各 128 次更新。候选在训练的第二条动作路径把当前腕部 28/196 个读取位置替换为同视角均值，固定动作噪声和时间，对齐完整路径的动作速度。CPU 已复核位置、RNG、直接梯度和原生外部／未来输入保留。训练读入原始 clean 示范，仍用原生 784 和原动作头。本资格作业未提交新闭环或长训，未建立新共享资产。[试验说明和提交回执](alignment/v156_wrist_message_consistency/README.md)

v117 固定前 80 个 Plus 开发案例已逐案复核。腕部 DINOv2 48/80、原生 5k 47/80、原生 20k 50/80，背景分别 9/28、10/28、9/28。相对原生 5k 有六胜五负。第五片 7199451 运行中。v143 两个 10k 训练 GPU 均已 COMPLETED，已进入原固定开发闭环，当前对照首片 7199456 运行，对齐首片 7199457 等待调度。总体最佳完整开发结果仍为 clean 20/20 与 OOD 69/120。[80 案核对](alignment/v117_wrist_spatial/closed_loop/verified_plus_prefix80.json) · [v143 调度](alignment/v143_spatial_grasp_policy/development/dispatch.json)

v119 同训练步数的腕部均匀／变化加权对照继续执行。20k 均匀腕部的 clean GPU 7199415 已完成，固定 20 案逐条复算为 20/20，与原生 20k 全部同案成功。变化加权 20k 的 clean GPU 7199416 已运行。该对照暂时没有 20k OOD 汇总。[均匀腕部 20k clean 原始验收](alignment/v119_wrist_change/paired_eval/20000/uniform_wrist/verified_shard0.json)

## 2026-11-20 几何短训完成与同像素负样本复测

v154 H100 7199116／独立 CPU 7199117 完成。两臂各 128 次更新与恢复检查通过，461 个持出点 loss 4.814682→4.813929，但排名 51.46→51.65（更低较好），Top-1 112→111，首四步动作 MAE 0.011780→0.011840。被检梯度直达当前腕部和 video LoRA。短训未过原门槛，长训 CPU 7199356／评测控制器 7199357 实际正常结束但未提交新 GPU 或闭环，保留同序数据供后续。[资格结果](alignment/v154_wrist_metric_correspondence/verified.json) · [真实准入结果](alignment/v154_wrist_metric_correspondence/production/admission_status.json)

原规则在 314/461 持出点上屏蔽了历史帧与当前查询同像素的错误候选，两组排名方向都偏弱，此诊断不支持把全部退化归因于掩码。v155 仅保留这个负样本，CPU 实测改旧候选时原损失完全相同、新损失有改变；当前腕部梯度和旧帧 detach 仍验证。GPU 7199411 已运行，CPU 7199412 待独立验收，旧结果保留。[掩码逐组核查](alignment/v155_wrist_same_pixel_negative/mask_audit.json) · [复测设计](alignment/v155_wrist_same_pixel_negative/README.md)

v143 已复核累计 10k 的两个隔离验证文件。对照／对齐的 124 个位置误差 0.56228／0.56108 token；142 个完整动作 MAE 0.0121338／0.0121446，71 示范区间跨零。已掌握该固定验证终点，闭环仍等待匹配模型恢复通过。[配对实值](alignment/v143_spatial_grasp_policy/validation_paired_10000_readback.json)

## 2026-11-20 同序几何训练准备与固定 Plus 前 60

v154 CPU 7199225 正常结束。原生对照历史 5k→10k 的 5,000 条窗口和动作日志逐步核实；1,250 个预锁的可监督位置实际获得 840 个几何更新标签、216 个 clean 示范和十个任务、831 个不同窗口、7,219 个点对。长训会先无对齐复现历史前 64 次的动作/视频损失，再回到共同 5k，按原 5,000 次序更新。短训 H100 7199116 两组 128 条更新已写入，剩最后验证与恢复。长训准入 CPU 7199356 和直接评测控制器 7199357 已提交并依赖独立短训结果，没有长训 GPU 提交。[实际几何标签](alignment/v154_wrist_metric_correspondence/native_schedule_geometry.json) · [条件执行链](alignment/v154_wrist_metric_correspondence/production_chain_submission.json)

v154 20 个已存在的录像实测压缩保留每一帧与 20 fps；仅存储尺寸为 384×192，原模型视觉输入不缩小。新 140 段带冗余的预计占用约 79.9 MB，最新完整容量扫描加有效预留为 399,985,266,112 B，包括候选 205 MB；不删原有文件，长训启动与保存时仍实际重核。 [实测录像体积](alignment/v154_wrist_metric_correspondence/video_size_evidence.json) · [共享盘实证](alignment/v154_wrist_metric_correspondence/storage_forecast.json)

v117 固定前 60 个 Plus 已验收。腕部 DINOv2 和原生 5k 均为 38/60，背景均为 9/20，原生 20k 为 36/60（背景 7/20）。腕部相对 5k 两胜两负，clean 各 20/20。第四片仍按原固定清单运行。[独立前缀核查](alignment/v117_wrist_spatial/closed_loop/verified_plus_prefix60.json)

## 2026-11-20 已验收的 clean 几何与实际匹配训练

v153 CPU 7198980 与 7198991 完成。训练／隔离验证共留 5,443／1,113 个带中间帧独立验证的腕部跟踪点，乱序中点对照 0。能投影到两相机视野为 5,341／1,087。独立同步纹理只能在固定训练小样本确认 8 点、完整验证确认 9 点，靠近夹爪的确认数为 0，因此没有把外部投影直接当成跨相机真值。[双相机几何](alignment/v153_clean_stereo_tracks/screen.json) · [同步图像核查](alignment/v153_clean_stereo_tracks/external_check.json)

v154 改对齐同一腕部历史与当前槽。训练／验证过滤后有 2,283／461 对跨像素点，275／62 独立示范，各覆盖十个任务。原生 matched 和几何对齐从同一原生 5k 参数、AdamW 和样本次序运行各 128 步，只有对齐臂让损失直达当前腕部 H17 和共享 LoRA。H100 7199116 已实际运行，独立 CPU 7199117 等待；无此方法的闭环分数。[预锁数据及实际作业](alignment/v154_wrist_metric_correspondence/README.md)

v117 前 40 条 Plus 已验收。腕部 DINOv2 27/40、同预算原生 5k 27/40、原生 20k 25/40；背景分别 8/12、8/12、6/12。相对原生 5k 两胜两负。clean 为 20/20。第三片 7199026 正运行。[逐例配对](alignment/v117_wrist_spatial/closed_loop/verified_plus_prefix40.json)

v145 同累计 7.5k 配对验证，残差 0.0121214 对原生匹配 0.0121312，142 个相同窗口均值差 −0.00000979，71 示范区间跨零；首四步略高，区间也跨零，仍待固定 10k 闭环。[7.5k 配对](alignment/v145_grasp_residual/validation_paired_07500_readback.json)

## 2026-11-20 连续定位与两条最佳策略重合

v152 已用 12 条新隔离 clean 示范、12 个清楚可识别的末端目标验收。任务阶段先验／单帧 DINO／连续跟踪误差为 9.86／12.83／23.30 px，一格内 11／10／10。一个黑书轨迹漂移 141.83 px；往返检查能发现它，也拒绝了一个实际位置接近的案例，往返通过子集仍弱于阶段先验。三张看不清汤罐的画面未评分。该跟踪未纳入训练。GPU 7198853 实占 138 秒，CPU 7198854 独立复核。[连续跟踪验收](alignment/v152_clean_temporal_localization/verified.json)

将两个均为 69/120 的历史策略逐案配对。两者共同成功 62，分别独有 7 个，共同失败 44。即便有事后成绩选择，也只有 76/120，背景 13/40 且 27 个背景两者均失败。该计算不意味着组合策略有此成绩，不以这两个方案的混合作为主要背景路线。[历史重合](alignment/reports/two_best_native_policy_overlap_20261120_et1251.json)

v153 双相机几何已进入实测。用 clean 腕部 −8／−4／当前帧和原始本体位姿，由首末两帧三角化，用留出的中间帧验证，再投影到同步外部图像。已知点三角化与错误中帧对应拒绝测试通过。CPU 7198980 已实际运行。额外 CPU 7198991 等待几何实测后，在原始同步 RGB 中独立核对同一个纹理点，几何入画不算外部可见真值。无策略更新、无 OOD 数据。v146 已累计 12,300 步，v145 已累计 7,100 步。[几何实验与调度](alignment/v153_clean_stereo_tracks/README.md)

## 2026-11-20 原图物体模板和腕部继续训练

v151 已完成 32 张真实 clean 外部观察、四任务、五类物体的固定示范分割。Codex 肉眼标出可确认的约略框，两条隔离验证未确认，剩余 18 个位置。首次 CPU 冻结发现同一 episode 有两个手抄帧号错误，在任何 GPU 提交前按原图修正编号。冻结 DINOv2 与先验在同一验证范围平均中心误差 13.85／10.22 px，一格内 15／16，纯 RGB 模板 0/18。移动黑书的两个先验失配点，DINO 从约 44.5／41.9 px 改到 9.4／13.9 px；与此同时漏掉两个 alphabet soup 和一只碗。未通过预锁的通用验收，暂停该批伪标签扩展。仅 AI 探索性框、未有人类审核、0 策略更新／0 Plus 新 rollout。[定位完整核对](alignment/v151_clean_object_templates/verified.json)

原生接口 v146 clean 腕部动作对应续训累积 12,000 步；v145 共享同序残差 6,600 步；v143 两臂仍继续到固定终点。v117 第二个 Plus 分片 7198525 仍活跃，用原 renderer 处理历史最慢的 glass/noise_48，无新增已验收分片。低 clean 旧 32-token 与独立动作头均未续训。[续训](alignment/v146_wrist_correspondence_scale/training/GPU_7197621/progress.json) · [残差](alignment/v145_grasp_residual/production/GPU_7198038/progress.json) · [DINOv2 闭环调度](alignment/v117_wrist_spatial/closed_loop/dispatch_progress.json)

## 2026-11-20 完整 waypoint 对照、背景回放与原示范验证

v137 全部 140 个病例验收完成。waypoint 与原生 10k 的 clean 均 20/20；固定 Plus 为 67/120 对 62/120，9 胜 4 负。光照 34/40 对 32/40，传感器噪声 22/40 对 18/40，背景 11/40 对 12/40。扩充到 23 个保持原生接口的已完成策略、3,220 条实测轨迹，最高仍 69/120、clean 20/20；背景事后逐例上界仍仅 16/40。[完整配对](alignment/v137_event_waypoint/development/verified_paired_10k_clean20_plus120.json) · [扩充开发矩阵](alignment/reports/fixed_development_completed_matrix_20261120_et1236_waypoint.json)

v149 60 条旧动作的物理回放全部验收。29 个背景失败中，20 个从未达成任何新子目标，22 个缺少至少一个 clean 中实际采样到的目标接触，24 个至少一个 clean 搬动物在 Plus 中连 2 cm 都没移动。21 个未移动 clean 中首先处理的物体，其中 5 个按此前命令门槛已及时闭爪。9 个至少达到一个新子目标，3 个移动首物但漏掉后续物体。这些计数有重叠；证据优先支持加强原始图像里的目标定位和交互监督，仍保留放置后关抽屉等真实失败。[完整回放](alignment/v149_background_contact_replay/verified.json) · [第一／后续目标物](alignment/v149_background_contact_replay/first_and_later_movable_subjects.json)

v150 仅范围读取官方 clean 原始 HDF5。抽屉任务 28 train＋7 隔离 validation 全部能唯一对应完整动作序列，但无一原始末端轨迹通过固定位置检查。按公开版本从对应原始初值、十步暖机和准确过滤命令复现 5 条，加速后的重建均完成任务，原始观察对应验收 **0/5**，最大末端偏移 2.21 至 27.14 mm 且相机采样误差超门槛。没有写入训练标签，也没有把重建当作新评分或调低门槛。[动作链接](alignment/v150_clean_demo_physics/drawer_link_audit.json) · [重建验收](alignment/v150_clean_demo_physics/reconstruction_verified.json)

v117 腕部 DINOv2 的固定 5k 快照前 20 条 Plus 已逐条验收，17/20，对同预算原生 5k 18/20、另一个原生 20k 16/20。三个方法同 8 光照皆成功、同 4 噪声皆 2 成功；背景为 7、8、6。它已完成 clean 20/20，剩余 Plus 依照固定计划。[真实 Plus 首片](alignment/v117_wrist_spatial/closed_loop/verified_plus_prefix20.json)

## 2026-11-20 背景实际接触与任务阶段回放

夹取 waypoint 的 Plus 前 100 个案例与原生公平配对为 64/100 对 60/100，clean 各 20/20。光照 32/36 对 31/36，背景 11/32 对 12/32，传感器噪声 21/32 对 17/32。最后一片 7198216 已运行，完整分母仍为 120。[前 100 配对验收](alignment/v137_event_waypoint/development/verified_paired_10k_clean20_plus100.json)

v149 固定重放原生 20k 的 20 clean 与全部 40 背景旧轨迹，逐控制步记录左右指接触、目标物实际位移和原任务谓词。首次 smoke 7198297 复现任务 0 的两条轨迹，任务 3 在首个记录动作前因抽屉谓词用区域名失败。修正父夹具映射后，原三案同起点、动作哈希、成绩和终止全部复现，H100 7198384 和 CPU 7198385 均已完成。任务 3 背景失败实际在第 88 步双侧接触黑碗、抬高约 14.8 cm、第 157 步放入抽屉，抽屉关闭谓词始终未达成。只是一例，另外 57 条固定历史回放 7198386/7198387 已运行。0 新政策 rollout、0 训练更新、0 新共享资产，未读留出集。[重放设计与修复](alignment/v149_background_contact_replay/README.md) · [独立验收](alignment/v149_background_contact_replay/smoke_verified.json)

v117 clean 已经独立核对 20/20，部署的确为完整训练后按 clean 验证选中的 5k 快照。其 Plus 第一片 7198381 已运行，仍无可报告的 Plus 成绩。[完整 clean 核验](alignment/v117_wrist_spatial/closed_loop/clean_results/summary.json)

v145 独立 clean 残差全量训练已产出累计 5,300 步记录，v146 腕部动作对应续训已到 11,100，均持续运行。旧 32-token 和独立动作头未续步。[残差步数](alignment/v145_grasp_residual/production/GPU_7198038/progress.json) · [动作对应续训](alignment/v146_wrist_correspondence_scale/training/GPU_7197621/progress.json)

## 2026-11-20 当前腕部结构检验与累计 20k 结果核对

夹取 waypoint 固定前 80 个 Plus 已通过配对验收，48/80 对原生 44/80，clean 各 20/20。与动作对应策略在完全相同前缀为 49/80 对 48/80，两法在 24 个传感器案例上的成败逐例相同，四个共同救回案例集中于任务 2 和 5。28 个背景案例中原生 10、动作对应 10、waypoint 9，16 个三者都失败。该重合说明前缀的传感器收益未体现路线互补，不支持直接汇合两个损失。剩余固定分片仍在跑。[前 80 配对验收](alignment/v137_event_waypoint/development/verified_paired_10k_clean20_plus80.json) · [逐例重合](alignment/reports/waypoint_correspondence_overlap_first80_20261120.json)

H17 当前整片腕部空间排列冻结探针已完成，H100 7198084 实占 230 秒，CPU 7198085 独立验收。原始 clean 5k 的 141 个验证三元组中，当前空间关系正确 87，直接比较当前视觉特征正确 100，既有当前－未来差分正确 105。主比较的逐任务平均差为 −13.57 个百分点，描述区间 [−21.55, −5.18]。63 个训练前缀三元组也为 40 对 48。保留探针结果，不扩大此次空间关系损失，现有 clean 腕部动作对应续训保持固定。0 新策略更新、0 新 Plus rollout。计划初版在提交前归档，仅加强实际 action H17 与逐样本校验，两版病例及 checkpoint 相同。[固定实现](alignment/v148_current_wrist_structure/README.md) · [独立验收](alignment/v148_current_wrist_structure/verified.json)

v145 clean 残差续训准入 7197966 已正常完成，共享实测加有效预留 399,933,361,344 B；H100 7198038 已实际获节点。固定 v117 当前＋未来腕部教师方案 H100 7194061 实得累计 20k，CPU 7194062 验收通过。其预先固定的 clean 验证挑选器选中同一次训练的 5k 快照，已生成的 20k checkpoint 保留，两者不混报；按原协议的 clean 首片 7198148 已获 H100，当前没有 v117 的新成绩。[残差续训回执](alignment/v145_grasp_residual/production/submission.json) · [v117 训练终点与选中快照](alignment/v117_wrist_spatial/RUN_7194061/completed.json)

v143 腕部热图已读回相同累计 7,500 步的隔离 clean 验证。124 个目标位置误差 0.68395→0.68300 token，示范配对均值区间 [−0.00166, −0.00014]；142 个动作窗误差 0.0121312→0.0121261，示范配对区间跨零。定位有微小改善，动作收益未确认，继续原锁定 10k 与同案评测。[逐示范配对与输入哈希](alignment/v143_spatial_grasp_policy/validation_paired_07500_readback.json)

## 2026-11-20 腕部定位通过与动作保护完整配对

v147 H100 7197802／独立 CPU 7197803 全部完成，40 个背景起点原生与扰动首段动作均能按旧哈希复现。在同状态特权诊断，首四步平移误差中位数由 0.06878 降到整片当前腕部换回后的 0.02123，整片未来腕部换回为 0.05224。当前等面积 25 token 近／远区为 0.05789／0.05917，任务配对差区间跨零。当前腕部去掉近区后换回剩余 171 token 仍为 0.02798。证据支持重点关注当前腕部的分布式表示，不支持只训练固定夹爪小区能处理背景；仍是首动作诊断，零训练、零新闭环。[独立张量干预](alignment/v147_wrist_memory_regions/verified.json)

v145 残差两组各 128 步已独立验收。首四动作、完整动作和位置误差变化均微小，位置 0.63195→0.63173，完整动作 0.0120767→0.0120686。梯度只直达当前腕部槽并经共享 video LoRA，detach 的 128 条原损失逐步复现 v143。已按原规则准备扩大到 5k 新 clean 更新，公平复用 v143 的同序、同初始模型、同 AdamW 的 detach 对照。首次 CPU 7197940 读错归档前的回执文件名，零 GPU 提交；现读已成功的 7197494 收据，原失败/取消作业保留。替换准入 7197966、直接评测协调 7197967 已提交。[资格实测](alignment/v145_grasp_residual/verified.json) · [后续准入回执](alignment/v145_grasp_residual/production_submission.json)

夹取 waypoint 前 60 个同案 Plus 已验收，为 36/60 对原生 35/60，背景 8/20 对 9/20，clean 各 20/20。全五个背景成败翻转的固定帧与完整动作命令已实际读取。失败例包括夹取命令未持续、第二次转移未完成、开炉后壶未运走；两例改善在关抽屉阶段可见，首次持续闭爪时刻几乎相同。属于五个案例的阶段描述，不能用来估计总体失败类型。[同案 60 案](alignment/v137_event_waypoint/development/verified_paired_10k_clean20_plus60.json) · [原录像的固定帧审阅](alignment/v137_event_waypoint/development/background_flips_first60/review.md)

v147 新冻结诊断已实际启动。用 40 个已暴露、同物理起点背景配对，在动作真正读到的各视频层分当前／未来、全相机、离夹爪最近／最远等量 25 token 置换。用匹配 clean 仅作诊断参照，政策不训练、无新模拟回放。CPU 7197801 完成空间、时间、相机和等面积测试，H100 7197802 正运行，独立 CPU 7197803 待依赖。主要指标是实际首四步平移命令误差。[诊断与实际调度](alignment/v147_wrist_memory_regions/README.md)

H100 7197621 已从 v129 的 10k checkpoint 严格恢复原参数、AdamW 与 RNG，原 141 个独立验证窗的完整字典精确复现，实际续步已写入。首条匹配更新直接梯度到当前／未来腕部 0.0001365／0.0000883，到 video LoRA 0.81579，外部直接梯度为零，伙伴特征已 detach。20k 续训继续，后续直接 Plus 尚无新增结果。[真恢复回执](alignment/v146_wrist_correspondence_scale/training/GPU_7197621/initial_restore.json)

v145 冻结定位已通过。固定 1,077 个原始训练标签、124 个隔离 clean 事件／71 个示范。位姿／局部腕部／宽腕部平均误差为 0.839／0.637／0.621 token，中位数为 0.733／0.526／0.548。局部相对位姿 61/71 示例降低，按示范配对区间 [−0.256,−0.152]；局部对宽腕部 [−0.028,+0.052]。同一已运行 H100 7197493 进入后续短配对环节，冻结读出不作为 OOD 控制证据。[逐事件复算](alignment/v145_grasp_residual/frozen_readback.json)

v143 训练两组首个 1,000 次已按实际同序 clean 样本配对，覆盖 299 个训练示范、250 次定位监督。对照／对齐训练动作 FM 0.006317／0.006332，热图 KL 1.50432／1.50342，视频项几乎一致。各分段保留，这是训练侧读数，固定独立验证将在 7.5k/10k。[配对训练前缀](alignment/v143_spatial_grasp_policy/training_prefix_01000.json)

v146 已接通实际 10k→20k 原样续训及直接闭环。CPU 7197587 已重核历史原生 20k 的 140 条实际动作、相机/物理起点、初值与随机规则，clean 20/20、Plus 68/120。它也验证已经终结的旧 v129 固定追加额度为 1,100,000,000B、已占用资产仍由完整扫描计入。训练准入 CPU 7197588 已实际运行，复用旧 10k 及 optimizer/RNG，保持配对目标和权重；验证及 checkpoint 固定 15k／20k。评测 CPU 7197612 已提交，会在终点实际验收后跑原 20 clean＋120 Plus，同时报告对原生 20k 及本方法旧 10k 的两个配对。当前训练/评测 GPU 以实际回执为准。[训练链](alignment/v146_wrist_correspondence_scale/start_chain.json) · [原生对照](alignment/v146_wrist_correspondence_scale/native_control_verified.json) · [评测调度](alignment/v146_wrist_correspondence_scale/development_submission.json)

实际准入 7197588 已 COMPLETED0:0，项目实测加全部有效预留 399,352,887,040B。旧 v129 的固定补充预留只在确认全部终结后退休，实际已占用和在跑 v143 预算均计入，未删文件。H100 7197621 已 RUNNING，正在准备基座和严格恢复 10k；暂未记录 20k 路线的新更新。CPU 7197612 已 RUNNING 等待训练。[实际续训提交与计划](alignment/v146_wrist_correspondence_scale/training/submission.json) · [实际容量回执](alignment/v146_wrist_correspondence_scale/training/capacity.json)

夹取 waypoint 的第二个 Plus 分片 7197322 完成、前 40 个配对已验收。候选 24/40 对原生 25/40，背景纹理 6/12 对 9/12，传感器 5/12 对 4/12，光照 13/16 对 12/16；clean 各 20/20。剩余仍固定。[前 40 个验收](alignment/v137_event_waypoint/development/verified_paired_10k_clean20_plus40.json)

腕部动作对应、同预算原生及图像运动全部 140 案已验收。clean 均 20/20，Plus 分别 69/120、62/120、58/120。腕部 10 胜 3 负，整体 +5.83 个百分点，任务描述性区间约 [0,+11.67]。噪声 23/40 对 18/40、背景 12/40 持平。图像运动背景 8/40。仅改变未来噪声固定 120 案完成，65/120 对 65/120，9 胜 9 负。尚未到接近 clean 的水平。扩展后的同案矩阵收录 22 策略、3,080 条实际闭环，最高 69/120；历史事后逐例上界 81/120，背景仍仅 16/40。[完整腕部配对](alignment/v129_motion_correspondence/development/verified_paired_10k_clean20_plus120.json) · [完整开发矩阵](alignment/reports/fixed_development_completed_matrix_20261120_et1133_alternatives.json)

v144 冻结分类 GPU 7197255／CPU 7197256 完成。位姿、视觉、合用逐图正确数 56/94、57/94、53/94，全对配对 10、17、16；合用概率损失略低但正确率变差。探索性同对分配 CPU 7197362 位姿 41/47、合用 36/47，1 改善 6 退化。保留混合结果，不扩大这项分类损失。v145 改为预测位姿未解释的腕部空间残差，并共用 v143 的采样。1077 个训练目标以示范折外拟合，124 验证仅用训练拟合。第一次 7197471 的 JSON 数值键哈希不一致已最小复现并保留，原 GPU 零分配取消。更正后 7197491／7197492 验收通过，H100 7197493 和独立 CPU 7197494 已提交。[v144 证据](alignment/v144_grasp_choice/verified.json) · [v145 训练资格](alignment/v145_grasp_residual/README.md)

基于完整开发集的腕部对应小幅信号，已实际启动 v146 clean 数据 CPU 7197508，使原配对规则覆盖从 10k 到 20k 的后 10,000 采样。保留相同数据划分、旧 10k 权重／AdamW，并拟复用已有同案原生 20k 对照。仅数据处理已提交，续训 GPU 和新闭环未提交，独立正式留出不动。[执行入口](alignment/v146_wrist_correspondence_scale/README.md)

v146 CPU 7197508 正常结束（22 秒）。后 10,000 次有 9,744 次获得原规则配对，覆盖 308 个训练示范和十任务。其余 256 次对齐目标缺失，仍可使用原动作／视频目标。隔离验证 141 个旧匹配逐条复现，原生对照实际部署 `checkpoint_step=20000`。尚未提交 v146 主训练 GPU。v145 两版 1,201 个目标行和数值指标逐字节解析后完全一致，修复仅影响 JSON 哈希；GPU 7197493 已实际运行，无策略更新实测。[真实后续数据](alignment/v146_wrist_correspondence_scale/continued_correspondences.json)

新 clean 腕部候选位置配对 v144 已实际落地。CPU 7197229 在不同原始示范中匹配同任务、近位姿但真实夹点相差 0.75–2.50 个 token 的案例。覆盖 244 对训练、295 示范，以及独立 47 对验证、60 示范，两侧都覆盖十任务。只用位姿／任务／历史的现有参照原始排序为 56/94。两张图复用同两个候选位置，正确侧互换。冻结原生腕部视觉读出 H100 7197255 已提交，独立 CPU 7197256 依赖它；0 策略更新、0 新闭环，不读取 Plus。[方法和回执](alignment/v144_grasp_choice/README.md)

CPU 7197272 正常完成 13 秒。在同一 47 个独立 clean 配对上，仅离线向线性动作差回归揭示实际未来夹点差，首四步平移 MAE 0.10081→0.09009（35/47 改善），全八步连续动作 MAE 0.06384→0.05894。该标签与控制有额外关联，视觉读出 7197255 已在运行，真实未来标签从未作为策略输入，仍无 v144 控制结果。[动作关联核验](alignment/v144_grasp_choice/clean_action_signal.json)

热图完整训练对照 7197137 与对齐 7197138 都已通过同权重前 128 次资格重放的逐步精确校验。11:25:45 ET 已读取真实 153／284 次新更新，累积 5153／5284。保留已锁定 7.5k／10k 两点，无新热图闭环成绩。[主训练回执](alignment/v143_spatial_grasp_policy/production/submission.json)

夹取 waypoint 第一批 20 个 Plus 已完成并用同为 10k 的原生对照逐条核验。候选 16/20、原生 18/20，两个反向案例均为背景纹理，背景 6/8 对 8/8。clean 均 20/20。剩余固定 Plus 仍沿用原协议。[第一批 Plus 同案证据](alignment/v137_event_waypoint/development/verified_paired_10k_clean20_plus20.json)

热图资格 GPU 7196720、独立 CPU 7196741 已完成。两组各 128 次更新、32 个位置标签，恢复均通过。对照辅助梯度到 video LoRA 为 0，对齐组为 0.016674，直连 H17 梯度只在当前腕部位置。固定 142 窗 clean 动作 MAE 初始／对照／对齐为 0.01202475／0.01207671／0.01206592，辅助 KL 为 3.04075／2.61512／2.61491，满足原资格规则。同一 124 个位置验证事件额外复算发现两组平均定位误差仍为 3.904／3.904 个 token，任务与时距的无图像参照为 0.903，逐窗两组均未胜过该参照。该短测支持梯度接线与动作稳定，定位监督仍弱，完整 5k 的控制与目标仍需实测。[独立资格](alignment/v143_spatial_grasp_policy/verified_qualification.json) · [无图像参照](alignment/v143_spatial_grasp_policy/qualification_spatial_prior_comparison.json)

共享容量第一次复测 7196892 含预留估算 400,356,265,600B，超 400 GB。已把 v123 完结后的未用额度作为可退休项，只有两组训练、完整评分及全部 Slurm 回执复核通过方能计入。旧文件、额度上限及 v143 训练和评测设置保留。原源码和版本差异已保存，独立复测 7197006 与实际准入 7196874 已运行。[容量账本审计](alignment/v143_spatial_grasp_policy/storage_accounting_amendment.json)

独立 CPU 7197006 已完成。核对 v123 两个终点训练、14 个评测分片与终态协调作业。在现有实际使用量之上只释放 834,006,912B 未用额度，含 v143 两臂完整产物的最新预测为 399,583,071,488B。没有移除资产，400GB 上限维持，实际准入仍会重测。[实际容量复测](alignment/v143_spatial_grasp_policy/forecast_7197006.json)

实际准入 7196874 完成，最终项目实测加预留 399,599,730,944B。对照 H100 7197137 和对齐 H100 7197138 均已运行，当前基座准备，无可报告的完整训练步数。每臂从同一原生 5k 完成 5,000 个新更新，固定 7.5k／10k 保存，评测 CPU 7196875 随实测训练继续。[主训练回执](alignment/v143_spatial_grasp_policy/production/submission.json) · [最终准入容量](alignment/v143_spatial_grasp_policy/production/capacity.json)

累计 10k 的原生、腕部动作对应、图像运动三组已有共同前 100 个 Plus 案全部验收，clean 均 20/20。Plus 依次为 60/100、65/100、57/100，背景纹理为 12/32、12/32、8/32。腕部对应 8 胜 3 负，四个传感器改善中三例来自任务 05、另一例任务 02，无传感器反向变化。最后 20 个 Plus 仍待实际评分，所见增益集中于已暴露开发集中的少数任务。[腕部前 100 案](alignment/v129_motion_correspondence/development/verified_paired_10k_clean20_plus100.json) · [图像运动前 100 案](alignment/v133_new_visual_motion/development/verified_paired_10k_clean20_plus100.json)

夹取 waypoint 与同 10k 原生核对固定 clean 均为 20/20，所有实际动作数组不同，完成步数中位数 245 对 244。评测 7196922 COMPLETED 并独立核对，首个直接 Plus 分片 7197122 已提交。[clean 真配对](alignment/v137_event_waypoint/development/verified_paired_clean20_20261120.json)

夹取 waypoint 对齐 7194655 已正常完成，累积 10k，从同一个 clean 原生 5k 新做 5,000 次更新，覆盖 308 个原始 clean 示范、4,880 个不同窗口，其中 2,980 次使用 waypoint 监督。独立回读日志与 7.5k、10k checkpoint 哈希通过，原作业实测恢复精确。隔离验证 waypoint 残差端点误差 0.10678→0.08545，动作 MAE 0.01201→0.01220。固定 10k 的 clean 开发首片 7196922 已获 H100，Plus 结果待后续固定分片。[完整训练回执](alignment/v137_event_waypoint/production/GPU_7194655/completed.json)

后续热图对照臂 7196720 已记录真实 128 次更新，32 个位置目标，辅助对 video LoRA 的梯度为 0。对齐臂、独立 clean 验证和恢复仍在当前资格作业。完整 5k 训练和直接双组评测代码已通过 CPU 导入和配置隔离。准入 CPU 7196874 依赖资格验收 7196741，闭环协调 CPU 7196875 再依赖准入，另有共享容量复测 7196892。尚无完整训练 GPU 或新评测 GPU 提交。[实际执行链](alignment/v143_spatial_grasp_policy/production_chain_submission.json)

同为累计 10k 的腕部动作对应和图像运动对齐，各独立核对前 80 个 Plus。腕部 49/80 对原生 44/80，8 胜 3 负，其中噪声 15/24 对 11/24，背景各 10/28。图像运动 41/80，背景 6/28，三者 clean 20/20。仅改变未来噪声的推理法验收前 100 个 Plus，62/100 对原生 63/100，clean 20/20，背景 11/32 对 12/32。剩余沿用原锁定案例。[腕部 80 案](alignment/v129_motion_correspondence/development/verified_paired_10k_clean20_plus80.json) · [图像运动 80 案](alignment/v133_new_visual_motion/development/verified_paired_10k_clean20_plus80.json) · [未来噪声 100 案](alignment/v135_video_noise_factorization/development/verified_prefix_clean20_plus100_20261120.json)

冻结定位 H100 7196350 与独立 CPU 7196497 正常结束。124 个隔离事件、71 个示范的平均位置误差分别为仅本体 0.703、宽腕部 0.528、局部腕部 0.497 个 token。局部比仅本体改善 94/124 窗和 58/71 示范，配对平均差 −0.200，描述性区间 [−0.260, −0.140]。局部与宽腕部的描述性区间跨零。CPU 7196491 复核已评估的 −8 帧机械手遮挡，训练 532/538、验证 123/124 与渲染判定相符。−4/−8/−12 三个时距有 1,077 个不被机械手阻挡的原始训练窗口，覆盖 283 个示范，环境物体遮挡未知。普通 5,000 步后续采样仅命中 302 次合格视锥窗口。[冻结定位](alignment/v142_projected_grasp/verified_wrist_readout.json) · [机械手遮挡](alignment/v142_projected_grasp/hand_visibility_coverage.json) · [采样覆盖](alignment/v142_projected_grasp/grasp_window_coverage.json)

动作保护及匹配的仅范数限幅对照全部 120 个 Plus 验收。动作保护 67/120、限幅 62/120、历史原生 5k 65/120。对匹配限幅 10 胜 5 负，+4.17 个百分点，描述性区间 [−0.83,+11.67]。背景各 14/40、12/40、12/40，clean 各 20/20、19/20、20/20。相同 140 个案例共 18 个已完成原生接口策略、2,520 条真实记录通过起点配对。最高 69/120，背景 24/40 在这 18 个策略中共同失败。全部结论限于已暴露开发子集。[动作保护配对](alignment/v123_action_protected_alignment/development/paired_full_same10k.json) · [完整开发矩阵](alignment/reports/fixed_development_completed_matrix_20261120_et1045_action_protection.json)

两条固定同 10k 配对已复核 60 个 Plus。腕部动作对应 37/60，图像运动 33/60，共用原生基线 35/60。背景各 9/20、6/20、9/20，三者 clean 均 20/20。剩余按原锁定协议，不能把前缀当作完整开发结果。[腕部对应](alignment/v129_motion_correspondence/development/verified_paired_10k_clean20_plus60.json) · [图像运动](alignment/v133_new_visual_motion/development/verified_paired_10k_clean20_plus60.json)

v143 clean 腕部夹取热图已实现。两组共用原生 5k 及 AdamW、同 clean 窗和原动作／视频损失。对照只更新临时热图读出，候选允许定位损失经当前腕部 H17 传到 video LoRA。CPU 7196712 34 秒完成，固定 5,000 条计划采样覆盖 308 个训练示范，含 1,250 次热图采样、1,077 个不同目标窗口。首 128 更新／臂资格 H100 7196720 已运行；独立复核 CPU 7196741 等待 GPU，完整训练或新闭环均未提交。旧 32 和独立新动作头未续步。[实现及实际作业](alignment/v143_spatial_grasp_policy/README.md)

## 2026-11-20 32-token 低 clean 与旧原生 20k 基线再核对

同一无对齐 20k 恢复原生 784 的 clean 为 20/20，旧 learned32 为 5/20，原生 warm 20k 为 20/20。本轮 CPU 新复核九组 180 个存量首动作块，发出前规划哈希全部匹配。相对同权重恢复原生的首块 XYZ 差中位数，旧原生 warm 0.01321，learned32 三组为 0.08601／0.08957／0.10259，首块夹爪命令一致。固定 142 窗验证和末段同 1,000 次训练 loss 均显示旧原生优于三组 learned32。旧 32 全替换输入只训原动作头 475,136 个 Q/V LoRA，未完整重训头。现有推理检查未发现足以解释此次回归的协议错误。0 新训练更新／GPU 作业／rollout，旧 32 和独立新头未追加训练。[新复核与逐案例数据](alignment/clean_interface_diagnosis_20261118/warm_baseline_readback_20261120_et1050.md)

## 2026-11-19T23:14:19.124866+00:00 首个完整共同2500点已完成：两对齐尚未优于基线

三组真实full142/71episodes step2500动作FM为none0.004309009/current0.004312509/future0.004319249，共同C0为0.004338924；各略降，但两种对齐尚未优于匹配基线。各自辅助目标下降2.185%/1.761%，不等于控制收益。相同预算20窗口均值较其C0回升，和完整均值方向不同，保留两套scope，不按小样本波动改方案。[动态验证表](alignment/v107_action_key_main/training_review/validation_latest.md)。

现有3GPU继续同20k预算，0新训练作业/0新rollout；三组评测依赖不变。已保留16个同20点、7个完整142点及全部reader/view；没有伪造插值或只留有利点。完整scratchhead任务仍开放，当前native/QVLoRA不能替代。目标尚未实现。

## 2026-11-19T23:09:56.623683+00:00 实际共同2k验证齐全：1k动作优势缩小，辅助拟合不能替代控制证据

三组真实同20窗/10episodes step2000动作FM：none0.001937445/current0.001939629/future0.001933345；共同C0为0.001894491。current/future辅助目标继续下降1.586%/1.307%，但动作loss较1k回升，未来目标的早期优势明显缩小。保留全部0/1k/2k及none单独完整点，不择有利点、不改配置。新只读汇总已实际执行，13个同20点、5个完整142点分别保存，含全部8reader×2视角和来源SHA。[动态实际验证入口](alignment/v107_action_key_main/training_review/validation_latest.md)。

GPU三组仍RUNNING，固定20k预算继续，新clean/OOD仍未运行。只读工具首次按文件调用出现relative-import错误，已记录并改模块入口成功；训练无影响。native784/QVLoRA本轮不是从头训练完整head，原新head充分训练/闭环任务明确保留，不因兼容性恢复就算完成。[未完成要求](alignment/v107_action_key_main/training_review/OPEN_REQUIREMENTS.md)。

## 2026-11-19T22:52:16.494643+00:00 无对齐5000完整checkpoint已GPU恢复且独立CPU验证，真实覆盖308/4877

首个5k模型已保存90,829,149B，GPU参数/optimizer/RNG/物理动作精确恢复后继续训练；CPU7179401 COMPLETED0:0/171秒检查压缩/解压SHA、336FP32训练tensor/AdamW moments、全部optimizer计数5000，保存coverage与实际日志+自身16prefix一致：308train episodes/4877不同窗口。完整142/71验证actionFM0.004297895801（C0为0.004338923800），不是新成功率。[真实文件与覆盖报告](alignment/v107_action_key_main/training_review/first5000_findings.md)。

只读比较旧v99none5000：训练参数、optimizer及142actionFM逐点精确相同，明确为确定性复现的baseline前缀，不是新方法/新seed。旧成绩不重标、不合并重复分母；当前继续匹配新方法的固定20k预算，四候选checkpoint尚未按full142clean选定。无新增GPU训练作业/rollout/方法修改，旧32不续训；当前三组主实验及后续clean/OOD尚未完成。Shared保存前实测396339766784B，含剩余预算399819835840B<400GB，原资产不删除。

## 2026-11-19T22:39:39.062373+00:00 三组首个同1000步验证已完成；保持固定训练与后续闭环

当前有效none/current/future均已真正产出1000步同20窗口/10episodes验证，动作FM分别0.001900945/0.001885541/0.001859761，共同C0为0.001894491。current/future自己的辅助KL下降0.611%/0.510%，目标不同不按原始KL排名。共同futureKL在两个相机上current略低于future，但future动作FM更低；不能转述成控制收益或收敛。保留全部8reader×2相机及episode配对，固定同预算比较不是选checkpoint依据。[最新学习报告](alignment/v107_action_key_main/learning_progress.md)。

三组GPU继续原20000预算，无新作业/配置变更；尚无本轮clean/OOD成绩。未来按full142clean动作FM选四个里程碑，再严格恢复/actual15000CPU审核→既有排队clean→AIreview→固定开发OOD。旧失败32不续训，旧正式3278和全部资产保留。较早CPU7178701图表仍标原采样时间，未伪造后来点。

## 2026-11-19T22:21:13.453411+00:00 三组当前GPU均通过真实C0/冷恢复；418步重放精确，CPU学习快照完成

none7177286/current7178525/future7178610均真实RUNNING；当前快照总step 3986/563/421（各包含自身16资格前缀），不是20k完成。当前三份C0完整142窗/71episodes actionFM同为0.004338923799698766，非零AdamW/RNG和下一更新两次精确恢复全部完成。[当前有效作业启动证明](alignment/v107_action_key_main/actual_valid_execution_startup.json)；旧actual_main_startup_all3为历史，不能替代当前证明。

CPU7178701 COMPLETED0:0/204秒：新current280步/future138步与停止前同序样本的action/aux/video loss、gradientnorm/diagnostics全部精确，0差异；仅标量/范数，非所有步骤参数逐元素证明。全部实际原始点/同20窗/完整142窗/8reader×2视角曲线已生成并由AI实际查看。none完整142在2500步0.004309008506，C0为0.004338923800；两个对齐组当前曲线只有C0点，未借用中断轨迹补点，不判断收敛/排名或控制收益。[实际学习报告及图表](alignment/v107_action_key_main/learning_progress.md)。

CPU7178819实际提交，等待三组完成CPU7176964，再查实际15000mask豁免和其他固定梯度点；该检查尚未运行。clean容量7178047已额外等待7178819，再原clean7178048→7178049；OOD尚未提交。CPU7177834已完成7契约，其livejobid过期导致依赖更新报错已记录；依据sacct与原证明成功更新为仍有效依赖，未重复作业。全部原151训练/188评测/9执行修正源码SHA复核不变。

Shared完整实测396335494144B，加剩余3484414912B主训练/评测预留后399819909056B<400GB；图表计原日志预留，旧唯一结果和权重保留。0新rollout/0新clean或OOD成绩，失败32不续训，整体OOD接近clean目标未完成。

## 2026-11-19T22:04:58.157448+00:00 零更新设备错误已记录并恢复；新成功率仍为空

future7178526在CUDA预检时FAILED1:0/34GPU秒，0策略更新、未加载C0，无共享模型输出；日志/UUID/错误保留，根因未知，不记策略失败。替代7178610已RUNNING在新分配，仅调度排除观察到错误的节点；current7178525已通过CUDA算术并完成194.97秒C0staging，准备实际模型；none7177286健康继续，最近总step3145。CPU7176964依赖已修正为这三份实际有效作业，后续clean仍等待。原失败32不加步数，0新rollout/0新clean或OOD成绩。[实时状态](alignment/v107_action_key_main/STATUS.md)。

## 2026-11-19T22:02:51.742588+00:00 低clean定位已合并；原生接口主实验仅修正无效目标诊断

同一旧none20k零更新从learned32切回native784：clean5/20→20/20，15胜0负；32完全替换memory却只更新475136动作QVLoRA，并非完整从头训练actionhead。限定恢复/40首段动作/归一化/采样/位置/重规划/RNG及完整视频train/eval核查未支持对应推理故障。保留native5000已完成420开发评测：clean20/20、19/20、20/20，OOD65/120、68/120、67/120，没有可信普遍OOD收益。旧失败32不加步数。[合并诊断](alignment/clean_interface_diagnosis_20261118/consolidated_findings_20261119.md)。

后来人类已明确恢复原生784独立key实验(不是失败32续训)，其固定20000预算不增加。新CPU7178352复现15000固定无效近未来目标错误要求非零梯度，4项真实updateCPU测试通过；7178524另3项执行契约通过。仅current/future原作业在首checkpoint前停止，4872条已记录废弃更新和8317GPU秒及所有原源码/日志原样保留；可能未落盘更新数unavailable。替代7178525/7178526重新走同C0/自身16prefix，仅独立哈希的诊断条件修正；none7177286未重启。原训练loss/mask/LR/优化器/数据/源码151项及20k预算不变。新完整GPU恢复/训练结果尚未完成。[断言复现与原作业处置](alignment/v107_action_key_main/runtime_recovery/masked_diagnostic_review/original_disposition.json) · [真实主进度](alignment/v107_action_key_main/STATUS.md)。

v110新选点评测CPU7177834已完成7项契约，容量7178047→clean数组7178048→CPU7178049实际提交，严格等待三份20k完成CPU7176964；OOD尚未提交。独立clean142动作FM选5k/10k/15k/20k，不按新clean/OOD成功率选点，旧420不复用。0新闭环/0新成功率。锁定原140暴露开发案例/模型，max2并发，1.8GB评测与日志预留；全部Shared仍按400GB硬上限准入。[评测入口](alignment/v110_key_selected_evaluation/README.md)。旧v3正式3278及所有旧权重/结果/协议/哈希不覆盖，整体目标未完成。

## 2026-11-19T21:06:24.329793+00:00 三组均已进入真实主训练，启动错误已独立恢复

none7177286、current7177160、future7176963全部Slurm RUNNING，并逐组通过真实C0完整142窗/71episodes验证、各自16checkpoint冷恢复/FP32 AdamW/RNG及下一步两次精确重放；三组C0 actionFM完全相同。最近快照总step分别72/703/104，包括各自原16prefix，不等于20k已完成。所有冻结策略源码SHA不变。

原none7177018 CUDA busy/unavailable失败0更新已保留并单列424GPU秒，替代作业先真实CUDA算术再原冻结主脚本。未改方法、动作头、教师、LR或预算，未动其他项目。独立CPU7176964等待全部分配及替代none完成，仍严格核验三份真实模型。0新闭环/0新成功率，下一步看固定验证节点与最终选点，然后clean资格及开发OOD；不能把启动/losspoints当控制收益。[真实三组启动证明](alignment/v107_action_key_main/actual_main_startup_all3.json) · [实时进度](alignment/v107_action_key_main/STATUS.md)。

## 2026-11-19T20:58:34.896660+00:00 当前对齐已有真实更新；基线0更新CUDA失败独立恢复，未来组已分配

原none7177018已FAILED1:0/424秒，在C0搬入GPU时busy/unavailable；0optimizer/0保留更新，原错误/源码/旧status已保留，不记策略失败。替代none7177286已提交：先分配GPU算术，再原冻结脚本/同C0/自身16prefix/总20k；仅调度排除原失败节点。future7176963_2已RUNNING准备C0，current7177160不重启。CPU7176964依赖已改原数组afterany+替代noneafterok，仍严格要求三模型真正完成。

当前组已实际通过C0完整142窗/71episodes验证(actionFM0.004338923800)、自身16冷恢复和第17步精确重放；最近快照新增315更新、总step331，实际299训练episodes/331不同窗口。仍在训练，无新clean/OOD成绩。当前同节点GPU2算术及训练正常，原失败GPUUUID未知，根因未定，不归因整机硬件。全部冻结策略源码SHA不变，不改方法/LR/权重，不碰其他项目。[真实进展](alignment/v107_action_key_main/live_progress.json) · [错误与恢复](alignment/v107_action_key_main/runtime_recovery/findings.md)。

## 2026-11-19T20:41:31.845977+00:00 无对齐主作业已分配H100；另外两组保持原队列

7176963_0/raw7177018已Slurm RUNNING，单H100/8CPU/96G/10h，在计算节点准备C0；current/future仍PENDING用户GPU运行分钟额度，独立CPU7176964等待。未记录新增主更新、未发布新成功率。目标已获人类明确恢复，不再等待解除暂停；现有实际作业持续执行，不重复提交。[当前执行](alignment/v107_action_key_main/live_progress.json)。

## 2026-11-19T20:35:08.880500+00:00 v107主实验真实提交：CPU准入完成，三组H100等待调度额度

CPU7176786已COMPLETED0:0/297秒，7项契约/全部源码/308train与71val划分/20k预测覆盖/完整容量通过。共享实测396316767232B，加3503000000B全部模型与评测预留后399819767232B<400GB；账号ece/coe-ice可用、分区16h和1920GPU运行分钟上限实查。

新GPU数组7176963（0none/1current/2future，最多3并发，各单H100/10h）及独立CPU7176964 afterok已实际提交。当前7176963全部PENDING，原因MaxGRESRunMinsPerUser：同账号其他项目GPU作业在运行；它们不作修改，预算不缩短、不重复提交。当前新增主更新0，不算20k完成或新控制成绩。[作业回执与实时快照](alignment/v107_action_key_main/live_progress.json)。

三组保留原生784、8残差reader及原动作DiT/QVLoRA/videoLoRA，在实际冻结to_k输出上做同V-JEPA2当前/近未来关系监督；只变辅助目标，教师仅loss。独立同C0，沿各自真实16prefix到总20000（每组新19984），预算包括原16步。四个完整恢复点5k/10k/15k/20k，用独立clean142窗动作FM选点；新OOD未运行，旧3278及rawH17旧420结果不改。原失败32不续训，整个OOD接近clean目标仍未达到。[锁定执行入口](alignment/v107_action_key_main/README.md)。

## 2026-11-19T20:26:57.574544+00:00 人类将目标恢复active：已解除训练hold，v107真实CPU准入运行

收到明确user_goal状态active事件，已保存恢复依据并解除原训练hold；旧hold/blocked记录与源码快照原样归档，不再重复询问。CPU7176786经Slurm已RUNNING，正在重新核实7项CPU契约、资格源码、308/71episode划分、20k采样覆盖、400GB完整容量预留及当前Slurm权限。尚未提交GPU，不算新增训练完成。

拟启动原生784 action-key三组none/current/future，独立同C0且沿用各自已核验16prefix，总预算各20000（新增19984），同结构/LR/lambda/数据，不续失败32，不混用旧raw-H17/别的方法。完整里程碑5k/10k/15k/20k，仅按独立clean验证动作FM选点；OOD用于后续开发验证，不选checkpoint。所有检查通过后直接执行，无需再次确认。[恢复依据](alignment/v107_action_key_main/USER_RESUME.json) · [已准备协议](alignment/v108_attention_diagnosis/next_experiment.md)。整体OOD接近clean目标未达到。

## 2026-11-19T15:18:37.016622+00:00 目标状态blocked：等待人类解除训练暂停，项目未宣布完成

已连续三个goal turn核实相同阻碍：最新明确人类要求先不加训练步数，解除暂停问题尚未收到人类答复；所需接口/GPU诊断及CPU就绪检查均完成，当前没有本项目运行中作业。实际update_goal已返回blocked，停止自动重复检查，不把goal续轮视为恢复训练许可。

无新增训练/rollout/成绩，整体OOD接近clean目标未达到。保留既定native784三组独立C0/总20k方案；收到明确恢复训练指令后，先重新核实容量、源码及Slurm准入，再执行。旧失败32仍不续训，旧模型与正式结果保留。[完整就绪证据](alignment/v109_main_readiness/findings.md) · [三轮阻碍核实](alignment/v109_main_readiness/training_release_blocker_audit.json)。

## 2026-11-19T15:14:59.418527+00:00 未运行主训练的成本累计问题已修正；CPU采样预测与5项回归实际完成

v109 CPU7172138已COMPLETED0:0/158秒。修正仅在未提交v107：教师计数按验证/冷恢复重放/保留更新拆开，跨resource-resume allocation累加并核对原始日志；原资格16+2probe计时无法拆分的部分保持unavailable。5项CPU合成回归及真实Windows coverage restore通过，没有新GPU资格声明。138份已通过资格的策略实现/配置SHA全部未变。

实际采样器20k元数据预测：308train episodes、17788不同窗口，各任务2000更新，每episode50–84次并覆盖早中晚；19389有效完整近未来/视频FM窗口，71validation隔离。这是forecast，0真实新训练更新/0新rollout/0新Shared资产。v107主训练仍未提交，最新人类训练hold有效，解除暂停问题仍待答复。[实际完成报告](alignment/v109_main_readiness/findings.md)。整体OOD接近clean目标未达到，旧正式结果和模型不改。

## 2026-11-19T14:58:57.702235+00:00 全部8读取层只读诊断已GPU/独立CPU完成；没有新增训练或控制成绩

v108 GPU7171990 COMPLETED0:0/430秒、CPU7171991 COMPLETED0:0。固定旧none20k、20clean验证窗/10episodes、3输入路径×8reader×4采样步共1920行；60配对动作/RNG精确、60FM旧点误差0、SDPA重建误差0、全部模型state_dict指纹不变。学习32的归一化attention entropy均值0.995111（全行范围0.987928–0.998312），原生784为0.564566、池化32为0.692562。value跨token变化相对RMS分别0.390/0.974/0.847。近似均匀读取与接口不适配相符，但不能称没有看图或唯一根因；池化32有选择性而FM仍差，单纯锐化attention不是已证修复。逐层例外保留。

同权重784恢复clean5/20→20/20仍是主要闭环证据，不计作alignment收益。原32只训475136 Q/V LoRA、未完整从头训练head的实现差距保留。0新训练更新/0新rollout/0新checkpoint；旧3278正式表、旧模型/协议/哈希未修改。430秒含stage/load/观测/指纹/cleanup，非纯推理。图已实际查看：[逐层图](/path/to/shared/assets/cosmos_visual_alignment/v108_attention_diagnosis/completed_figures/attention_diagnosis.png)。

v107 20k主训练仍未提交，训练入口有active hold检查。因最新人类指令要求先不加步数，已询问是否解除暂停，未收到答复前不运行依赖训练。已准备的784同结构三组方案不是旧失败32续训。[完整解释](alignment/v108_attention_diagnosis/interpretation.md) · [匹配下一项方案](alignment/v108_attention_diagnosis/next_experiment.md)。存储CPU7172080已COMPLETED0:0/123秒；完整Shared396,316,767,232B（396.317GB）<400GB，本项新增1,786,368B；不使用被终止的登录节点du部分输出。

## 2026-11-19T14:45:19.862688+00:00 低clean后续诊断：CPU通过，只读GPU运行；新增训练继续hold

v108 CPU7171960已COMPLETED0:0/344秒，原生vendor缩小宽度16block/8reader/4step观测动作及RNG精确、exception hook清理和SDPA重建通过；memory重排/均匀复制输出差1.19e-7/2.38e-7，仅架构性质，不证明pooling无损。Shared396.315GB+64MB<400GB。

只读GPU7171990已Slurm RUNNING；同旧none20k、原20clean验证窗，对native784/pooled32/learned32补查全部8读取层的注意力/value统计。独立CPU7171991等待afterok。尚无完整矩阵，不发布新机制结论；0新训练更新/0新rollout/0新checkpoint。v107训练hold有实际入口检查，不会自动执行20k。旧正式结果和其他项目作业不修改。[诊断入口](alignment/v108_attention_diagnosis/README.md)。

## 2026-11-19T14:31:56.778451+00:00 用户要求先排查低clean：复核完成，所有新增训练保持hold

同一none20k权重32→原生784零更新，逐案例重统计5/20→20/20、15胜0负。失败32只训475136个Q/V LoRA，并未从头训练完整动作head；表示路由/尺度/空间压缩的各自贡献尚未隔离。限定推理/恢复/位置/归一化/RNG及完整视频train/eval检查未支持协议故障，不能保证全代码无错。最新另三组native5000 clean20/20、19/20、20/20已核验，不能归为接口的同权重alignment收益。

本次0新更新/0新rollout/0新作业。未提交v107，20k候选计划明确暂停，不继续加步数；其他项目现有作业不修改。旧模型和结果不覆盖。[本次完整复核](alignment/clean_interface_diagnosis_20261118/review_20261119T143156Z/findings.md)。

## 2026-11-19T14:14:20.624350+00:00 新key三组16资格GPU/CPU已实际通过；原420结果完整

新GPU7171312/7171313/7171246各16保留更新、独立CPU7171247全部COMPLETED0:0；FP32参数、真实AdamW/RNG和第17更新精确重放，教师移除动作一致，共同C0 b530。共48保留/54实际step调用、0新闭环；分配0.435H100小时含加载/保存，非纯训练。最后8步计时中位1.162/1.405/1.413秒，全部慢点保留，仅资源估计。[实际资格与checkpoint](alignment/v106_action_key_qualification/findings.md)。

旧32继续停止；新方法匹配单seed主预算目标每组总20000，尚未提交/未运行，不算20016或声称收敛。下一步冻结验证/checkpoint选择与容量/Slurm计划后执行，无需再重复已经通过的零更新审计。

原rawH17全420已CPU核验：clean20/20、19/20、20/20，OOD65/120、68/120、67/120。未来相对none+2例、相对current−1例，区间跨零；未有可信普遍OOD收益，目标未达成。旧v3正式3278、checkpoint/协议/哈希不变。[完整结果](alignment/v100_native_relation_evaluation/completion_review/decision.md)。

## 2026-11-19T13:55:35.076176+00:00 原定420已全部核验：clean恢复，OOD尚无可信普遍收益；新key已通过完整C0接线

CPU7170051 COMPLETED0:0/50秒，60clean+360OOD完整。none/current/future clean20/20、19/20、20/20；OOD65/120、68/120、67/120。future相对none8胜6负，+1.67pp，任务描述95%区间[-3.33,+7.50]；相对current5胜6负，−0.83pp，区间[-6.67,+5.83]。背景27/40三组共同失败，目标未接近clean。旧v3正式3278及所有旧模型/哈希保留。[完整解释和原始证据](alignment/v100_native_relation_evaluation/completion_review/decision.md)。

新v104 CPU7项通过；v105 GPU7170839/CPU7170840完成全部C0实际key/梯度/新验证/参数恢复，0优化器更新，不能当新策略收益。实际336参数tensor组为video224/bridges48/actionQV64，commonb530不变，20/20投影与H17梯度重放精确。旧32不加步数。

基于已完成420与新机制接线，v106仅启动三组独立C0各16保留更新资格：CPU7171245通过，GPU7171246三任务已RUNNING在C0加载，CPU7171247等待；未完成16模型，主训练/新评测未提交。后续候选匹配主预算20000，须先完成资格/吞吐/容量，不承诺收敛。Shared最新396.037GB+0.9GB资格预留<400GB。[新资格实际状态](alignment/v106_action_key_qualification/README.md)。

## 2026-11-19T12:27:54.077049+00:00 OOD首个缺失分片已完整恢复，维持四路实际评测

GPU7170258已COMPLETED0:0/706秒，原定20案例完成并释放claim/预算。7170259已从1提高到2并发，原7170050仍最多2，两者共最多4策略trial；新current恢复7170269通过严格预检查。当前OOD进程完成137/360，60clean已CPU核验；全量独立CPU7170051仍等待，不发布不完整OOD总率。本轮没有新训练/新GPU提交，旧32不加步数，整体目标未达成。[实际结果与作业证据](alignment/v100_native_relation_evaluation/ood_input_recovery/findings.md)。

## 2026-11-19T12:18:50.096430+00:00 原定OOD恢复实际运行；不追加训练

CPU7170215已完成8个terminal零动作失败审计与完整Shared扫描：395.235GB+2.15GB预留<400GB。独立GPU7170220完成UUID/PCI匹配与两新进程共8次严格canonical重置，0策略动作；实际是GPU0，未覆盖原失败GPU1，根因仍未知。

恢复GPU7170258和7170259已提交并各自通过原4次输入检查、加载锁定none5000执行缺失案例；原日志/错误/输入与有效step-limit保留。两恢复合计最多2GPU，原评测最多2GPU；CPU7170051依赖已包含全部恢复。当前进程完成OOD 95/360，尚未全量独立CPU核验，总体OOD率保持空。60clean已核验20/20、19/20、20/20。本轮0训练更新/0新训练作业，旧32不续步，目标未达成。[实际回执与报告](alignment/v100_native_relation_evaluation/ood_input_recovery/findings.md)。

## 2026-11-19T12:02:09.344462+00:00 低clean排查复核：旧32接口恢复证据明确，停止续步

同一none20k权重零更新把learned32切回原生H17784，clean5/20→20/20，配对15胜0负；旧32只训练475136动作Q/V LoRA，未完整从头训练动作头。输入完全替换与有限适配是主要定位，空间/时间/通道/尺度贡献未分离，不能归咎单纯token数或alignment。推理/恢复等限定核查未发现对应协议错误。[详细复核](alignment/clean_interface_diagnosis_20261118/latest_interface_diagnosis_20261119.md)。

最新另外三组原生关系5000的60clean已由CPU7169991完成核验：none20/20、current19/20、future20/20，唯一current clean_t02_i08真实520步失败保留；不把clean恢复说成OOD收益。旧32不续步，本次0新训练/0提交GPU/0提交评测。现有OOD7170049/7170050为此前已提交任务，部分0动作RGB资格失败，整体OOD仍未完成，不发布不完整汇总率，保留旧错误与结果。

## 2026-11-19T11:13:59.504924+00:00 三模型5000已GPU与独立CPU完成，最终曲线真实生成

原none/current/future三组各5000、合计15000所选更新，均覆盖308train episodes/4877窗口；CPU7168948 COMPLETED0:0/8秒核验全部源码、压缩/未压缩checkpoint SHA、FP32/AdamW/RNG/动作恢复和共同初始化。旧baseline没有复用，旧future额外218中断单列，0新rollout。[最终训练报告](alignment/v99_native_relation_main/completed_training_findings.md)。

完整142验证actionFM分别0.004297896/0.004594138/0.004516961；两个辅助目标各下降约7.04%，但共同未来KL上current仍低于future，复制当前参照仍更好。不是控制收益或训练充分证据，不自动加步数。CPU7169765 COMPLETED0:0/21秒导出15000真实训练点、33同20点和9完整142点，两PNG已AI查看，旧图与源码保留。

所选主模型分配7.258056H100小时，含原资源中断共7.629167，教师编码另拆分，不称纯训练费用。现在CPU7169111实际复核Shared容量；clean60数组7169112及summary7169113等待，成功率保持空，OOD未提交，未混入旧正式表。v103仅可行性通过未训练。整体OOD接近clean目标未达成。

## 2026-11-19T10:51:38.635311+00:00 未来组完整5000已正常结束；仅当前对照仍训练

未来GPU7168947_2已COMPLETED0:0/8222秒，完整FP32参数/AdamW/RNG/物理动作恢复精确，覆盖308clean episodes/4877窗口；原放弃218更新与1336秒另列，未算5218步。none/future两模型完成GPU，current有效日志4629仍运行，全模型CPU7168948未执行完，0新closed-loop成绩。[真实完成和成本](alignment/v99_native_relation_main/future5000_progress.md)。

未来完整142验证的辅助KL3.245923→3.134286→3.017455，动作FM0.004338924→0.004436461→0.004516961。验证仍改善不等于平台或控制收益，暂不加步数。训练/验证教师编码成本用实际counter差额分开，不把整个GPU分配算蒸馏成本。

CPU7169765已排队afterok7168948，仅生成最终全部实际曲线和同142比较，不训练或评测。旧图和源码保留；图注修正为100条可用loss，不改变原始点或任何策略源码。clean60与容量/恢复依赖仍原样，OOD未提交。整体OOD接近clean目标未达成。

## 2026-11-19T10:37:11.391812+00:00 新固定K空间候选：完整C0零更新GPU与独立CPU已完成

CPU7169586/GPU7169587/CPU7169588全部COMPLETED0:0。40clean窗口真实K/V重放精确，20/20训练窗H17两时间位置与bridge梯度为正；两预定窗videoLoRA梯度为正且固定seed实际动作前后精确相同。独立CPU重算全部关系最大差4.768e-7；原40窗H17和20窗actionFM与v97差均0，可训练参数fingerprint未变。0训练更新/0新checkpoint/0rollout，不是已训练新策略。[真实结果](alignment/v103_action_key_relation/findings.md)。

候选保留原784及原动作架构，在8个真实固定to_k输出上对齐同V-JEPA2当前↔近未来关系，不加独立loss头或actionhead。验证腕部6/8读层未来KL优于复制当前、外部0/8；这只是C0读出且含相机运动，不称新学会未来或控制收益，不按结果挑层。监督路径比rawH17多进入8个实际残差memory，差异已说明。当前不自动提交候选训练。

原v99有效none/current/future日志为5000/4197/4857；只有none5000完成GPU，另两组仍运行，clean60等待真实全模型完成与核验，OOD未提交。新候选分配611GPU秒含301.8秒C0复制，不称纯训练费用。Shared容量保守398.041GB<400GB，旧模型/结果不改。整体OOD接近clean目标未达成。

## 2026-11-19T10:29:50.151243+00:00 新候选仅做真实K/V空间零更新可行性；既定训练继续

CPU7169586已COMPLETED0:0/361秒，固定复用v97 clean20train/20validation及全部源码/容量核对。GPU7169587已在分配H100校验并复制完整C0，实际进入加载；独立CPU7169588等待，尚无完成梯度/动作一致性结果，不算新训练模型。

候选保留784原动作memory和8多层残差，监督动作真实固定to_k投影后的跨时间关系；仍是同一V-JEPA2教师/统计/未来组。to_v只作诊断，不另加动作head或32接口，不把teacher真实未来送进策略。计划实测实际K/V重放、20窗H17/bridge梯度、两窗videoLoRA梯度及固定seed动作前后相等；之后独立CPU重算所有关系指标。即使通过也不等于控制收益，当前0新optimizer更新/0rollout，不自动提交新方法训练。[候选实际范围与作业](alignment/v103_action_key_relation/README.md)。

原v99 none5000已完成，current/future仍按既定5000运行；clean60等待三组实际完成和独立CPU/容量证明，OOD未提交。旧32不续步，旧结果不改，所有新增仍受Shared400GB限制。整体OOD接近clean目标未达成。

## 2026-11-19T10:05:02.990863+00:00 教师140起点诊断GPU/CPU已完成；原生基线5000已正常结束

新增CPU7169428/GPU7169429/CPU7169430及CPU7169516全部COMPLETED0:0。140旧起点、120/120与clean状态/proprio/指令匹配，0新策略训练、0新rollout。背景标准化patch cosine中位数外部0.7458/腕部0.6634，教师本身也敏感；传感器腕部24/40原像素根本未变，不能把其cosine1称抗噪。原始/标准化对照相对变化方向混合，不据此更换归一化或认定控制故障。[完整诊断](alignment/v102_teacher_visual_shift/findings.md)。

无对齐none GPU7168745已COMPLETED0:0，实际5000更新、308episodes/4877窗口；完整FP32参数/AdamW/RNG和物理动作恢复精确通过。完整142验证actionFM0.004297896。current/future有效日志为3188/3500，仍运行；全部三组独立CPU7168948与clean60尚未执行完。OOD未提交，不混入旧正式表，不据单臂或loss宣称控制收益。

本项165分配GPU秒；Shared容量准入394.621GB+保守3.222GB=397.843GB<400GB。旧checkpoint/结果/协议不改，旧失败32不续步。下一步仅完成既定5000→严格恢复/clean→审阅原锁定OOD。整体OOD接近clean目标未达成。

## 2026-11-19T09:43:35.518774+00:00 共同2500验证已齐全；OOD启动检查实际完成，尚未启动

三组同142窗/71后训练独立episodes的0/2500六记录已逐项核对。动作FM为none0.004309009、current0.004468715、future0.004436461；辅助目标各改善约3.4%，但共同真实未来KL上current略优于future，两个视角各142/142窗如此。不是控制收益或平台证明，不自动追加步数。[完整比较](alignment/v99_native_relation_main/full142_2500_findings.md)。

新CPU7169355已COMPLETED0:0/7秒，18分片覆盖三组各120原定OOD案例，无clean混入；真实未审阅clean时拒绝启动。没有提交OOD或新训练。主训练有效日志更新none/current/future为4691/2562/2589，仍运行；clean60数组7169112及CPU7169113等待真正5000完成，当前0新rollout。旧32不续步，旧所有checkpoint/结果不覆盖，Shared400GB保持。[OOD检查回执](alignment/v100_native_relation_evaluation/ood_execution/README.md)。

RUN_PLAN顶层主实验/验证/评测字段已明确指向本轮v99/v100，避免旧v93/v94/v80的完成5000/成功率被误读为新完成；更新前四文档原样保存在[历史快照](alignment/documentation_history/native2500_and_dispatch_20261119T094335Z/RUN_PLAN.yaml)。整体OOD接近clean的目标仍未达成。

## 2026-11-19T09:28:55.312471+00:00 学习曲线已实际生成；新评测CPU检查通过，60clean等待真正5000完成

有效none/current/future当前完整日志更新为3927/2251/2116，三组均实际覆盖全部308训练episodes；都已通过自己的16更新参数/AdamW/RNG前缀，future换allocation后的旧218更新标量也逐项精确重现。主训练仍RUNNING，不算完成模型，0新增rollout。原218中断开销另列，未将其累计成未来模型步数。

CPU7169259已COMPLETED0:0，真实原始点/固定同20窗口与完整142范围分别导出PNG/PDF/CSV，图已AI查看。验证辅助KL缓慢下降但远弱于重复当前参照，未证明平台/未来控制收益；目标不同不直接横排自己的loss。全部反弹和缺测保留。[真实学习进展与曲线](alignment/v99_native_relation_main/learning_progress.md)。

新v100 CPU7169094已COMPLETED0:0，通过真实140-case/canonical、counter/cache/RNG、预算失败保留、旧结果拒绝冒充新结果、未完成训练拒绝部署测试。容量CPU7169111、60clean数组7169112、汇总CPU7169113均等待真实5000训练CPU7168948等依赖。新OOD未提交，要先审阅clean；旧正式3278结果不改写。[评测真实入口](alignment/v100_native_relation_evaluation/README.md)。

独立CPU7169203完成40clean窗口预处理去重：像素/shape/dtype/stride逐项相同，但只省约1.32秒/40窗（局部1.77倍），不称整个训练加速，未改正在运行的训练/教师/模型。Shared400GB和原全模型/录像预留保持；整体OOD接近clean目标仍未达成。

## 2026-11-19T08:30:24.566455+00:00 主训练实际推进；仅未来组因时限不足保留记录后改为8小时同5000重放

原三组主训练最初16均精确复现本轮资格，全142窗初始actionFM同为0.0043389237997。实测未来3.00074秒/更新，5000更新本身超过原4h，Slurm拒绝普通用户延长运行中作业。原future7168743_2已明确取消并确认CANCELLED，保留218次未完成更新和全部资产；未将其算作完成模型或策略失败。原none/current继续运行，未来新数组7168947任务2按同C0/数据/目标/5000从头重放，只将资源上限改8h；独立CPU为7168948，旧未运行7168744取消留存。

有效模型当前完整日志更新数none/current/新future为1091/624/0（非最终完成步数），新future资格前缀须再次实际通过。所有方法最终预算仍各5000，额外218执行开销单列，不据结果重跑；0新rollout。旧正式文件/checkpoint不改写，Shared400GB与原模型/录像保守预留维持。整体OOD目标未达成。[实际资源修复与回执](alignment/v99_native_relation_main/resource_time/findings.md) · [实际训练观测](alignment/v99_native_relation_main/live_progress.json)。

## 2026-11-19T08:03:36.635065+00:00 三组原生关系5000主训练已提交；旧基线不满足精确复用，独立重训匹配对照

CPU7168690已COMPLETED0:0，v98三臂真实资格/clean数据/源码与容量准入通过。旧none16的参数、AdamW、部分标量不精确，按预锁全相等规则拒绝复用，不据差异调容差；初始hash/RNG/数据均一致，具体原因尚未隔离，旧结果保留。

GPU数组7168743（none/current/future，各新C0固定5000，最多3H100）和独立CPU7168744已提交，当前启动/排队，不能算训练完成。主训练前16须精确复现本轮资格；目标数据覆盖308episodes/4877窗口仍为计划，0新增rollout。保留原生784、原动作头/LoRA/归一化/时间与动作视频目标，只改关系教师目标，无Plus/增强/W；旧失败32不续步，未自动增加5000以后的更新。

最新Shared394,334,531,072B，加全部模型/分析点/未来录像和日志3,094,496,509B预留=397,429,027,581B<400GB。全部旧文件保留，原正式结果不改。当前大目标尚未达到。[实际准入/复用检查/执行范围](alignment/v99_native_relation_main/submission_findings.md)。

## 2026-11-19T07:58:31.905619+00:00 原生关系三组资格全部GPU/CPU完成；5000主实验准入检查正在运行

v98三臂共48保留更新/54实际step调用，全部原生H17动作梯度、current/future真实videoLoRA监督梯度、FP32AdamW/RNG/下一更新精确恢复、去教师动作一致与共同C0通过。真实GPU7168632/7168633/7168606及独立CPU7168607均COMPLETED0:0，合计1447分配GPU秒。资格不等于训练充分或控制收益，0新rollout。

新v99完整5000匹配实现已完成，主训练尚未提交。CPU7168690正在核查旧native none5000能否精确复用及3模型/录像的全盘容量；通过后再提交。current/future独立重建C0并复现自己16资格；保留原生784、原head/LoRA/视频及动作目标，只改关系目标，无Plus/增强/W。旧32不续步，目标仍未达成。[资格真实结果](alignment/v98_native_relation_qualification/findings.md)。

## 2026-11-19T07:42:09.255251+00:00 v97真实可行性通过后，仅提交三组原生关系loss的16更新资格

新增v98三组独立C0：无对齐、教师当前关系、教师未来关系；原生784/动作DiT/原八多层残差与LoRA范围不变。统一LR1e-5，视觉lambda由v97的20clean训练窗特征梯度诊断固定为0.0076144，无Plus/增强/W。当前关系对照用于区分空间复制与未来目标作用，非额外动作架构变化。

CPU7168605实际运行全盘900MB预留和源核查；GPU数组7168606、独立CPU7168607等待依赖。每组只16保留更新及2次第17步精确恢复探针；尚无完成更新/新闭环，不算训练完成，不自动提交主训练。旧失败32不续步，整体OOD目标仍未达成。[明确范围与实际作业](alignment/v98_native_relation_qualification/README.md) · [前置完整实测](alignment/v97_temporal_correspondence/findings.md)。

## 2026-11-19T07:37:19.942184+00:00 v97原生跨时间关系目标：真实GPU与独立CPU可行性已完成

CPU7168441/GPU7168445/CPU7168446均COMPLETED0:0。20train/20episodes+20validation/10独立episodes；20/20训练窗的实际H17当前/未来槽梯度为正，两个固定窗videoLoRA梯度为正、目标计算前后固定seed动作逐字节一致。所有可训练权重未变，40组关系矩阵CPU重算最大差4.768e-7。0新训练更新、checkpoint或rollout，尚无新控制收益。

验证external/wrist跨时间KL为3.5749/2.8789，教师重复当前参照0.5154/1.2972；学生复制当前仅0.7636/1.6231，提示loss下降可先来自空间复制，不能直接称未来学会。后续必须同原生784结构对比无对齐/当前关系/未来关系，而非只和旧32比较。保留原生动作接口、不加attention bias/增强/Plus训练/W。Shared准入394.055GB+0.3GB预留通过；本诊断456分配GPU秒。整体OOD目标未达成，旧失败32不续步。[真实结果与边界](alignment/v97_temporal_correspondence/findings.md)。

## 2026-11-19T07:22:09.885478+00:00 下一候选已实现：原生H17跨时间对应目标，仅做零更新可行性

原420开发测量和接口诊断已完成，目标仍未达成。为避免重复v33当前关系蒸馏，新增v97直接监督动作实际读取的H17 current/future空间对应：冻结现有V-JEPA2、同真实因果clip与train-only统计、逐相机双向KL。保留原生784、动作头/位置/归一化与视频LoRA，不新增32替换或action-attention bias，不使用Plus训练输入、扰动增强或W。已明确教师crop292→256与native14×14的名义中心对应，并采用确定性双线性矩阵以保留backward协议。

CPU7168441正在执行坐标/停止教师梯度/valid mask fixture及300MB实际容量检查；GPU7168445依赖CPU，独立CPU7168446依赖GPU。锁定每任务两窗口，共20train+20validation，再测真实native/videoLoRA梯度与sampler不变。尚未完成真实GPU、未准入训练，0新增更新/rollout；不能称训练或OOD改进。原失败32不续步。[方法和预先固定测量](alignment/v97_temporal_correspondence/README.md) · [真实作业](alignment/v97_temporal_correspondence/jobs.json)。

## 2026-11-19T07:12:51.193301+00:00 Clean接口排查与固定5000开发评测全部完成；保持训练暂停

最强定位证据：同一旧none20k权重只把learned32输入恢复为原生784，零更新clean由5/20到20/20（15胜0负）。旧32分支实际只训练475,136个动作Q/V LoRA参数，未从头训练完整动作头；完全替换预训练输入后的适配未得到证明。限定范围的训练/推理、恢复、归一化、位置与RNG检查未发现主要协议不一致。完整头512步诊断不足证明收敛，不能据此盲目加步数。

后续保留原生784+独立32读取支路的三个固定5000模型：clean为none19/20、current19/20、future20/20；OOD为63/120、62/120、66/120。未来相对无对齐仅+2.50pp（7胜4负，任务bootstrap描述区间[-2.50,+7.50]pp）。单seed、已暴露LIBERO10/Long开发子集，非完整Plus或未见final；接口恢复不能归因于alignment。背景仍27.5%/27.5%/32.5%，OOD远低于clean，目标尚未达成。

最后恢复数组7167920三项及独立CPU7167921均COMPLETED0:0；全部420唯一有效结果、实际动作/起点/来源/RNG通过，0待补案例。原0动作RGB错误及partial扫描失败全部保留，未放宽guard或重跑有效失败。原失败GPU未被后续probe覆盖，RGB根因仍未知。当前没有本项目运行/排队作业；本次0新训练、0续步、0重复评测。

Shared CPU7168191已完成字节不变去重：恢复两对旧checkpoint原本的hardlink关系，四个原路径和完整SHA不变，无不同模型删除，实际释放4.138GB。最新实测394.055GB/400GB。完整评测分配含失败恢复7.3492 H100小时，renderer和固定窗分支诊断另列，不冒称纯推理费用。

[本次完整诊断结论](alignment/clean_interface_diagnosis_20261118/completed_review_20261119.md) · [420例结果](alignment/v94_parallel_predictive_evaluation/full_results/findings.md) · [逐案例CSV](alignment/v94_parallel_predictive_evaluation/full_results/rollouts.csv)。保持训练暂停，下一步不自动延长失败32或另起大规模训练；旧报告/结果和当前更新前文档均保留。

## 2026-11-19T06:29:51.361726+00:00 OOD已CPU核验300/360；只恢复最后3个零动作缺失分片

CPU7167923已COMPLETED0:0，核验360真实记录=60clean+300OOD。原主数组及前轮恢复全部terminal；另3个原启动错误同为node012-8 GPU4、0策略动作，原汇总CPU7166858真实FAILED13秒并拒绝缺60例，不是已完成结果。未取消已结束CPU，所有原错误保留。

同节点两GPU诊断7167865实际分到GPU2/3，16次无策略重置及静态重渲染均稳定、数值数组一致；GPU4未覆盖，根因仍未知。未改renderer/guard/模型。新数组7167920仅原定60例，3H100已RUNNING且均通过原四重置及5000真实部署检查；最终CPU7167921等待恢复终止再执行原420审计。没有重复有效失败或新增训练。[真实恢复报告](alignment/v94_parallel_predictive_evaluation/rgb_array_recovery_2/findings.md)。本轮为已暴露Long/LIBERO10开发子集，目标仍未达到。

## 2026-11-19T05:39:05.272201+00:00 OOD完整分片已CPU核验180/360；释放一个恢复名额，实际主3+恢复1并行

CPU7167386 COMPLETED0:0/7秒，逐条核验240有效rollout=60clean+180OOD。新完成none/shard4、future/shard3及current/shard1恢复（GPU7167067 COMPLETED0:0/13:18）。旧0动作RGB失败仍保留，不混入策略失败；未按结局重跑任何有效案例。剩余矩阵未齐，不报总体OOD成功率。

Slurm只支持父数组修改ArrayTaskThrottle：原两个调度helper各1秒失败、旧pending helper7167351未运行取消，均不是模型/策略失败。独立v2 CPU7167368已实际把主数组7166616的上限2→3，并重读生效；恢复剩余1，仍最多4项。7167369在最后恢复终止后自动按sacct+live队列释放到最多4，缺失状态保守不改；不修改案例/权重/科学代码或重启模型。[真实调度回执](alignment/v94_parallel_predictive_evaluation/resource_coordinator_v2/README.md)。

当前4个H100评测作业真实运行，最新原始进度current/shard2为5/20、current/shard4为6/20、future/shard4为10/20，none/shard5正在启动/输入资格流程；这些partial不计入上述180条CPU完整分片。未增加训练步数，整体OOD接近clean目标仍未达到。

## 2026-11-19T05:24:27.215967+00:00 已有验证读出比较完成；固定OOD已CPU核验120/360

CPU7167247 COMPLETED0:0，仅读取三臂0/1000/5000的9份完整验证记录（各142窗口/71独立clean episodes）。5000时未来监督头的未来MSE较当前监督头好2.82%–3.59%，cosine仅多0.00020–0.00682；四项delta MSE仍未胜零变化。重复真实当前教师有额外历史/编码器输入，非同成本控制；far/wrist未来绝对MSE优于它，不能称所有未来目标都较差。相同样本九份记录教师参照最大差0，全部原始点与任务拆分保留。没有新GPU前向或训练，不据此宣布收敛或控制收益。[实际比较](alignment/v96_existing_future_readouts/findings.md)。

CPU7167264已实际核验180完整rollout=60clean+120OOD；部分矩阵不发布整体成功率。原数组7166616与恢复数组7166799仍最多2+2 GPU执行；两恢复分片在实际node010-15/node012-8均通过四次canonical输入重置和真实5000部署检查，开始有效rollout，旧0动作错误不计策略失败。未追加训练，整体OOD接近clean目标仍未达到。

## 2026-11-19T05:15:32.990172+00:00 已训练32分支实际使用检查完成；未追加训练

真实GPU7167003（509秒）及独立CPU7167053（3秒）均COMPLETED0:0。三臂×20固定clean验证窗/各10episodes：置零32state或关闭整个额外响应均改变20/20预测动作；60组native重放逐字节相同。未来组额外响应/原action attention平均RMS约0.723%，BF16加法后77.638%元素可表示地改变；不是未接入或被完全吞掉。此处为post-attention RMS，不能与旧pre-KV memory RMS横比；动作变化不等于控制收益。没有改精度、放大残差、新训练或新rollout。[实际结果](alignment/v95_parallel_reader_use/findings.md)。

原OOD矩阵仍未齐；CPU已核验60clean+80完整OOD。两恢复分片已在新allocation真实RUNNING，仍四重置+逐trial strict输入检查；待启动允许其他同规格H100，排除两个出现过RGB不一致的节点，原/恢复各2最多4，不依据成功率挑节点。CPU7167152新容量扫描通过：Shared397,482,091,008B，保留全部剩余评测/日志1,735,064,960B后399,217,155,968B<400GB；未删除旧资产。整体OOD接近clean目标仍未达到。

## 2026-11-19T05:05:39.476688+00:00 固定5000开发评测继续：CPU核验140例；已训练32分支只读诊断正在执行

CPU7167073 COMPLETED0:0，已核验60clean+80完整OOD（none/future各两个完整OOD分片）；未齐矩阵不报整体成功率。原数组7166616与仅0动作恢复数组7166799仍执行/排队；两者并发上限各2，总4。node012-18已8GPU满分配，资源请求扩到同样通过四重置检查的node011-18，原模型/案例/RNG/guard不改。实际glass blur耗时解释了慢case；已有历史timing推算最慢分片保守84.2min，仍在90min限额内，不更换案例、不删真实失败。

新增v95只读固定5000检查，不训练、不新增rollout：三臂×原定20clean验证窗口，native/置零全部32state/关闭整个额外响应/native重放，保留784路径与原精度。CPU7167002已通过已知BF16舍入/RNG/hook清理fixture；GPU7167003在H100 node012-8真实运行，已开始窗口前向；独立CPU7167053等待。尚无完成的动作影响或RMS结论，不能称未来分支已有控制收益。[诊断入口](alignment/v95_parallel_reader_use/README.md)。旧32不加步数，目标仍未达到。

## 2026-11-19T04:47:05.155705+00:00 RGB零动作错误已CPU核查；原定OOD严格恢复，未追加训练

两项current在加载模型前RGB不一致、物理state/proprio逐值相同，0策略动作，不能计为策略失败。错误关联node011-28 GPU0尚不证明根因；未放宽guard。CPU保留数组对比/来源检查通过，恢复数组7166799仅这两项；原数组6–17已请求node012-18并release，每次仍四重置和逐trial严格检查。原/恢复各最多2，总4，不改模型/案例/采样/预算。

CPU7166857已实际核验100条：60clean+40完整OOD，部分矩阵不发布整体成功率。完整CPU7166858等待两数组终止，只有420条唯一实际结果全部通过才出全表。旧失败32不续步，无新训练。当前目标仍未达到。[实际诊断与恢复](alignment/v94_parallel_predictive_evaluation/rgb_input_recovery/findings.md)。

## 2026-11-19T04:37:21.751748+00:00 Clean接口排查复核：停止加步数，待启动OOD分片暂缓

同一旧none20k权重只将learned32切回原生784：5/20→20/20，零更新；旧32动作头实际仅475,136 Q/V LoRA可训，未完整从头训练。最强证据指向输入接口/表示适配；限定范围推理检查未发现主要协议错误。后续保留原生路径的新三组5000模型clean已CPU核验为19/20、19/20、20/20，不能把接口恢复当alignment收益。

本次未提交训练。OOD数组7166616中current/shard1与shard2在0动作前RGB一致性检查失败，根因尚未确定，均不计策略失败；待启动6–17项已hold，保留正在执行试次、所有错误和严格guard。下一步先排查输入复现性，不加训练步数。[本次完整复核](/path/to/Conv_AI/alignment/clean_interface_diagnosis_20261118/review_20261119T043721Z.md)。

## 2026-11-19T04:29:40.506231+00:00 三臂clean完整60例已核验；固定360例OOD开发矩阵已启动

clean：none19/20、current19/20、future20/20。唯一配对差异为clean_t02_i08：future相对两对照1胜0负；单seed/20开发案例不能宣称普遍收益。CPU7166400完成60例实际动作数组、来源、起点、counter/RNG和结果核验。future恢复GPU7166395 COMPLETED0:0/533秒，原4条动作/视频/contract及结局保留；预算恰60唯一trial，无重跑。原816秒基础设施失败、76秒CPU复现及全部源文件均保留，不算策略失败或alignment贡献。

根据完整clean证据，Codex记录AI审阅准入（不是人类审阅）；模型均训练前固定5000，OOD案例也预先锁定。CPU7166615已COMPLETED0:0，通过18唯一分片/360唯一模型案例、canonical哈希和最新400GB容量检查。GPU数组7166616（0–17，最多4并发）首四项已RUNNING，其余等待array限制；OOD成绩尚空。只读目录扫描采用已验证原子替换重扫，原模型/动作协议/科学源码不改。[clean完整结果](/path/to/Conv_AI/alignment/v94_parallel_predictive_evaluation/clean_results/findings.md) · [OOD实际矩阵与进度](/path/to/Conv_AI/alignment/v94_parallel_predictive_evaluation/ood_execution/README.md)。

当前是已暴露Long/LIBERO10视觉开发子集（每模型lighting40/background40/sensor40），非完整Plus或未见final；v3正式结果保留且不补跑。Shared实测397,169,612,800B，加剩余评测/日志预留2,030,579,072B<400GB。没有增加训练步数或使用Plus训练图像/环境；整个OOD接近clean目标仍未达到。

## 2026-11-19T04:07:29.096520+00:00 clean两组完成；future目录计数竞态已复现修复，只恢复余下16例

none7164499/current7164500均COMPLETED0:0，20例完整结束。future7164501在第4个实际结果写出后，Budget扫描撞上current的policy_timing.json.partial原子替换，FileNotFoundError退出；不是策略失败或容量超限。原4条真实结果和所有失败证据保留。独立CPU7166332实际复现原错误、验证完整重扫不漏计、核验原4条来源/动作/初始状态通过。

独立适配器不改原评测源码/模型/checkpoint/案例/RNG，只替换只读目录扫描的原子替换重试；原预算上限保留。恢复GPU7166395已在原H100 node011-28启动，只跑16个尚未完成案例，原4条复用，另外两模型不重跑。新汇总CPU7166400等待恢复；旧不可满足依赖的CPU7164746未运行取消。没有重复提交GPU或新增训练，OOD仍未提交，完整三臂成功率待核验。一次新汇总旧依赖编号被Slurm拒绝也保留，未把提交当执行。[错误、最小复现和实际恢复](/path/to/Conv_AI/alignment/v94_parallel_predictive_evaluation/atomic_scan_recovery/README.md)。

## 2026-11-19T03:34:27.349425+00:00 三组固定5000训练及独立CPU核验完成；clean评测作业已启动

三组共15000保留更新，均308clean训练episodes/4877不同窗口，共同初始化一致，最终完整FP32 optimizer/RNG checkpoint及GPU读回通过。GPU7164001/7164002/7164003均COMPLETED0:0；独立CPU7164004完成六checkpoint压缩/解压SHA、来源与覆盖验证。完整142窗口/71独立验证episodes动作FM初始0.004338924，最终none0.004306004/current0.004289339/future0.004304935；尚无新控制收益。训练合计7.3922 H100分配小时，含加载/验证/IO/扫描/保存，不是纯更新耗时。CPU7166032实际完成三张PNG/PDF学习图，已查看，原始标量与实际点保留。

容量CPU7164498已通过：Shared 397,051,189,248B，加评测/日志预留2.15GB仍低于400GB。clean GPU7164499/7164500/7164501已在原H100节点启动，当前staging/startup；实际5000部署/renderer/IPC仍待回执，0新增已计分rollout。汇总CPU7164746等待。OOD未提交，先审阅clean；未追加训练或重跑旧结果，整体OOD接近clean目标尚未达到。[训练、曲线与限制](/path/to/Conv_AI/alignment/v94_parallel_predictive_evaluation/learning_all5000/findings.md) · [独立CPU主回执](/path/to/Conv_AI/alignment/v93_parallel_predictive_main/completed.json)。

## 2026-11-19T02:47:27.268861+00:00 第二组固定5000完成；未来绝对读出有进展，控制收益仍未测

none7164001与future7164003均COMPLETED0:0，实际5000更新、308clean训练episodes/4877窗口，共同初始化一致，完整FP32 optimizer/RNG保存及GPU参数/optimizer/RNG/动作读回均通过。future最终376,066,645B checkpoint，H100分配8406秒；current7164002仍RUNNING。统一CPU7164004、容量7164498、clean GPU7164499/7164500/7164501、汇总CPU7164746仍等待依赖，没有新成功率或OOD。

future完整142窗口/71独立验证episodes动作FM0.004338924→0.004304935；实际aux（SmoothL1+cosine，绝对+delta）2.663460→1.851044。绝对读出MSE相对零state参照改善4.5%–7.3%，delta MSE仍未胜零变化。置零参照不能单独证明跨样本语义/动态信息；方向cosine未单独保存，不由总loss反推，不能称全状态无动态信息或已有控制收益。全部5000训练原始标量及固定验证点已CPU整理；4849训练窗口至少有一组有效future教师目标。[实际学习记录](/path/to/Conv_AI/alignment/v94_parallel_predictive_evaluation/learning_future5000/findings.md)。

未来教师真实使用每端点的四帧因果clip，两相机分开编码，未来组平均四端点，非单静态帧伪称视频。按实际before/after计数分离：训练编码86568 clips/907.447记录秒，验证10548/110.526秒；不把总费用当纯训练/纯forward或在线教师费用。未增加训练、换checkpoint或提交OOD，目标仍未达到。[两组完成回执](/path/to/Conv_AI/alignment/v93_parallel_predictive_main/two_completed_arms.json)。

## 2026-11-19T02:23:10.447540+00:00 首组固定5000完成；其余两组继续，尚无新控制结果

无对齐GPU7164001已COMPLETED0:0/1:59:29（1.9914分配GPU小时，含加载/验证/容量扫描，不是纯更新耗时）。实际5000更新覆盖308clean训练episodes/4877不同窗口。最终328,787,134B无损gzip checkpoint保留完整FP32AdamW/RNG；GPU参数、optimizer/RNG及物理动作读回均通过，前16冷重建证明保留。完整142窗口/71独立episodes验证动作FM 0.004338924→0.004306004；不能当clean或OOD收益。

current7164002/future7164003仍RUNNING；统一独立CPU7164004继续等待全部三组完成。容量CPU7164498、clean GPU7164499/7164500/7164501及汇总CPU7164746仍等待依赖；0新增完成rollout、0新OOD、无训练扩步或重跑。旧失败32不续训，所有旧checkpoint/成绩保留。下一步仍是完成已有两组→CPU完整核验/实际容量→严格部署与原20clean/模型；未达成整体OOD接近clean目标。[首组真实回执](/path/to/Conv_AI/alignment/v93_parallel_predictive_main/none_completed.json) · [执行入口](/path/to/Conv_AI/alignment/v94_parallel_predictive_evaluation/README.md)。

## 2026-11-19T01:09:21.318154+00:00 固定5000评测入口CPU完成；clean优先作业等待主训练

三组主训练7164001/7164002/7164003经Slurm仍RUNNING；前1000步完整142窗口/71独立episodes验证已全部完成。动作FM相对共同初始只变+0.342%/−0.125%/+0.109%；不等于clean成功。未来aux降23.5%，但绝对特征MSE相对零state参照仅好0.56%–0.65%，变化预测仍比零变化差1.55%–2.72%，不能把loss下降当有益预测或OOD收益。[实际分析](/path/to/Conv_AI/alignment/v94_parallel_predictive_evaluation/learning_at1000/findings.md)。

v94真实CPU7164473已COMPLETED0:0，跨进程写者/容量/失败租约测试通过；原140-case CPU契约保留。新CPU7164498等待主训练CPU7164004后重新容量准入，GPU7164499/7164500/7164501仅各20clean，等待容量依赖。每项先真实同allocation零动作renderer资格、5000恢复和IPC，再闭环；当前均PENDING，0新增完成rollout。OOD未提交，须先审阅clean；固定5000及140开发案例不改，不使用v3 final选点。本轮没有新训练提交/增加步数，旧失败32不续训。整个目标未完成。[执行入口](/path/to/Conv_AI/alignment/v94_parallel_predictive_evaluation/README.md)。

## 2026-11-19T00:34:47.113162+00:00 新方法三臂资格完成；全部clean数据5000单seed实验已启动

v91真实三臂16更新与独立CPU完成：共同初始化、54次step调用/48保留更新、全参数非零AdamW/RNG重放、去教师动作与reset均通过。原未来GPU忙碌0更新错误536秒保留，仅恢复该项。无新闭环收益声明。[实际资格结果](/path/to/Conv_AI/alignment/v91_parallel_predictive_qualification/findings.md)。

v93 CPU7163930完成数据与400GB容量准入；新none/current/future GPU7164001/7164002/7164003已RUNNING并通过分配H100算术。分别从C0固定5000、预测覆盖308episodes/4877windows（尚未训练完成），前16必须独立精确重现资格并实际冷加载；CPU7164004 afterok。1000为无optimizer分析点，5000为完整恢复点，均新文件无损gzip。旧失败32/旧native不续步。[配置、预算与真实状态](/path/to/Conv_AI/alignment/v93_parallel_predictive_main/README.md)。

Shared实测395.574GB，训练+未来评测+日志保守预留3.95GB后399.524GB<400；不删除旧资产/不改精度/不冻结额外主干。新OOD清单在成绩前锁定5000、旧140开发案例，不称完整/未见Plus。新成功率仍空。本goal turn为progress，整个OOD接近clean目标仍未达到。

## 2026-11-18T23:27:41.914380+00:00 完整策略封装CPU完成；新C0三臂16更新恢复资格已提交

v90 CPU7163309已COMPLETED0:0/29秒，wrapper的真实PredictiveState/显式小native fixture通过，不能当作完整C0Runtime证明。此前v89真实C0模块/GPU+CPU已完成。

基于已完成接口排查和真实梯度证据，仅准入全新C0的none/current/future各16保留更新（另2次第17更新重放），验证完整封装、非零AdamW/RNG恢复及去教师部署。GPU7163410/7163411/7163412及afterok CPU7163413已提交，未算完成。旧32/旧native模型不续步，不自动扩512/5000，不运行新OOD。匹配三臂保留原784路径/动作headLoRA/原video与actionFM，只改视觉loss目标；固定lambda0.1非梯度校准值，全部clean训练，Shared所有资格及atomic峰值合计预留1.95GB。[实际协议与作业](/path/to/Conv_AI/alignment/v91_parallel_predictive_qualification/README.md)。

## 2026-11-18T23:16:34.565602+00:00 新预测读取通道：完整C0零更新核验已完成

修复GPU7163163/CPU7163164均COMPLETED0:0。四个clean窗的四步normalized动作、RNG、action位置逐字节不变，原784memory和9query顺序保留；真实V-JEPA2监督能到预测器/videoLoRA，合成非零残差fixture中action能到预测器。0更新/0rollout/0新增成功率。原新增诊断长度断言错误315GPU秒保留，总本项565GPU秒。[真实结果与限制](/path/to/Conv_AI/alignment/v89_parallel_predictive_reader/findings.md)。

v90完整策略Runtime接入已实现，CPU7163309正在检查wrapper；非零optimizer恢复/部署/训练尚未运行，旧模型不续步，未自动准入大训练。[接入状态](/path/to/Conv_AI/alignment/v90_parallel_predictive_policy/README.md)。本goal turn为progress，整体OOD接近clean目标仍未达到。

## 2026-11-18T23:08:09.779407+00:00 新读取通道C0核验：诊断断言已修正，独立零更新测试在途

原GPU7163066因新增probe写死query长度10而失败（315GPU秒，0更新/rollout）；原native实际为1proprio+8action=9，该行前首窗口采样/RNG/动作位置已精确匹配。原日志/源码/失败保留，未修改策略、reader.py、归一化或位置协议。

新CPU7163137已COMPLETED0:0/17秒，长度9的真实vendor fixture通过；GPU7163163与afterok CPU7163164已提交，将保存未修改native的query长度作为逐层/逐步参考。尚无完整通过或新成功率，训练hold保留。[最小错误范围与真实恢复](/path/to/Conv_AI/alignment/v89_parallel_predictive_reader/execution_native_prefix_v2/README.md)。上一goal turn为progress，本轮修复新增测试并执行独立核验，不把基础设施/诊断失败当策略失败。

## 2026-11-18T22:59:11.059024+00:00 原生接口学习记录补查完成；新读取原型仅做零更新测试

CPU7162941完成：三臂39份旧验证记录/71独立episodes，近未来臂10000的四类教师读出MSE仅改善0.06%–0.20%；C0四clean窗初始噪声方差仅占近未来读出MSE0.28%–0.81%，不支持优先增加噪声采样。没有新训练或rollout，也不把离线10000混入7500控制结果。[真实曲线与证据](/path/to/Conv_AI/alignment/v88_native_alignment_learning/findings.md)。

保留784原路径的独立预测状态action-attention残差原型已CPU7163025通过；完整C0零更新GPU7163066运行、CPU7163069 afterok等待，尚无新训练/控制收益。旧32不续步，训练hold保留；先证明新通道不破坏原采样且有真实教师/动作梯度。[接口与真实状态](/path/to/Conv_AI/alignment/v89_parallel_predictive_reader/README.md)。

## 2026-11-18T22:40:39.242308+00:00 新32-token接口clean排查已完成汇总

完整头512模型的20条clean开发检查已GPU执行/独立CPU核验：**0/20**，全部真实520步超时；20起点输入精确、1300动作chunk finite、counter/RNG正确。原两个0动作guard错误保留并另计，不混入策略失败。无新OOD或续步训练。

同一旧none20k权重32→原生784、零更新clean **5/20→20/20**，仍是定位接口/表示适配的最强证据。旧32只训动作LoRA，不是完整head；新完整头确能下降FM，但512诊断尚未恢复控制，不能据此继续堆步数。保留native784可靠参照，旧失败32不续训，不自动启动新大训练。[完整结论](alignment/v87_input_recovery/clean_diagnosis_conclusion.md) · [20例CSV](/path/to/shared/assets/cosmos_visual_alignment/v87_clean_control/summary_attempt0/rollouts.csv)。

## 2026-11-18T22:27:35.135675+00:00 clean启动输入不匹配：0动作infra错误已诊断并严格恢复

原7162520/7162521在0策略动作前被canonical guard拦截，0有效rollout；不是0/20策略成功。模型部署/IPC通过，原物理初值及postwarmstate精确。零动作probe复现node010-25的RGB漂移，proprio/指令/状态仍一致；node011-28四次全精确，尚未解释其原完整进程失败。

不放宽guard、不改模型/案例/噪声；GPU7162755/7162756已在通过资格的node011-28重做4次精确输入probe后继续恢复，CPU7162757 afterok等待。原失败证据留原处，新observer在原断言前保存实际字段，先作物理动作passthrough验证。尚无新成功率/OOD/训练扩展。[诊断与真实恢复](alignment/v87_input_recovery/README.md)。

## 2026-11-18T22:06:20.845067+00:00 三组512步训练已完成，开始真实clean控制检查

v86三项GPU和CPU7162251均完成，报告CPU7162330完成，1536保留更新/3个完整optimizer checkpoint。验证FM512：joint0.255088、固定输入参考头0.251150、固定输入随机头0.363137；随机头仍在下降，不能称训练失败；联合已追上固定输入，早期退化不能当持续故障。训练池20episodes，未冒称全部308覆盖。

曲线已生成并实际查看。按独立clean验证选择固定输入参考头后，锁定原20个clean开发案例和原协议，GPU7162520/7162521正在执行，CPU7162522 afterok等待；暂无新成功率，无新增OOD或训练续步。[曲线与决定](alignment/v86_stable_input_fit/decision_after512.md) · [真实闭环状态](alignment/v87_clean_control/README.md)。

## 2026-11-18T21:25:05.000463+00:00 模块拆分完成，三组固定输入拟合已启动

v85 GPU7162129/CPU7162139均完成；原0/16端点80项精确重现。固定验证FM：初始化0.582542、头16/其余0为0.625257、头0/其余16为0.768548、全部16为0.779579。非动作组变化更大，仍不能单独归因视频encoder；无新增控制收益证据。

据此v86固定三个条件：joint_reference、fixed_nonhead_reference、fixed_nonhead_random，独立C0、相同clean20训练窗口/20episodes与20验证窗口/10episodes、LR/架构/采样不改；每组预定512更新，完整保留检查点。CPU7162209已通过，GPU7162248/7162249/7162250已RUNNING，CPU7162251 afterok等待。正在运行不计完成，旧模型不续步，大规模对齐训练未启动。[已完成拆分](alignment/v85_component_drift/findings.md) · [正在执行](alignment/v86_stable_input_fit/README.md)。

## 2026-11-18T21:07:29.851091+00:00 真实更新恢复已通过，拟合改善尚未证明

v84 GPU7161932/CPU7161933完成：16保留更新+2次恢复重放；完全重建Runtime后全部参数/非零AdamW/RNG/下一步损失精确一致，Shared保存2.209GB checkpoint。固定独立验证FM0.582542→0.779579（6改善/14变差），已训练16窗口也整体变差。16次不足判断最终学习能力，但不支持直接扩6×512，因此这些仍notrun。

下一项为v85 GPU7162129/CPU7162139固定零更新模块拆分，需重现原0/16端点后分析。0新rollout，无新clean/OOD成功率；旧模型不续步，大训练未启动。[实际报告](alignment/v84_head_fit/qualification_review/findings.md) · [当前执行](alignment/v85_component_drift/README.md)。

## 2026-11-18T20:49:20.040185+00:00 非零优化器恢复与训练能力检查已提交

v84固定clean20训练窗口/20episodes、20验证窗口/10独立episodes。原接口/采样不改，保留对应非action学习率。CPU7161924→GPU7161932→独立CPU7161933按afterok；先16次更新加2次恢复重放，要求重新构建Runtime后参数/optimizer/RNG/下一步损失精确一致。512×6拟合尚planned/notrun，未自动提交。旧模型不续训，大规模对齐训练继续停止。尚无新闭环或OOD结果。[范围、状态和证据](alignment/v84_head_fit/README.md)。

## 2026-11-18T20:35:29.888689+00:00 完整动作头接入检查已完成

两种真实策略接口×参考/随机完整头4条件已GPU7161728/CPU7161729核验：163,548,680头参数可训练，8次参考策略动作输出精确不变，action对full头/reader/videoLoRA梯度非零且finite，原video loss梯度通过；4次whole-policy step0空优化器恢复通过。共同videoLoRA初始化哈希完全一致。原新probe的未配对初始化尝试与失败复验保留，修正全局种子后通过，不改旧实验。

**0训练更新、0新rollout；非零优化器恢复/拟合尚未运行。** 总829GPU秒含原取消/失败尝试。旧32分支不继续加步数；现有native开发OOD仍53.3%/55.0%/56.7%，尚无可信普遍提升或接近clean证据。[实际实现与证据](alignment/v83_policy_head_integration/README.md)。

# 当前结果：完整420条开发评测已完成

UTC 2026-11-18T19:09:07.751792+00:00。全部GPU、主CPU、配对CPU和报告CPU均正常完成；训练保持暂停，项目目标尚未达到。

| 7500更新分支 | Clean | 光照 | 背景 | 传感器 | OOD |
|---|---:|---:|---:|---:|---:|
| 无对齐 | 100.0%（20/20） | 85.0%（34/40） | 25.0%（10/40） | 50.0%（20/40） | 53.3%（64/120） |
| V-JEPA2当前对齐 | 100.0%（20/20） | 87.5%（35/40） | 25.0%（10/40） | 52.5%（21/40） | 55.0%（66/120） |
| V-JEPA2近未来对齐 | 100.0%（20/20） | 90.0%（36/40） | 27.5%（11/40） | 52.5%（21/40） | 56.7%（68/120） |

完整OOD配对：current−none 7胜/5负，+1.67个百分点，任务bootstrap95%描述区间[-1.67,+5.00]；future−none 8胜/4负，+3.33，[-0.83,+8.33]；future−current 8胜/6负，+1.67，[-3.33,+8.33]。区间均跨0，不是跨seed或未见测试的显著性证明。未来分支OOD56.7%距clean100%仍差43.3个百分点，不能称已实现接近clean的鲁棒性。背景仍共同薄弱。

低clean诊断：旧同权重32→原生784输入5/20→20/20，0更新；原动作头仅LoRA而非从头训练。v81完整视频动作条件前向补测已完成：C0/none20k固定4窗口、2episodes、两类噪声下flow/H8/H17/H27及两条动作读取输出全部数值与字节一致，0更新。小范围未发现模式差异，不能外推排除全部错误。

本轮v80计分420条（clean60+OOD360）；所有真实策略失败保留，原guard未放宽，三项0动作基础设施失败归档并严格恢复。v80分配22.469GPU小时含失败/加载/容量检查，不是纯推理耗时；v81独立诊断948GPU秒另记。三组已有10000训练端点保存核验，但评测固定7500；无12500+续训。

[完整中文报告](/path/to/shared/assets/cosmos_visual_alignment/v80_native7500_evaluation/results/final_review/20261118T190310017712Z/findings.md) · [英文图](/path/to/shared/assets/cosmos_visual_alignment/v80_native7500_evaluation/results/final_review/20261118T190310017712Z/success_rates.png) · [全部配对及视频](/path/to/shared/assets/cosmos_visual_alignment/v80_native7500_evaluation/results/paired_analysis/20261118T190030889875Z/case_pairs.csv) · [视频模式补测](alignment/v81_video_mode_audit/README.md) · [动作头训练范围](alignment/clean_interface_diagnosis_20261118/action_head_training_scope.md)

一个训练seed、10任务的已暴露Long/LIBERO10开发子集，非完整Plus或未见final。发布C0见过libero_all，后训练仅308个clean LIBERO10训练episodes，71验证episodes独立，7500端点覆盖7206窗口。Shared≤400GB，旧结果保留，无新训练。

最终英文图已检查可读性，百分比标签只做排版修正，原统计/原报告不改：[PNG](/path/to/shared/assets/cosmos_visual_alignment/v80_native7500_evaluation/results/final_review/20261118T190310017712Z/presentation_v3/success_rates.png)。7500端点保留训练分配时间none3.236h/current3.737h/future3.911h，合计10.883h；含加载验证恢复，按原段GPU类型记录，非硬件归一化或全项目成本。[证据](alignment/v80_native7500_evaluation/final_review/training_costs_7500.json)。

## 2026-11-18T19:43:33.948590+00:00 动作头实现与检查

新接口已实现参考+LoRA、参考+完整微调、随机+完整训练的明确区分。CPU7161197全部通过；完整头实际可训练163,548,680参数，保留原计算dtype/采样协议。GPU7161290零更新检查运行、CPU7161291等待；尚无新策略训练或新OOD结果。[实现与状态](alignment/v82_action_head_contract/README.md)。

## 2026-11-18T20:04:56.389164+00:00 动作头零更新检查最终完成

GPU7161422/CPU7161423均COMPLETED0:0。真实C0/none20k的16组采样动作字节一致；完整163,548,680参数可训练，主体梯度、原精度、8路4步路由与零更新actor恢复通过；随机完整原架构finite前向通过。旧诊断形状断言失败7161290完整归档，不是模型失败。总808GPU秒含失败。0优化器更新、0新rollout；尚未验证完整策略优化器恢复、拟合或收益。训练继续暂停。[实际实现与证据](alignment/v82_action_head_contract/README.md)。

## 2026-11-18T20:12:58.977729+00:00 完整动作头策略接入检查

新增v83接入两种真实策略，明确完整/随机头范围与严格checkpoint合同。CPU7161549运行中，GPU未提交；0更新、0新rollout。本轮不启动训练。[代码与状态](alignment/v83_policy_head_integration/README.md)。
## 2026-11-20 UTC — 新多层完整动作头真实GPU已启动，原三组共同5k验证已齐全

独立v111已通过CPU7180375/7180928，GPU7181030现RUNNING，实际分配H100算术通过，正在准备完整C0；独立CPU7181031等待。新head随机初始化、width160/16blocks、全部6,538,088参数训练，读取H8/H17/H27各784tokens。它是冻结C0读出基线，不是原163Mhead复现，也不是已经完成AGRA/S-VAM集成；尚无GPU16-update、最终训练或clean/OOD成绩。共享新资产上限124,609,408B，保留旧模型与400GB硬上限。[独立执行入口](alignment/v111_scratch_multilayer_head/README.md)。

原生784/action-key三组继续原锁定预算：当前同full142/71episodes step5000动作FM none0.004297896/current0.004314053/future0.004306945，后两者尚未低于匹配基线；不能据辅助KL下降宣布控制收益。新共同5k曲线CPU7181050已提交，仅CPU读已有记录，0新rollout。失败32分支仍停止；v107/v110源码与科学/评测计划不变，旧v3正式3278不重复。[当前完整验证](alignment/v107_action_key_main/training_review/validation_latest.md)。整体OOD接近clean目标未实现。

## 2026-11-20 UTC — fresh-head闭环入口实际CPU8项通过，clean依赖链已提交

v112CPU7181427 COMPLETED0:0/246秒，八项契约通过：真实固定案例/初始输入、原reset、旧实际成功和失败不可重标、final20k排除partial/resource-yield、缓存元数据不当输入、未决lease和missing timing，以及420旧案例实际占用。最大单案例10,484,736B，64MB预留有超过2倍余量。不是GPU部署或控制成功证明。[执行与证据](alignment/v112_fresh_head_evaluation/STATUS.md)。

真实排队链为容量CPU7181586→20条clean GPU7181587→独立CPU7181588，等待head20k/CPU7181031及原v107完成7176964/7178819。OOD未提交；clean18/20阈值提前固定，低于此先诊断，不能换checkpoint来凑成绩。新head同一GPU7181030仍在提取预锁窗口；原三组训练继续，v107/v110源码/协议不变。所有队列状态与未运行结果保持区别，400GB和旧资产保留不变。

## 2026-11-20 UTC — 新多层完整head实际C0 GPU16更新/恢复通过，已开始主训练

GPU7181030实际通过16保留更新及两次回滚17th重放：FP32新head参数/AdamW/RNG精确，全部8reader读2352tokens、原动作0–7位置保留，视频encoder无梯度。5,000不同clean训练窗口/308episodes、142验证窗口/71episodes的三层BF16特征已全部提取，仅RAM48.17GB，不写hidden-state数据集。之后真实head更新已超过200，早期中位约0.135秒/update，峰值GPU分配约7.57GB；不把早期吞吐承诺为最终耗时。[实际GPU证明](alignment/v111_scratch_multilayer_head/GPU16_completed_review.json)。

新head初始随机模型完整142动作FM为1.134600842；当前尚无训练后验证趋势或控制成绩。其视频冻结是明确的读出基线，真实AGRA/S-VAM集成和匹配对齐仍开放。新clean队列仍待final20k/独立CPU及容量；原v107三组和v110协议不变，旧32不续训。整个OOD接近clean目标尚未实现。

## 2026-11-20 UTC — clean资源等待解除，原实验预算完整保留；没有改策略

资源执行补充CPU7182584 COMPLETED0:0/7秒，4项通过；原v112科学计划/8项CPU契约/模型/20案例/位置/归一化/采样/RNG不变。新clean容量CPU7182645只等待head实际20k与CPU7181031，再在主checkpoint写入锁下核对当前Shared+原v107/v110完整剩余3.503GB预算+85–90MBclean+5MB安全≤400GB。GPU7182646→原汇总7181588已真实排队。旧两个PENDING7181586/7181587取消0秒，元数据/取消回执保留，没有停训练或删旧结果。[执行补充](alignment/v112_fresh_head_evaluation/early_clean/README.md)。

新动作头15k完整验证FM0.070086516，较10k0.065345683回升约7.3%，因此不能说持续单调改善或靠继续加步数保证收益。保持已锁20k最终点，先取得真实clean。原三组继续运行，尚无新控制成绩；OOD仍需clean阈值/AIreview/新容量门槛，不由资源调整自动启动。

## 2026-11-20 UTC — 新head20k/GPU/CPU/完整恢复完成；clean首次CUDA0动作失败已真实恢复排队

GPU7181030 COMPLETED0:0/5079秒=1.410833H100小时（含stage/cache/train/val/save），CPU7181031 COMPLETED0:0/96秒。完整FP32参数/AdamW/RNG checkpoint71,197,715B，参数/optimizer/RNG/物理动作恢复精确。5000实际窗口/308train episodes，独立142/71val；640000windowexposures与2560000noise evaluations不是独立示范。完整val10k0.065345683→15k0.070086516→20k0.070303865，末1000训练mean0.024181765，不能凭train下降自动加步数。[完整曲线与记录](alignment/v111_scratch_multilayer_head/learning_progress.md)。

资源CPU7182645已134秒COMPLETED：Shared396810657792B，加原三组/v110完整剩余3094470080B、自身89872128B、5MB安全预留后不超400GB。clean7182646因CUDAinit失败16秒终止，未stageC0/未执行动作/无rollout；节点01128为已观察失败节点，脚本提交未沿用训练排除项。现只改提交排除项，同原科学/20案例/model recovery7183061已实际提交，汇总7181588依赖已更新。原错误/终态保留，不是policy失败；不碰其他项目作业。三组主训练继续，OOD仍未运行，目标未达成。

## 2026-11-20 UTC — 三组共同10k实测；H200零动作物理哈希失败保留，返回原H100评测

完整142/71验证同10k动作FM为none0.004303638/current0.004345841/future0.004341395；两对齐未优于基线，自身辅助目标降约9.322%/6.837%不等于控制改善。预算/teacher/head/LR/lambda/选点规则不变。[真实学习进度](alignment/v107_action_key_main/learning_progress.md)。

同一clean恢复7183061放宽资源后实际分到H200，CUDA/device检查和159.15秒C0stage通过，但strictreset首例仅完整simstatehash不一致，图像/proprio/instruction全相同。float64状态123数中73数不同，最大差1.919e-14；FAILED1:0/483秒，0策略动作。未隔离CPU或GPU原因，不放松guard，不计policy失败。原状态/NPZ/差异/日志保留后，同20案例/final20k/H1008462恢复7183545已真实提交，汇总7181588依赖已更新。原三组继续，仍无新clean/OOD成绩。[失败与恢复](alignment/v112_fresh_head_evaluation/STATUS.md)。


## 2026-11-20T02:44 UTC：完整新动作头后期验证分解已完成，仍先等有效clean

CPU读取现有四checkpoint全部142窗/71episodes，10k→20k有81窗口改善、61变差，episode35改善/36变差、任务3改善/7变差；均值回升7.59%，并非所有样本全面退化，也不支持自动加步数。保留全部三组配对及来源SHA，不改final20k部署选择。[实际分析](alignment/v111_scratch_multilayer_head/learning_review/late_validation/findings.md)。

clean7183545实时仍PENDING用户GPU分钟额度，三组原生784主作业实际RUNNING；无新增训练/rollout/成功率。旧32不续训，原正式结果不改，OOD接近clean目标仍未实现。

## 2026-11-20T03:04 UTC：新完整多层动作头clean真实完成18/20，已提交固定OOD

GPU7183545 COMPLETED0:0/941秒、独立CPU7181588 COMPLETED0:0/7秒；四次严格初始状态、完整FP32head恢复、全部8reader×4steps、原动作位置和IPC全部通过。20条有效clean18成功/2真实520超时，不重跑。新头90%低于原生基线100%，不同架构/冻结/曝光/LR，不归因alignment。[实际报告与逐案例](alignment/v112_fresh_head_evaluation/clean_findings.md)。

按事先18/20门槛，AI完成真实结果检查后提交容量7184128→OOD数组7184129_[0-5%1]→CPU7184130。仍PENDING，等待既有mainCPU完成后重新核对400GB与v110存储预留；不是OOD完成。120为40光照/40背景/40噪声暴露开发子集，不是完整Plus/未见final。无新训练步数，旧32停止；AGRA/SVAM实际接入和显著OOD收益仍未完成。

## 2026-11-20T03:27 UTC 独立评测范围审计

核对 31 份协议或结果与 2,519 官方 Long 变体。一个任务的四个光照变体均已见于记录。CPU7184498 实际加载全部 312 个官方物体布局状态，173 个与基础任务状态维度不同。扩展视觉评测范围时必须使用官方变体状态及对应一致性检查。本轮只读旧数据，未产生新的成功率。三组训练继续，固定 OOD 仍待训练与容量门槛。 [结果与来源](alignment/evaluation_exposure/README.md)

## 2026-11-20T03:50 UTC 多层动作头 H17 分组对齐接入通过 CPU

v113 新实验对动作实际读取的 H17 使用 rank-16 残差适配器，把真实 DINOv2 教师以 0 和 [2,4,6,8] 对应两个槽。CPU7184881 小型完整动作头恢复、未来隔离和梯度通过。CPU7184885 真实训练与隔离验证帧均生成有效目标。完整 C0 的 GPU 验证尚未获 Slurm 接收，回执为 QOSMaxSubmitJobPerUserLimit。未启动这组新策略训练或评测。原同预算三组最新共同小型验证为 14k，固定 OOD 仍在排队。 [实验说明](alignment/v113_grouped_patch_alignment/README.md)

## 2026-11-20T03:55 UTC 分组 H17 完整 C0 检查已提交

GPU7185146 已获 Slurm 接收，当前等待用户 GPU 运行分钟额度。只使用真实 clean 窗口进行完整前向、教师梯度和恢复检查，只有作业实际完成才记录结果。固定 OOD 队列与三组 20k 主训练继续。 [作业回执](alignment/v113_grouped_patch_alignment/jobs.json)

## 2026-11-20T04:03 UTC H17 分组对齐完整 C0 检查通过

H200 GPU7185146 真正完成274秒。真实 clean 窗口的初始动作、对齐梯度、动作干预、恢复重放和移除投影头均通过，0保留更新、0闭环。原生主训练仍运行，固定OOD仍待全部主训练和容量核验。 [实测结果](alignment/v113_grouped_patch_alignment/GPU_7185146/completed.json)
## 2026-11-20 07:12 UTC 原生接口开发进展

- 4 步重规划完成 40 个配对开发案例。相对 8 步基线，clean 10/10 持平，OOD 从 16/30 降到 13/30，背景纹理从 4/10 降到 2/10。保留 8 步参考。 [逐案例和核验](alignment/v115_replan4/results/summary.json)
- AGRA 分组 patch 的首个 Plus 分片独立核验 20 个有效配对，对照 6/20、对齐组 2/20，4 个净损失在光照类。其余 100 个配对待完成。下一已提交分片在 PENDING 时从 3.5 小时调整至 1 小时申请，其 20 个案例与原仿真步数保留。 [配对进度](alignment/v113_grouped_patch_alignment/closed_loop/matched_ood_progress.json) · [排期回执](alignment/v113_grouped_patch_alignment/shard2_pending_walltime_observation.json)
- 双视角 DINOv2 空间对齐在完整 clean 验证集的 2,500 步动作 FM 为 0.008181，对照为 0.004309。142 个验证窗口中 135 个更差，关系对齐 MSE 同期从 0.121726 降到 0.059534。仍无该分支的闭环成绩。 [逐窗对照](alignment/v114_dino_spatial_relation/observed_full_validation.json)
- 腕部对齐 GPU 7187863 仍待 Slurm GPU 运行分钟额度，首段时限由 10 小时调整为 4 小时。CPU 7188234 已真实提交，在首段正常退出后验证全状态恢复凭证并申请余下更新。独立核验 7187864 等完整训练结束，原 20,000 步及评测清单保持。旧 32-token 和独立新动作头没有新增训练。 [实际作业依赖](alignment/v117_wrist_spatial/segmented_allocation.json)

补记。原生无对齐 Plus 首片 7188098_0 已在 H100 运行。双视角 DINOv2 的完整 5,000 步验证 action FM 为 0.007450，对照为 0.004298；对齐目标误差继续下降，闭环成绩待实测。 [验证数据](alignment/v114_dino_spatial_relation/observed_full_validation.json)

## 2026-11-20 按视角去均值诊断与原生对照推进

复核三套完成的 native 5k 策略。背景纹理在 27/40 案例中全部失败，任选已成功策略也只能覆盖 13/40，三类 OOD 合计最多覆盖 75/120。新的空间特征去均值诊断固定使用 120 对已曝光开发观察，已在 CPU 分配 7188094.0 执行。模型冻结，观察只读，无策略更新和新 rollout。 [诊断入口与实测覆盖](alignment/v118_centered_spatial/README.md)

双视角 DINOv2 5,000 步的 90,946,704 B checkpoint 已真实保存，参数、优化器、RNG 和物理动作恢复精确。原生 Plus 20k 对照已有已执行案例，AGRA 的第二个分片已启动。腕部 20k 首段仍排队。 [保存回执](alignment/v114_dino_spatial_relation/RUN_7186688/milestone_05000_receipt.json) · [原生 Plus 核验](alignment/v110_key_selected_evaluation/observed_partial_ood.json)

去均值教师 CPU 7188094.0 已正常完成全部 120 对。背景纹理的归一化空间关系变化中位数，腕部由 0.598 升至 0.761，外部由 0.803 升至 0.939。两个视角都没有一例改善，淘汰整图去均值候选，未做 GPU 训练。原生无对齐 20k 的首片实际 16/20，旧 5k 同清单 18/20，两条损失都为背景。当前对齐首片在零动作时因严格渲染预检失败，新调度 7188543 已启动，保留 20 条已计分案例。 [教师实测](alignment/v118_centered_spatial/CPU_7188094.json) · [评测恢复](alignment/v110_key_selected_evaluation/ood_recovery_progress.json)

## 2026-11-20 clean 示范的腕部局部变化对齐

新目标只在 clean 教师损失中对局部变化大的腕部 patch 重新加权，保留原生动作输入。5 项 CPU 契约通过。完整 C0 的 H100 任务 7188629 在模型加载前 CUDA 初始化失败。CPU 步骤 7188094.1 已启动，等待名额在已验证节点重试相同方案，尚无新模型训练或闭环结果。 [实验和恢复](alignment/v119_wrist_change/README.md)

AGRA 第二片已开始计分，首条噪声案例实际耗时 507.27 秒。PACE 拒绝用户延长该运行中分片的时限，保留原作业和计分案例继续运行。 [时限调整回执](alignment/v113_grouped_patch_alignment/shard2_running_walltime_check.json)

备用 H100 7188704 已正常完成全量 C0 资格检查。加权目标在 8 个锁定 clean 窗口中对腕部 H17 生效并到达共享视频 LoRA，动作路径与教师断开，完整恢复后下一更新精确。两个腕部目标的初始化梯度与动作梯度都接近正交，当前没有证明加权有优化或控制优势。0 保留更新，0 新 rollout。 [实测和核验](alignment/v119_wrist_change/qualification_verified.json)

## 2026-11-20 加权腕部正式训练准入

同 C0、同 clean 样本顺序、同验证清单固定到 20,000 步，在 5,000 与 20,000 步同均匀腕部对照比较。实测共享盘及全部训练预留合计 399,759,806,118 B。CPU 7188094.2 已提交第一段 GPU 7189062，仍待 PACE 运行额度。闭环的 20 clean 和 120 个 Plus 曝光开发案例已锁定，权重均未齐。 [训练入口](alignment/v119_wrist_change/README.md)

当前对齐 Plus 恢复通过严格渲染预检，首个实际快照的 10 个相同案例与无对齐各成功 8 个。未来对齐的首 2 个已核验配对两边均成功。AGRA 第二片无对齐对照 20 个已核验有效案例全部失败，包含 8 光照、4 背景、8 噪声。对应对齐分片已提交，当前不汇报配对收益。 [原生配对进度](alignment/v110_key_selected_evaluation/matched_selected_progress.json) · [AGRA 独立结果](alignment/v113_grouped_patch_alignment/closed_loop/control_shard2_independent.json)

原生当前对齐首片全部完成，逐例与无对齐一致，各 16/20。恢复 v37 两对历史 checkpoint 的硬链接后回收 4,099,639,808 B 重复块，原始路径和期望哈希核对通过。完整扫描用量 390,638,280,704 B。加权训练提交状态仍为 PENDING，当前没有其已执行训练步或成绩。 [容量及原始路径核验](alignment/storage_duplicate_inventory_20261119/v37_checkpoint_aliases_7188543.json)

## 2026-11-20 腕部分支固定步数评测监控

CPU 7188543.2 已实际运行，最终版本核对 140 个固定案例、精确 checkpoint 的历史结果复用和零动作失败重试保护。当前在等加权与均匀 5k／20k 权重。计分前另行实测容量和 H100 部署，当前新评测运行数为零。Slurm 已允许两个仍排队的训练使用至少 2.5 小时的回填空档，各自原最大值与更新预算保持。 [实际评测监控](alignment/v119_wrist_change/paired_eval/dispatch.json) · [Slurm 时限回执](alignment/v119_wrist_change/pending_wrist_backfill.json)

## 2026-11-20 腕部加权实测与第二片 Plus

CPU 7188543.3 正常完成 8 个 clean 窗的教师加权诊断。高权重区域与局部 RGB 变化最大的四分之一区域中位重叠 57.1%；外围占全部网格 49.0%，高权重区域外围中位比为 41.8%。这一结果只约束教师权重，未产生新策略分数。双视角 DINOv2 的 8k 短验证在 17/20 窗动作 FM 更高（均值 0.003611，原生 0.001884）。 [位置回执](alignment/v119_wrist_change/patch_weights_audit_7188543_3.json) · [短验证](alignment/v114_dino_spatial_relation/observed_short_validation.json)

选点原生当前对齐第二片 7189318_7 已启动。无对齐第二片 7189148_1 从固定节点不可用转至已实际通过同协议的节点，保持同一 Job ID、checkpoint 和案例，后续仍待 PACE 运行时长额度。 [实际放置回执](alignment/v110_key_selected_evaluation/shard2_none_pending_placement.json)

## 2026-11-20 第二片配对与备用 GPU 验收

无对齐第二片 7189148_1 已获 H100，与当前对齐 7189318_7 均在实际运行。已有 4／8 步重规划动作逐例核对已完成，OOD 单次边界跳变较小的 4 步分支依然失分，当前证据不足以把它归因于边界跳变。备用 L40S 测试 7189552 已在既有权限下提交，四个已曝光案例用于核对严格初态和首动作哈希，0 新计分。 [L40S 验收入口](alignment/v120_l40s_portability/README.md) · [动作诊断](alignment/v115_replan4/results/action_jumps_descriptive.json)

## 2026-11-20 同步 checkpoint 偏移和 clean 插值

双视角对齐和无对齐的实际 5k checkpoint 已在 CPU 7188094.3 核验并比较。视频第 0–17 层 LoRA 的有效更新范数之比为 9.91；共同 C0、308 episodes 和 4,877 个训练窗已核对。新 H100 7189668 已提交，在原有隔离 clean 窗口筛选两个已训练端点的参数插值，选点不读取 Plus。L40S 7189552 已通过模型加载并处于实际初态验收。当前未生成新插值策略分数。 [权重偏移](alignment/v114_dino_spatial_relation/adapter_drift_5000.json) · [插值筛选](alignment/v121_adapter_interpolation/README.md)

L40S 7189552 实际完成。四例 RGB、proprio、指令逐字节相同，物理状态及每例首段动作哈希均不完全相同。独立量化的物理状态最大偏差为 1.92e-14，动作 RMS 偏差为 0.00047–0.00093。保留原 H100 评分协议，L40S 计分为零。 [差异证据](alignment/v120_l40s_portability/independent_portability_audit.json)

当前对齐与无对齐的已完成同案例计数从 20 增至 21，两边仍为 16/21，新增的同起点噪声案例两边均失败。新的插值算子 CPU 检查通过，实际筛选仍等待 H100。 [原生配对](alignment/v110_key_selected_evaluation/matched_selected_progress.json) · [插值算子检查](alignment/v121_adapter_interpolation/CPU_contract.json)

## 2026-11-20 clean 插值筛选完成

H100 7189668 完成 6 个固定插值点，两个端点在 142 个 clean 验证窗均精确复现。锁定规则选择 α=0.25，动作 FM 从原生 0.004297896 到 0.004371798（+1.72%）。CPU 7188094.4 核对原生端点与已有原生 5k 的 336 个张量完全一致，7188094.6 重新验证已有 20 clean 和 120 Plus 原始 rollout。闭环调度 7188543.4 已实际启动，容量通过后先跑 clean 再跑固定 Plus 分片，复用对照仍需通过 H100 首段动作重放。筛选不使用 Plus，新增训练更新与新评分 rollout 均为零。 [筛选及候选](alignment/v121_adapter_interpolation/README.md) · [已有基线复核](alignment/v121_adapter_interpolation/historical_audit.json)

当前对齐原生第二片 7189318_7 已正常结束，仍需等无对齐对应片全部完成。最近完成的 32 个当前对齐配对双方各 20 个成功，未来对齐的 20 个配对双方各 16 个成功。重训紧凑头的 AGRA 式补丁组已独立核验 32 个配对，暂为 2/32 对 6/32。均为部分开发结果。独立的腕部 DINO 对齐训练 7187863 已取得 H100，完成了当前作业的 C0 本地验收。 [原生配对](alignment/v110_key_selected_evaluation/matched_selected_progress.json) · [补丁组配对](alignment/v113_grouped_patch_alignment/closed_loop/matched_ood_progress.json)

无对齐第二片 7189148_1 也已正常结束。已复核前 40 个当前对齐配对，按 clean 验证各自选点的当前对齐为 22/40，无对齐 25/40。新增三个配对损失是两个光照案例和一个图像噪声案例。未来对齐尚为 16/20 对 16/20。第三片已有作业实际在运行，完整 120 例仍未结束。 [独立配对进度](alignment/v110_key_selected_evaluation/matched_selected_progress.json)

插值候选容量和固定案例清单均已验收。共享盘实测加预留为 398,932,883,750 B，首个 20 例 clean 分片 H100 7190059 已提交。累计 120 例 Plus 在同一调度链，等待 clean 分片独立核验。均匀及变化加权腕部 DINO 训练 7187863 和 7189062 均已获得 H100。 [候选容量](alignment/v121_adapter_interpolation/evaluation/capacity.json) · [实际提交回执](alignment/v121_adapter_interpolation/evaluation/dispatch.json)

## 2026-11-20 视频侧有效权重合并与插值闭环启动

CPU 7188094.8 实际核验 rank 8 视频侧合并。全部 112 个动作头和多层读取张量等于原生 5k。α=0.25 时，第 0–17 层直接因子插值相对目标有效权重的误差为 62.88%，低秩有效合并为 3.43%。H100 7190137 已开始跑固定 clean 筛选，比较同动作头、同训练端点的两种视频合并算法。 [新合并结果与方案](alignment/v122_effective_video_merge/README.md)

原插值 7190059 已运行，原生参照在两 clean、两 Plus 固定起点的首段动作哈希全部精确复现，候选已开始实际执行 clean；完整 clean 和 Plus 成绩待测。两条腕部训练均已执行优化器更新。双视角 DINO 的固定 142 窗口从 5k 到 10k 辅助误差降 34.6%，同时动作 FM 升 15.9%；10k 时 136/142 窗口的动作误差高于同更新数的原生对照。 [首段动作复现](alignment/v121_adapter_interpolation/evaluation/shard0/GPU_7190059/reference_parity.json) · [双视角同窗验证](alignment/v114_dino_spatial_relation/matched_full_validation_5000_10000.json)

AGRA 式紧凑动作头暂有 40 个完整 Plus 配对，对齐 2/40、同结构对照 6/40。原生无对齐第三片的渲染预检 7190046 未执行策略动作，实际状态和 proprio 一致但双相机像素不同，原调度链已按同样清单安排 7190062。两次相同节点相同 Slurm 卡位均显示该类图像差异，其他已验收卡位的原始帧完全匹配。因果来源尚未隔离，预检规则保持。 [独立配对](alignment/v113_grouped_patch_alignment/closed_loop/matched_ood_progress.json) · [相机差异记录](alignment/v120_l40s_portability/h100_repeated_render_differences.json)

原插值 7190059 完成 20 条 clean，独立 CPU 7190296 核验候选与原生 5k 对照均为 20/20。首个 Plus 分片 7190301 在执行任何策略动作前因相机预检失败，完整记录保留，CPU 7190333 已提交安全重试。原生第三片第二次 GPU 7190062 和 AGRA 对照 7190081 也在零动作预检退出，恢复进程归档失败记录，并对同一模型/分片提交 7190317 和 7190318。两作业当前获 H100，未重复已有效 rollout。腕部训练和评测控制器重新附着已有作业，未重启 GPU 训练。 [原插值独立 clean 结果](alignment/v121_adapter_interpolation/evaluation/verified_shard0.json) · [原生恢复](alignment/v122_effective_video_merge/native_recovery.json) · [补丁对照恢复](alignment/v122_effective_video_merge/patch_recovery.json)

新视频侧有效权重合并完成 clean 筛选，固定规则选择 α=0.25，动作 FM 0.004384098，较原生 0.004297896 高 2.01%。保持动作头不变的同 α 因子混合为 0.004316684。筛选不使用 Plus，评测 CPU 7190297 正实测共享容量并接续预锁 20 clean、120 已曝光 Plus 案例。 [完整七点结果](alignment/v122_effective_video_merge/GPU_7190137/completed.json)

新合并共享容量实测加上全部预留为 399,538,175,910 B，低于 400 GB。固定 clean 首片 GPU 7190336 已提交，等待资源后跑 20 例，验收后接 120 个 Plus 开发案例。原插值首片 Plus 已按同权重与案例由 7190333 重新提交到既有验收节点，GPU 7190343。尚未计入任何新 Plus 成功率。 [新权重闭环容量](alignment/v122_effective_video_merge/evaluation/capacity.json) · [新权重闭环调度](alignment/v122_effective_video_merge/evaluation/dispatch.json) · [原插值恢复记录](alignment/v121_adapter_interpolation/evaluation/dispatch.json)

## 2026-11-20 首片 Plus 与动作保护梯度

原插值 7190343 完成首 20 个固定 Plus 案例。候选 17/20，原生 5k 对照 18/20，唯一变差为背景 `plus_t01_c1_v0_i08`。下一片 7190465 原节点不可用，在零动作阶段保持同一 Job ID 改到已验收 H100，现已 RUNNING。 [独立配对](alignment/v121_adapter_interpolation/evaluation/verified_shard1.json)

视频侧合并首个 7190336 在分片租约命名检查退出。CPU 7190397 归档旧清单和 0 动作错误，检查修正的租约名称，再提交不改候选配方或案例的 7190399。修复后模型权重哈希、原生首动作复现、渲染与 IPC 通过，clean 正在计分。补丁对照 7190318 的恢复也曾因遗留空目录在零动作时退出，原目录与失败日志保留后由 7190390 继续。 [新合并调度](alignment/v122_effective_video_merge/evaluation/dispatch.json) · [补丁预检恢复](alignment/v122_effective_video_merge/patch_recovery.json)

H100 7190379 完成四个真实端点各 20 个 clean 窗口的 LoRA 梯度诊断。双视角对齐 5k／10k 的 Adam 度量冲突分别为 16/20、13/20，匹配原生端点均为 9/20。独立复算 4,640 个方向与幅度约束。H100 7190464 正运行四组、每组 64 次 matched clean 更新，区分移除辅助、原方向、只限范数、范数加投影。仅保留验证与实际更新日志。 [梯度与实验](alignment/v123_action_protected_alignment/README.md) · [一阶方向复算](alignment/v123_action_protected_alignment/first_order_action_direction.json)

已对两份历史原生 10k checkpoint 逐字节核验并恢复原硬链接。原文件名和 SHA 保持，释放 2,049,641,472 B，实际共享盘扫描为 389,175,904,256 B。 [容量与原文件核验](alignment/storage_duplicate_inventory_20261119/v37_checkpoint_aliases_7190298.json)

视频侧有效权重合并修复后，7190399 完成 20 次 clean；独立配对候选和原生均 20/20。首片 Plus 7190531 已获 H100，当前仍无该候选的 OOD 得分。一阶分析显示，双视角对齐 5k 和 10k 各有 3/20 与 1/20 窗口，仅因原辅助梯度加入就把上游视频 LoRA 对动作的预测下降翻为预测上升；只限幅和限幅加投影都消除了这些翻转。这个计算只适用于冻结二阶矩的一阶方向，实际训练上的比较仍在运行。 [视频侧 clean 结果](alignment/v122_effective_video_merge/evaluation/verified_shard0.json) · [一阶结果](alignment/v123_action_protected_alignment/first_order_action_direction.json)

## 2026-11-20 动作保护续训与未来噪声共识

四组短更新全部完成并通过独立记录核对。原辅助梯度的 clean 动作 FM 为 0.003227，只限幅为 0.003112，限幅加投影为 0.003136；仅动作和视频为 0.003057。两种限制均保留空间目标，但短 clean 结果未显示投影优于单独限幅。固定两长训从同一个对齐 5k 状态各做 5,000 次新 clean-only 更新，现均达到第一百步。容量实测加预留为 399,439,491,366 B。直接 clean 和 Plus 控制器首次独立提交因 PACE 用户作业数上限被拒，已分配 CPU 7190693 的等待步骤持续尝试提交。 [四组结果及两长训](alignment/v123_action_protected_alignment/README.md) · [评测控制器队列](alignment/v123_action_protected_alignment/development_controller_queue.json)

新 v124 推理在原生单个 checkpoint 上分别采样三个未来视频噪声，动作采样种子保持原式，选取一个完整的中心动作块。H100 7190617 完成 142 个 clean 窗口，动作 MAE 为 0.011808 对 0.011981，通过预锁 clean 门槛；单次规划中位 0.758 秒对 0.254 秒。无训练更新。全量固定 20 clean + 120 Plus 的控制器已在现有 CPU 资源开始容量准入，评测尚无成绩。 [真实筛选及部署合同](alignment/v124_future_noise_medoid/README.md)

视频侧合并 7190531 零动作预检失败存档，7190640 恢复后实际执行，当前完成的配对继续独立核对。原全模型插值的下一片仍在执行。两种合并暂无完整 120 个 Plus 开发案例成绩。 [恢复证据](alignment/v122_effective_video_merge/evaluation/dispatch.json) · [阶段性配对](alignment/v122_effective_video_merge/independent_combined_plus_progress.json)

7190640 已完成且独立核验视频侧合并首 20 个 Plus。原生 18/20，视频侧合并 18/20，逐例结果完全一致。相同首批全模型插值为 17/20。共识方法固定闭环正式准入，实测加预留 399,932,854,758 B，第一片 clean H100 7190849 已提交。真实长训两臂均已超过累计 5,200 步，继续执行 5,000 次新更新的预算。 [视频侧 Plus 独立核验](alignment/v122_effective_video_merge/evaluation/verified_shard1.json) · [共识评测调度](alignment/v124_future_noise_medoid/development/dispatch.json)


## 2026-11-20 旧 32-token clean 回归复核

CPU 逐条核对八个设置的 160 份已完成 clean rollout 和 6,451 个动作块日志。配对起点与每次重规划种子一致，计分失败均到 520 步上限。旧 32-token 三组共同失败 7 例。同一无对齐 20k checkpoint 恢复原生 784 输入，零更新由 5/20 到 20/20，15 例败转胜，亦完成上述 7 例。旧分支只训练发布动作头的 475,136 个 Q/V LoRA 参数。另一个从头训练的多层动作头 clean 18/20、Plus 开发 20/120，验证动作 loss 在 10k 到 20k 回升。留用原生 784 及发布动作专家为参照。本次新增训练更新、GPU 作业和 rollout 均为零。[完整诊断与证据](alignment/clean_interface_diagnosis_20261118/verified_clean_regression_20261120.md)

进一步核对实际保存的命令。还原评测中的二值夹爪符号后，160 条 rollout 的 6,346 个完整动作块全部与规划端哈希一致，含旧 32-token 三组的 3,094 个完整块。另有 105 个因提前成功只保存前缀的尾块，无法做完整哈希核对。本次只用 CPU 复核，旧 32-token 和独立新头未续训。[逐组统计](alignment/clean_interface_diagnosis_20261118/executed_chunk_integrity_20261120.json)

## 2026-11-20 原生接口方案的 Plus 闭环推进

全模型插值已独立验收 60 个固定 Plus 开发案例，37/60 对原生 38/60。背景 11/20 对 9/20，光照 16/20 对 18/20，传感器噪声 10/20 对 11/20。两者 clean 均 20/20。视频侧合并已独立验收首片 18/20 对 18/20，后续以分片完成回执为准。未来噪声共识 clean 与原生均 20/20，首个 Plus 作业 7191082 在零动作时因缺少本地 MagickWand 环境退出。保留原作业、失败目录和租约历史，在 CPU 通过真实运动模糊检查后恢复同一批案例；7191268 已取得 H100。动作保护组与单限幅组从相同对齐 5k 出发，均已超过累计 6,400 步。其后续渲染入口在评测计划锁定前补齐相同依赖。[独立配对](alignment/v125_plus_glass_replay/verified_plus_progress_20261120.json) · [等价恢复](alignment/v124_future_noise_medoid/development/magick_environment_recovery.json)

真实玻璃模糊等级 8 的 520 步历史轨迹通过 531 次 RGB 和随机数状态逐字节验证。H100 同帧算子中位从 0.857 秒降至 0.0101 秒，独立原生 IPC 回放的初始观测、执行动作及终止完全相同。等级 1 用另一条历史成功轨迹独立核验。该回放工作无新增策略分数，旧模型、评测协议与成绩继续保留。另依据历史合约复原内容相同的旧 5k checkpoint 硬链接，保留两个原文件名及哈希，释放 2,049,511,936 B。[回放证据](alignment/v125_plus_glass_replay/README.md) · [旧权重核验](alignment/storage_duplicate_inventory_20261119/v6_historical_05000_alias_7190693.6.json)

更新。视频侧权重合并第二片已结束并独立验收，前 40 个 Plus 累计 27/40 对 27/40，其中一个噪声案例改善、一个光照案例退化。两档玻璃模糊均完成逐帧核验。另一条等级 1 的 236 步历史成功轨迹在原生 IPC 上逐帧保持 247 次 RGB 和 RNG 精确相同，算子中位 1.329 秒降到 0.00763 秒。四个玻璃模糊案例合计占旧 120 个开发案例的 33.88% 墙钟时间。[最新配对](alignment/v125_plus_glass_replay/verified_plus_progress_20261120.json) · [等级 1 实际证据](alignment/v125_plus_glass_replay/SEVERITY1_7191153/completed.json)

## 2026-11-20 Clean-only 未来噪声一致性与同案例闭环

全模型插值完成 80 个配对 Plus，为 48/80 对原生 47/80，7 条改善、6 条退化。仅合并视频侧权重完成 60 个配对，为 37/60 对原生 38/60。共识法继续真实运行，首片以独立完整验收为准。旧 32-token 和独立新动作头仍停在既有权重。[验收分片汇总](alignment/v125_plus_glass_replay/verified_plus_progress_20261120.json)

新 v126 采用相同 clean 观察和实际动作速度读出，标准动作／视频目标对照增加一个只比较未来噪声变动的辅助项。首个预检 7191404 在零次更新时发现原视频随机种子同时决定当前 VAE posterior 和未来噪声；旧共识的机制描述已按实际范围补充。新实现共享同一当前 latent，只重新抽样未来未观察槽。固定对照 H100 7191518 已启动，CPU 验收和后续评测控制器已运行。独立准入通过才会提交两臂各 5,000 新更新，均覆盖全部 308 个 clean 训练 demonstrations；用 71 个隔离 clean 验证 episodes 选点，并直接跑固定 LIBERO-Plus 开发集。新增训练和评分以实际完成记录为准。[v126 方案和实际状态](alignment/v126_future_noise_consistency/README.md)

两档等价玻璃模糊加速的启用合同已锁定，快速原生 IPC 回放 7191534 已提交。只有实际验收并锁在新评分计划中才启用，当前已锁的计分作业保持原始渲染。[固定渲染合同](alignment/v125_plus_glass_replay/production_renderer_contract.json)

实测补充。共识法首片 Plus 18/20 对 18/20，逐例完全一致。第二片 H100 7191583 已实际运行。新等价渲染入口 H100 7191534 完成同一原生 IPC 进程内两条历史轨迹的快速回放，终止结果精确。v126 H100 7191518 完成两臂各 32 更新和精确恢复，当前观察 latent 保持逐字节相同，未来噪声变化影响动作速度，辅助梯度到 video LoRA。20 个 clean 验证窗口的采样动作 MAE 为一致性 0.012364、匹配对照 0.012369。速度分歧 MSE 为 0.001693 对 0.001494，一致性组暂时更高。实际全量训练及 Plus 计分仍以各自回执为准。[v126 实测](alignment/v126_future_noise_consistency/GPU_7191518/completed.json) · [共识首片](alignment/v124_future_noise_medoid/development/verified_shard1.json)

v126 独立 clean 准入通过，共享空间加全部已计预留为 399,328,915,686 B，低于 400 GB。两组各 5,000 次全量 clean 更新已实际提交，匹配 FM 为 7191645，未来噪声一致性为 7191646，写入时均为 Slurm PENDING。固定 20 clean 与 120 Plus 的直接评测控制器正在等两组真实训练结论，不提前计分。[实际训练调度](alignment/v126_future_noise_consistency/production/dispatch.json) · [直接评测调度](alignment/v126_future_noise_consistency/development/dispatch.json)

## 2026-11-20 腕部 clean 位移监督及长训恢复

新 v127 CPU 实测 clean 308 训练 episodes／71 持出 episodes，目标是当前末端坐标下未来四个时距的实际 XYZ 位移。H100 7191742 完成匹配 48＋48 次更新及精确恢复，腕部当前／未来 H17 和共享 video LoRA 有梯度，外部 H17 直接梯度为零。20 个 clean 验证窗口几何 MSE 为对齐 0.21371、只训读出 0.21429。读出单独已可学到大部分目标，暂未看到值得宣称的控制收益。历史原生无对齐对照逐步核对 48 条动作／视频训练损失均相同，10k checkpoint 已验证，尚未有该步数同方案 Plus 对照。[v127 实测](alignment/v127_egocentric_geometry/README.md)

v126 未来噪声一致性与匹配 FM 均已实际恢复 5k 并执行新训练。两作业的回填下限从 4 小时调整为 3 小时 15 分钟，最大作业时长和 5,000 次更新预算保持。[排期回执](alignment/v126_future_noise_consistency/production/placement_backfill.json)

动作保护与单限幅的 7,500 步 142 窗验证动作 FM 为 0.005784 对 0.005818。单限幅的原作业在权重写入后的源码路径解析环节退出，已核验存档 7,500 步的参数、优化器、RNG 和历史日志，提交 7191905 从该点恢复。动作保护原 GPU 通过 7,500 步真实恢复。全模型插值已验收 100 个 Plus，63/100 对 63/100；视频侧合并已验收 80 个，47/80 对 47/80。共识仍为首片 18/20 对 18/20。旧 32-token 未续训。[限幅恢复](alignment/v123_action_protected_alignment/production/recovery_dispatch.json) · [配对结果](alignment/v125_plus_glass_replay/verified_plus_progress_20261120.json)

## 2026-11-20 完整权重插值、长训恢复和 clean 运动先验

全模型插值固定 20 clean 和 120 Plus 开发已全部独立核验。Clean 为 20/20 对 20/20；Plus 为 66/120 对 65/120，9 个改善、8 个退化，任务重采样描述区间 −3.33 到 +5.83 个百分点。光照 34/40 对 32/40、背景 13/40 对 12/40、传感器 19/40 对 21/40。尚无可信整体收益。视频合并到 100 个配对为 61/100 对 63/100。五种政策所共有的 100 案例即使事后择优也最多 73/100，背景 16/32 五组共同失败。属于曝光开发子集。[完整插值汇总](alignment/v121_adapter_interpolation/evaluation/summary.json) · [跨策略重叠](alignment/v128_clean_motion_prior/development_policy_overlap.json)

限幅组 H100 7191905 从原 7,500 checkpoint 通过参数、优化器、RNG、物理动作及完整 clean 重验证，已执行 7,501 步之后的真实更新；两个 v126 clean 训练及 v123 动作保护原作业继续。加权腕部 5,000 步通过独立核验，配对评测等待 PACE GPU。[限幅实际恢复](alignment/v123_action_protected_alignment/production/GPU_7191905/recovery_verified.json) · [加权腕部锁定评测](alignment/v119_wrist_change/paired_eval/dispatch.json)

Clean 运动先验从 308 个训练 episodes 构造 80,495 个动作窗口。120 个历史同初态动作诊断中，40/40 背景案例的固定小混合更接近 clean 首段原生动作；该证据没有新 rollout。固定混合 H100 7191959 在 213 个隔离 clean 窗口使误差上升，予以停止。自适应先验从 clean 训练拟合仅异常时介入的阈值，H100 7192086 已提交，固定 Plus 闭环控制器等待资格。训练、阈值和选点均不使用 Plus，旧正式表保持。[新实验与实测](alignment/v128_clean_motion_prior/README.md)

补充。动态先验 H100 7192086 完成 clean-only 校准和 213 窗验证，仅调整 19 个窗口，动作误差高 4.25%–6.54%，未达原 3% 筛选。保留原筛选负结果并固定同一权重和阈值，另登记 20 clean／120 Plus 全清单的探索性闭环诊断，直接测量控制代价。共识已验收前 40 个 Plus，26/40 对 27/40。加权／均匀腕部已在相同 5,000 更新的 142 窗 clean 验证配对，动作 FM 为 0.006470 对 0.006513，47/71 episodes 较低。闭环结论仍待完成。[诊断计划](alignment/v128_clean_motion_prior/adaptive_closedloop_diagnostic.json) · [腕部 clean 配对](alignment/v119_wrist_change/paired_clean_05000_verified.json)

自适应先验的固定诊断已通过团队盘实测 399,101,981,094 B，并实际提交首片 clean GPU 7192304，后续 120 个固定 Plus 由独立调度接续。其离线筛选仍标为未通过。限幅组恢复后已执行至至少第 7,900 步。现有插值完整结论、旧正式留出和权重未改。[已提交的诊断](alignment/v128_clean_motion_prior/adaptive_development/dispatch.json)

## 2026-11-20 跨示范腕部对齐进入全量训练

新近完成的原生动作 key 对齐固定开发评测中，无对齐、当前对齐、未来对齐的 clean 分别是 20/20、19/20、19/20，Plus 分别是 68/120、63/120、66/120。仅合并视频侧权重的 clean 为 20/20，Plus 为 63/120，同案例原生 5k 对照为 65/120。八个跑完整 120 条 Plus 的策略重新核对逐例的案例配置、随机种子和精确初态后，仍有 41/120 从未完成，其中背景 24/40、传感器 15/40、光照 2/40。把原生 5k 换为 clean 验证选点的 20k，配对改善 6 例、退化 3 例，背景反而少 1 例成功。这些结果不支持靠动作 key 对齐或单纯加原生步数弥合主要差距。[动作 key 完整成绩](alignment/v110_key_selected_evaluation/full_results/findings.md) · [视频侧合并](alignment/v122_effective_video_merge/evaluation/summary.json) · [八种策略的失败重叠](alignment/v129_motion_correspondence/archived_closedloop_failure_overlap.json)

仅用 clean 示范按同任务、相近末端姿态和示范动作差异挖出 4,856/5,000 训练配对，覆盖全部 308 个训练 episodes，独立验证为 141/142 配对、71 episodes。H100 7192411 完成两臂各 64 更新，保持动作实际读取的 H17 原生通路。验证正负余弦间距 0.021700→0.021753，排序正确量两边均为 14/20。动作 MAE 为 0.012686→0.012604。全量 H100 7192668 已在实际 GPU 上恢复并完成第 5,001 步，训练到累计 10k。共享盘加已记录预留为 399,643,087,270 B。CPU 7192712 正等待真实训练终态，并已核对固定 20 clean、120 Plus 案例及原生 10k 对照。此方法还没有闭环分数。[实测及运行入口](alignment/v129_motion_correspondence/README.md) · [当前 GPU 进度](alignment/v129_motion_correspondence/production/GPU_7192668/progress.json)

阶段性开发结果。未来噪声共识前 60 个 Plus 为 36/60 对 38/60，clean 各 20/20。自适应运动先验 clean 各 20/20，实际只介入 4/650 个动作块，首 20 个 Plus 为 16/20 对 18/20。变化加权腕部完成 19/20 clean 和首片 Plus 17/20，匹配的均匀腕部同案例结果仍未到齐。[共识逐例](alignment/v124_future_noise_medoid/development/verified_shard3.json) · [先验逐例](alignment/v128_clean_motion_prior/adaptive_development/verified_shard1.json) · [腕部加权逐例](alignment/v119_wrist_change/paired_eval/05000/change_weighted_wrist/verified_shard1.json)

## 2026-11-20 腕部特征范围拟合和未来噪声阶段验证

新 v130 在 H17 腕部区域的两个时间槽内，用 228 个 clean 训练示范估计每个空间位置的特征均值和离散程度，80 个不同 clean 训练示范确定异常半径。每个异常位置的残差最多向 clean 均值收缩 30%，所有外部 token 和原多层桥接均保留。CPU 的代码、形状和无干预逐字节一致性测试通过，已锁定 142 个 clean 持出窗与 20 clean／120 Plus 开发案例。H100 `7192813` 已取得分配，CPU `7192841` 正等待资格与团队盘复检，没有新分数或共享权重写入。[实现与作业](alignment/v130_wrist_feature_guard/README.md)

v126 两臂累计 7,500 步在同 142 持出窗的原生动作 FM 为 0.00314149 对 0.00316131，未来噪声一致性比匹配对照高 0.63%。成对动作速度分歧 MSE 高 2.95%，36/71 个 episodes 的差异缩小。第一中间点暂未显示分歧下降或动作收益，保持既有终点比较。自适应运动先验前 40 个独立验收 Plus 为 24/40 对 27/40。跨示范腕部对齐已完成累计至少 5,290 步，固定闭环控制器仍在等待。[同窗验证](alignment/v126_future_noise_consistency/production/paired_clean_07500_readback.json) · [运动先验分片](alignment/v128_clean_motion_prior/adaptive_development/verified_shard2.json) · [实际训练](alignment/v129_motion_correspondence/production/GPU_7192668/updates.jsonl)

未来噪声共识的第四片已独立验收。前 80 个固定 Plus 开发案例为 48/80 对 47/80，6 例改善、5 例退化；剩余 40 例以独立结果为准。动作保护长训已到 10,000 并写出完整 clean 验证，正在保存和复验；只限幅匹配臂仍在真实训练。[共识逐例](alignment/v124_future_noise_medoid/development/verified_shard4.json) · [动作保护终点验证](alignment/v123_action_protected_alignment/production/GPU_7190739/validation_full_10000.json)

运动先验在首 40 个 Plus 的真实执行中改变 127/1,791 个动作块，覆盖 23/40 案例。配对有 3 个退化、0 个改善，退化包括 2 个背景和 1 个传感器。没有实际动作改变的所有 clean 和 Plus 案例，动作数组、步数和结果均与原生旧回放一致。当前证据指向干预后没有控制净收益，继续锁定原阈值完成报告。[首 40 条 Plus 的活动审计](alignment/v128_clean_motion_prior/adaptive_development/guard_activity_verified_first40_plus.json)

H100 7190739 正常结束，动作保护已保存累计 10,000 步 checkpoint，参数、优化器、RNG 和采样动作恢复通过，独立持出动作 FM 为 0.005535。匹配的只限幅臂仍在训练，闭环没有新增成绩。跨示范腕部已超过 5,400 步。新腕部特征保护已完整加载 C0 并开始 GPU 拟合。[动作保护终态](alignment/v123_action_protected_alignment/production/GPU_7190739/completed.json) · [跨示范最新进度](alignment/v129_motion_correspondence/production/GPU_7192668/progress.json)

新腕部特征保护首次在完成 clean 均值和方差累计后，因 PyTorch 确定性模式不允许带索引的 CUDA median 退出。使用数值等价且确定的排序取值，增加实际 GPU 前置检测，保留首次失败和已锁样本、参数及评测清单。修复 H100 7192938 已实际 RUNNING，闭环控制器 7192939 已提交。预估共享占用含全部已记预留为 399,991,031,078 B，正式闭环仍需实测容量准入。没有新增策略分数。[失败、修复和回执](alignment/v130_wrist_feature_guard/README.md)

## 2026-11-20 腕部特征保护进入闭环，新增示范闭爪时机分析

H100 7192938 正常结束。142 个隔离 clean 窗口的完整动作 MAE 由 0.011981 到 0.011994，首四步由 0.011867 到 0.011898。保护后 121/142 的动作有变化，中位规划耗时增加约 0.9 毫秒。评测容量准入实测含预留为 399,998,332,710 B。H100 7193049 已开始固定 20 clean，120 Plus 须待该分片实际验收，分数暂空。[最新阶段与实际回执](alignment/v130_wrist_feature_guard/README.md)

CPU 7190693.28 复核原生 5k、20k 两个已打分模型的同起点轨迹。24 个八策略共同失败的背景案例中，两原生模型分别有 16/24、17/24 的首次持续闭爪命令比其 clean 晚超过 30 步或从未发出，各自全部成功背景案例中此现象为 0/12、0/11。此证据只描述命令，未测量实际物体接触。另从 clean 训练、验证分别挖出 1,643 和 376 个闭爪时机正负配对，覆盖全部 308/71 个示范，正负同任务且此前手指指令连续开启。H100 7193056 已提交，用 308 训练配对和全部 376 个持出配对比较本体对照和原生视频视觉增量，尚无读出或闭环新成绩。[失败轨迹复算](alignment/v131_failure_mechanics/README.md) · [新 clean 读出](alignment/v132_closure_timing_alignment/README.md)

当前已验收的 60 个配对 Plus 中，自适应运动先验为 36/60、原生对照 38/60。变化加权腕部的候选端前 40 个 Plus 27/40，匹配均匀腕部结果继续分开标记。跨示范腕部对齐已训练至至少 5,700 步。未以开发集成绩修改任何在跑候选或使用独立留出。[先验第三片](alignment/v128_clean_motion_prior/adaptive_development/verified_shard3.json) · [变化加权第二片](alignment/v119_wrist_change/paired_eval/05000/change_weighted_wrist/verified_shard2.json)

新闭爪时机读出的本体参照在 376 个隔离 clean 配对上先验证为 347/376，置乱标签参照 152/376。姿态信息已能区分多数正负，视觉增量须直接比较同一配对。H100 7193056 已运行；按训练姿态距离中位数提前锁定 76 个更近的持出配对作为次要分析，完整 376 保持主要报告。[本体参照](alignment/v132_closure_timing_alignment/proprio_only_reference.json) · [较近配对子集](alignment/v132_closure_timing_alignment/tighter_pose_secondary_lock.json)

H100 7193056 及独立 CPU 7193106 已正常完成。完整 376 对的闭爪时机读出，本体 347，加入外部 327，加入腕部当前 341，加入腕部当前和未来 330；较近姿态的 76 对上本体 65、腕部当前同为 65。没有证据把这个标签推进为策略长训，对齐权重未改。[完整读出与配对变化](alignment/v132_closure_timing_alignment/verified_readouts.json)

动作保护和只限幅均到 10k 并完成独立 checkpoint 验收，clean 验证动作 FM 为 0.005535 对 0.005582。首个闭环的两个 GPU `7193098`、`7193099` 因位置参数传给只接受命名参数的入口而在零次动作时退出。问题已定位到调度，重新启动 CPU `7193143` 使用命名参数接续原清单、权重与渲染器，保留失败回执和原评测计划。新腕部特征保护已在实际 simulator 执行固定 clean 首片，分数待分片独立验收。[恢复回执](alignment/v123_action_protected_alignment/development/cli_recovery_submission.json) · [腕部闭环](alignment/v130_wrist_feature_guard/development/dispatch.json)

恢复后的动作保护评测 `7193152` 与只限幅评测 `7193151` 均为 Slurm RUNNING，尚无已验收的闭环分数。跨示范腕部已从连续更新日志核到累计 6,008 步。[实际恢复状态](alignment/v123_action_protected_alignment/development/dispatch.json)

## 2026-11-20 腕部保护 clean 验收与图像运动目标

腕部特征保护 H100 7193049 的 20 个 clean 案例独立验收，保护和原生均为 20/20。650 个实际动作块中有 516 个在 BF16 加法后仍改变腕部表示，20 条执行动作数组均有变化。第一批 Plus 7193204 已实际运行。[clean 逐例](alignment/v130_wrist_feature_guard/development/verified_shard0.json) · [动作路径干预](alignment/v130_wrist_feature_guard/development/clean_actual_guard_activity.json)

原 CPU 分配 7190693 结案时撤销了三个随父分配的控制步骤；此前已经独立提交的 GPU 没有重复。新独立控制器 7193220、7193221、7193222 接续同一清单和句柄，分别用于未来噪声共识、运动先验、两臂噪声一致性。运动先验已补验收第 80 个配对 Plus，为 46/80 对原生 47/80。剩余待跑，不以部分分数修改候选。[先验最新分片](alignment/v128_clean_motion_prior/adaptive_development/verified_shard4.json) · [共识接续](alignment/v124_future_noise_medoid/development/independent_cpu_submission_20261120.json) · [两臂接续](alignment/v126_future_noise_consistency/development/independent_cpu_submission_20261120.json)

clean 示范没有实际接触或物体位姿字段。CPU 7193223 从固定外部相机显式提取过去安静、随后发生像素变化的图像格。924 个训练窗口覆盖 308 个示范，499 个有新运动；142 个隔离验证窗口中有 79 个。H100 7193259 已启动匹配本体／任务／空间对照、原生 H17 当前槽、原生 H17 当前＋未来噪声槽，独立核验 7193275 已排队。目标可能来自手臂或物体运动。没有训练或读取 OOD。跨示范腕部对齐进度已超 6,200 步，两臂未来噪声一致性已到 9k 以上。[新实测目标](alignment/v133_new_visual_motion/README.md)

动作保护和只限幅的恢复作业均正常结束，并通过每臂 20 条实际 clean 独立验收。动作保护 20/20，只限幅 19/20，原生参考 20/20。第一片 Plus 已开始按原协议提交，尚无已验收 Plus 结果。[动作保护 clean](alignment/v123_action_protected_alignment/development/action_protected/verified_shard0.json) · [只限幅 clean](alignment/v123_action_protected_alignment/development/norm_only/verified_shard0.json) · [Plus 调度](alignment/v123_action_protected_alignment/development/dispatch.json)

新两种推理方法的同 80 个 Plus 配对重叠已独立复算。原生 47/80、未来噪声共识 48/80、运动先验 46/80。逐例用事后最优策略也只覆盖 54/80，背景 12/28，三种均失败的背景为 16/28。属于描述性上界，没有新集成策略或对照结果。[同案例互补性](alignment/v133_new_visual_motion/paired_recent_policy_complementarity.json)

H100 7193259 与独立 CPU 7193275 已完成 clean 运动读出。校验 AP 从本体／任务／坐标 0.144 提升至加入 H17 当前槽 0.261、再加未来噪声槽 0.357。79 个活动窗口前三格命中为 45、59、61。对齐资格 H100 7193322 已提交，从相同原生 5k 权重和 AdamW 比较读出单独拟合与真正更新动作读取的外部未来 H17。每臂本轮 64 次，后续长训与 Plus 分数留空。[独立 AP 复算](alignment/v133_new_visual_motion/verified_readout.json) · [实际短训作业](alignment/v133_new_visual_motion/joint_submission.json)

腕部特征保护首片 Plus 已独立验收。保护为 17/20，原生为 18/20，唯一成败变化是背景 `plus_t01_c1_v0_i08` 退化。后续分片 `7193341` 已运行。运动先验已核验前 100 个固定 Plus，62/100 对原生 63/100。新图像运动对齐短训 `7193322` 已实际取得 H100 并完整加载 C0。双视角空间对齐 `7186688` 已完成累计 20,000 步及独立 CPU 核验 `7186690`，后续按原 clean 验证选点及固定案例比较。[特征保护首片](alignment/v130_wrist_feature_guard/development/verified_shard1.json) · [运动先验第五片](alignment/v128_clean_motion_prior/adaptive_development/verified_shard5.json) · [双视角权重](alignment/v114_dino_spatial_relation/RUN_7186688/completed.json)

## 2026-11-20 图像运动对齐通过梯度与动作资格检查

H100 7193322 正常完成同起点的两臂各 64 次 clean 更新。未来外部 H17 与视频 LoRA 的梯度均真实非零，当前和腕部直接梯度为零。只训读出与对齐的 clean 动作 MAE 为 0.0119607 与 0.0119593；图像运动 AP 0.08023 与 0.08013。对照的两类原目标损失与历史原生分支各 64/64 逐步相同。短训支持实施全量对照，尚暂无运动读出或控制涨分证据。CPU 7193421 等真实容量核验后准备提交 5,000 次新 clean 更新；固定 10k 直接评测由 `7193456` 接续，按同一 20 clean＋120 Plus 开发清单复用可核验原生 10k 对照。[资格复算](alignment/v133_new_visual_motion/production/qualification_audit.json) · [实际控制器](alignment/v133_new_visual_motion/development_submission.json)

CPU 7193387 已按终态、原源码与全文件哈希复原 v34–v36 的十对历史 checkpoint 别名。保留原名称、全部字节及独有权重，减少 1,108,579,328 B 的重复分配；扫描真实团队盘 389,795,322,880 B，含活跃实验整体预留另算。[完整硬链接验收](alignment/storage_duplicate_inventory_20261119/completed_v34_v36_aliases_7193387.json)

动作保护和只限幅各自首片 Plus 都是 16/20，原生参考 18/20。两臂同案比较一胜一负，两者的所有 20 条动作数组均有不同。未来噪声共识前 100 个已核验案例为 64/100 对原生 63/100，剩最后 20 个。[保护与限幅逐例](alignment/v123_action_protected_alignment/development/paired_first20_protection_vs_norm.json) · [共识第五片](alignment/v124_future_noise_medoid/development/verified_shard5.json)

图像运动长训容量批准。`7193421` 正常结束，整体实测加活跃预留 399,384,587,520 B，低于 400 GB。`7193465` 已实际用原生 5k 权重与 AdamW 执行第 5,001 步，继续到 10k。评测控制器 `7193456` 已在运行，等待真实终点。未来噪声匹配臂已达到累计 10k，仍以最后验证、checkpoint 与终态验收为准。[新对齐长训](alignment/v133_new_visual_motion/production/submission.json) · [容量实测](alignment/v133_new_visual_motion/production/capacity.json)

## 2026-11-20 运动先验完整闭环和低秩腕部稳定化

运动先验固定的 120 个 Plus 已全部独立验收，原生 65/120、先验 64/120，实际配对 4 胜 5 负，clean 均 20/20。光照 34/40 对 32/40，背景 11/40 对 12/40，传感器 19/40 对 21/40。腕部特征保护的已验收 40 个 Plus 为 23/40 对 27/40，实际 0 胜 4 负。其 1,384/1,831 个动作块改变了特征。两者尚未支持提高总体 Plus 表现。[完整运动先验](alignment/v128_clean_motion_prior/adaptive_development/summary.json) · [逐类别和保护干预](alignment/v134_wrist_appearance_basis/paired_progress_20261120.json)

新路径 v134 从同任务近姿态下自然存在的动作相近和动作不同的 clean 示范提取低秩腕部变化方向，保留局部差异，测试只收缩异常的整体偏移。实际支持 1,849 个可用训练配对，选 228 组做拟合，另有完全隔离的 80 个 clean 示范定阈值。固定持出为 142 个窗口。CPU 已验证合成方向及干预范围，H100 7193519 已取得分配。[方法与运行](alignment/v134_wrist_appearance_basis/README.md)

未来噪声一致性两组都已完成 5,000 次新 clean 更新及实际 checkpoint 恢复。独立按预先规定的 native clean 动作 FM 在两组均选 7,500 步。其 142 窗对比中，一致性组配对速度 MSE 在 7,500 比匹配对照高 2.95%，在 10,000 低 0.63%；采样动作误差在两点分别高 0.29%、0.07%。无法确认目标带来稳定收益。固定直接评测的两个 clean 首片 `7193552`、`7193553` 已实际 RUNNING，后续 Plus 按同案锁定。[完成权重的独立复算](alignment/v126_future_noise_consistency/production/paired_full_terminal_validation.json) · [真实闭环调度](alignment/v126_future_noise_consistency/development/dispatch.json)

一致性 clean 首片 7193553 在任何策略动作前因两路 RGB 哈希不通过退出，物理状态和可见本体哈希均一致。保留原失败节点、重置记录和模型／清单，候选移到已通过同案渲染检查的 H100 节点。独立恢复控制器 7193572 已提交，不重复运行已提交的原生对照 7193552。[资源恢复回执](alignment/v126_future_noise_consistency/development/renderer_recovery_7193553_submission.json)

恢复已接续：一致性候选 `7193579` 与原正在运行的匹配对照 `7193552` 均在已验收 `compute-node`，此时还没有独立计分。v134 已采完至少 200 个 clean 拟合配对，v133 图像运动长训已真实超过 5,390 步，均继续按原计划。[恢复的真实调度](alignment/v126_future_noise_consistency/development/dispatch.json) · [运动对齐进度](alignment/v133_new_visual_motion/production/GPU_7193465/updates.jsonl)

## 2026-11-20 低秩腕部通过 clean 动作检查

H100 7193519 和独立 CPU 7193566 通过。142 个 clean 持出窗中 9 个触发并改变实际动作；完整动作 MAE 增加 0.19%，首四步增加 0.35%。直接开发评测将用同一 20 clean 和 120 Plus 及原生 5k 对照。必须先在原拟合节点确认全部 142 个已测误差和触发复现，再冻结拟合系数供运行时读取。[独立结果](alignment/v134_wrist_appearance_basis/verified_clean_screen.json) · [实现与当前运行](alignment/v134_wrist_appearance_basis/README.md)

## 2026-11-20 三次共识完整结果与当前／未来噪声拆分

原生 5k 和三次共识的 140 个开发案例已全部配对验收。clean 各 20/20，共识 Plus 69/120 对原生 65/120，10 例改善、6 例退化，按任务重采样的描述性区间为 −4.17 至 +10.83 个百分点。光照 36/40 对 32/40，背景 11/40 对 12/40，传感器 22/40 对 21/40。共识同时重采样观察 VAE 编码和未来初始噪声。把原生、共识、运动先验的完整 120 案逐条核对物理起点后，三者仍共同失败 44 例，含背景 26/40。即使事后每例任选一个已运行策略，也只有 76/120。[完整共识验收](alignment/v124_future_noise_medoid/development/summary.json) · [逐例重叠](alignment/v135_video_noise_factorization/paired_development_overlap.json)

新检查将两种视频随机来源拆开，锁定相同 5k 权重、动作采样、142 个 clean 验证窗和两段真实历史起点。CPU 形状与混合测试通过；H100 7193785 已实际运行并进入逐窗测量，独立复算 7193812 等待 GPU 终态。此步骤没有训练更新或新闭环分数。低秩腕部的新增共享盘预留加实测为 399,741,227,136 B，符合 400 GB 上限，原节点系数复现 7193752 正在运行。[锁定计划](alignment/v135_video_noise_factorization/plan.json) · [实际 Slurm 回执](alignment/v135_video_noise_factorization/submission.json) · [低秩腕部调度](alignment/v134_wrist_appearance_basis/development/dispatch.json)

未来噪声一致性和匹配无对齐均已验收 clean 20/20，Plus 仍分片进行。动作保护和只限幅的已验收前 40 个 Plus 分别为 28/40、24/40，历史原生参考 27/40。宽范围腕部收缩的已验收 60 个 Plus 为 33/60，原生 38/60。这些未完分片只记录现状，所有模型继续使用已锁定配置。[未来噪声 clean](alignment/v126_future_noise_consistency/development/consistency/verified_shard0.json) · [动作保护第二片](alignment/v123_action_protected_alignment/development/action_protected/verified_shard2.json) · [腕部第三片](alignment/v130_wrist_feature_guard/development/verified_shard3.json)

H100 7193785 和独立 CPU 7193812 完成两种噪声来源的 clean 全量验证。完整 MAE 为单次 0.011981、联合 0.011808、仅未来 0.011840、仅观察 0.012010；只有仅未来规则同时改善完整与首四步误差，按固定规则进入直接闭环。CPU 7193867 已实际提交按容量准入后运行同 20 clean 和 120 Plus，当前无新分数。低秩腕部 7193752 已在原节点复现全部 142 个验证窗口并冻结 299,396 B 系数，首批闭环 H100 7193855 已实际启动。噪声一致性两组已验收的第一片 Plus 均 17/20。[噪声拆分结果](alignment/v135_video_noise_factorization/verified_clean_factorization.json) · [实际闭环调度](alignment/v135_video_noise_factorization/development_submission.json) · [腕部冻结回执](alignment/v134_wrist_appearance_basis/development/export_7193752/completed.json)

## 2026-11-20 腕部加权完整单臂与 clean 局部跟踪监督

变化加权腕部的 5k 权重已验收完整 20 clean 和 120 Plus。逐条核对历史原生 5k 的相同起点后，clean 为 19/20 对 20/20，Plus 为 68/120 对 65/120，8 胜 5 负。光照 34/40 对 32/40，背景 13/40 对 12/40，传感器同为 21/40。均匀腕部匹配对照尚未出分，不能把差异归因于变化加权。宽范围腕部收缩的已验收前 80 个 Plus 为 43/80 对原生 47/80。[加权腕部逐案复核](alignment/v119_wrist_change/weighted_05000_vs_historical_native.json) · [宽范围腕部第四片](alignment/v130_wrist_feature_guard/development/verified_shard4.json)

仅未来噪声共识通过最新共享盘实测和预留核对，预测 399,984,410,496 B，原资产完整保留。固定 clean H100 作业 7193965 已提交。新局部运动监督 CPU 7193951 已完成 clean 原始帧跟踪，从训练 +4/+8 获得 626/382 个有有效网格监督的窗，隔离验证为 102/77 个，两时距拒绝弱匹配或不足的帧。H100 7193979 已提交在冻结原生 5k 上比较本体、当前腕部、未来腕部和外部视角的读出。读出拟合仅用 clean 训练窗，尚无策略更新或控制成绩。[后续资源实测](alignment/v135_video_noise_factorization/development/capacity.json) · [腕部局部运动说明](alignment/v136_wrist_local_tracking/README.md)

低秩腕部 H100 7193855 正常完成。独立验收 clean 20/20 对原生 20/20。68/653 个动作块的表示变化通过 BF16 干预，在 6/20 条闭环实际动作数组有变化；其余 14 条动作字节完全一致。Plus 首片 7194007 已提交并等待资源。[clean 执行复核](alignment/v134_wrist_appearance_basis/development/clean_frozen_coefficients_effect.json) · [实际调度](alignment/v134_wrist_appearance_basis/development/dispatch.json)

## 2026-11-20 恢复闭环与均匀腕部配对

均匀腕部第一次续跑 7193488 在出问题的 H100 节点以 CUDA 初始化错误退出，未加载 10k 权重或执行更新。已重新核验原权重、优化器、RNG 与 1–10k 完整日志。从同一 checkpoint 接续至 20k 的 7194061 已在首段通过的 H100 节点排队，新的独立核验和闭环依赖为 7194062–7194064。原失败和旧依赖记录保留。[原权重与恢复](alignment/v117_wrist_spatial/node_retry_7193488.json) · [新依赖链](alignment/v117_wrist_spatial/node_retry_7193488_followups.json)

仅未来噪声首片 7193965 通过渲染器重置和模型加载，随后因为自检错误调用未经作用域包装的 IPC 函数，在首条计分之前退出。归档原脚本和计划，只修复自检导入。相同模型、样本和种子由 7194120 接续，首批 H100 为 7194127。宽范围腕部 7193866 已留存前 117 条实际结果，卡在下一条的 64 MB 预留。82 份已经评分、与原生录像逐字节一致的文件已共享重复块，全部原路径和哈希保持，释放 173,773,824 B。7194209 重新扫描总容量，之后只接续原序列尚未执行的 23 条。[仅未来修复](alignment/v135_video_noise_factorization/ipc_recovery_submission_7193965.json) · [录像共享块回执](alignment/storage_duplicate_inventory_20261119/rollout_video_links_7194158.json) · [未跑试验恢复](alignment/v130_wrist_feature_guard/development/storage_recovery_submission.json)

局部跟踪分支 CPU 7194074 在匹配原生 5k→10k 的 5,000 次训练采样上提取目标，涉及 4,880 个独立窗口、全部 308 个训练示范。+4/+8 分别有 3,424/2,130 次可用监督，覆盖 308/305 个示范。冻结读出的第一次 H100 跑过图像读取，在结果保存前因冻结前后指纹统计张量集合不同退出。固定相同的 336 个参数名，CPU 验证能够识别真实数值变化而不受冻结标记影响，H100 7194201 重新排队。没有从失败进程填造指标。未来噪声一致性的已验收前 40 个 Plus 为 24/40 对同预算匹配对照 26/40，clean 两者仍是 20/20。[5k 训练标签](alignment/v136_wrist_local_tracking/train_track_targets_5000_9999.json) · [读出修复](alignment/v136_wrist_local_tracking/recovery_7193979.json) · [一致性第二片](alignment/v126_future_noise_consistency/development/consistency/verified_shard2.json)

低秩腕部首片 Plus 7194007 正常结束并通过独立核验。低秩腕部 13/20 对原生 18/20，实际 0 例逆转失败、5 例由成功变为失败，均为背景纹理。首片八个背景案例在第一段动作发生前已全部改变读取特征，第一段动作也全部不同；这些背景试验有 407/418 个动作块受到干预。clean 仍为 20/20。完整开发评测按原协议推进，不用这些已看到的成绩调节干预阈值。[首片动作与成败复核](alignment/v134_wrist_appearance_basis/development/first_plus_intervention_audit.json)

宽范围腕部缺失的 23 个固定案例已冻结，重扫方案为总计 399,930,046,656 B，低于 400 GB。首个 3 案后缀 7194238 已提交，前 117 条不重复。仅未来噪声恢复 7194127 及均匀腕部恢复 7194061 已获得原验证范围的实际设备分配。局部运动读出后的匹配训练入口通过四项 CPU 梯度测试，条件控制器 7194299 在真实只读验证完成后决定是否启动两臂各 128 更新。另有 7194315 正在等待 CPU 分配，拟合本体加局部运动的 clean 动作信息诊断。[余项容量](alignment/v130_wrist_feature_guard/development/storage_recovery_capacity.json) · [条件训练](alignment/v136_wrist_local_tracking/matched_qualification_controller_submission.json) · [动作诊断](alignment/v136_wrist_local_tracking/action_signal_submission.json)

CPU 7194315 完成 924 个 clean 训练窗和 142 个隔离窗的动作关联性诊断。控制本体、任务、进度及跟踪覆盖后，加局部残差的完整动作 MAE 从 0.180778 到 0.181814；已有全图位移时加局部，0.179977 到 0.187279，33/71 个示范改善。这个固定线性读出没有支持额外动作信息，保留冻结探针和有条件的短匹配检查，不由标签可预测性扩成长训。恢复后的 7194127 已通过实际 IPC 动作复现，7194061 已从保存状态真实写出第 10,004 步及后续更新日志。[动作关系实测](alignment/v136_wrist_local_tracking/clean_track_action_signal.json) · [未来噪声自检](alignment/v135_video_noise_factorization/development/shard0/GPU_7194127/IPC/ipc_preflight_repair.json) · [实际续训](alignment/v117_wrist_spatial/RUN_7194061/updates.jsonl)

## 2026-11-20 事件位置目标与闭环续跑

CPU 7194384 已在原始 clean 示范中提取下一次持续开／闭爪时的末端位置，固定 5,000 次训练采样中 2,980 个有标签，覆盖全部 308 个训练示范；142 个固定持出窗中有 84 个，覆盖 60 个验证示范。CPU 7194415 独立回归发现已知该未来事件位置时，当前八步动作 MAE 0.132829→0.121620，40/60 个示范改善。实际使用前仍须从当前观察预测它。冻结原生视觉读出 H100 7194405 和训练侧跨示范本体残差 CPU 7194438 已提交。[clean 目标及结果](alignment/v137_event_waypoint/README.md)

局部光流只读 H100 7194201 已正常结束，腕部当前／未来读出的活动像素误差在两个时距分别为 8.814 和 12.361 像素，本体／任务／网格参照为 9.184 和 12.838 像素。整图平均位移误差仍高于恒零参照，未来槽较单用当前槽只有很小变化。按预锁规则，条件控制器 7194299 提交短匹配两臂 H100 7194424，暂不扩长。未来噪声一致性已完整核验 20 clean 和前 60 个 Plus，clean 两组均 20/20，Plus 一致性 35/60 对匹配对照 37/60，2 胜 4 负，背景均为 8/20。[短训回执](alignment/v136_wrist_local_tracking/matched_qualification_GPU_submission.json) · [一致性已验收配对](alignment/v126_future_noise_consistency/development/verified_prefix_clean20_plus60_20261120.json)

事件位置的动作误差改善主要来自开爪，60 个窗为 0.147602→0.131880，闭爪 24 个窗保持约 0.0959。CPU 7194438 已完成五组按示范隔离计算的本体残差。7194405 和 7194424 都已实际取得 H100 并加载权重。仍未验收到事件位置视觉读出、训练结果或 Plus 变化。[按事件分项](alignment/v137_event_waypoint/clean_waypoint_signal_by_event.json) · [示范隔离残差](alignment/v137_event_waypoint/pose_residual_targets.json)

仅未来噪声 7194127 完成并独立核验全部 20 个 clean 闭环，候选和原生均 20/20。651 个动作块里有 410 个选择了替代未来噪声的动作块，实际单次规划中位约 0.758 秒。Plus 首片 7194512 已提交，尚无新 Plus 计分。宽范围腕部的第 5 片合并了原失败作业的 17 条有效试验和恢复 7194238 的 3 条未跑案例，共核验 100 条 Plus，干预 59/100 对原生 63/100。剩余最后 20 个由 7194500 接续。局部跟踪匹配实训的无对齐对照已实际更新，最新可见第 5,048 步。[只改未来噪声 clean 验收](alignment/v135_video_noise_factorization/development/verified_shard0.json) · [宽范围腕部恢复验收](alignment/v130_wrist_feature_guard/development/verified_shard5.json)

## 2026-11-20 事件位置从当前双相机读出，进入匹配训练

冻结 H100 7194405 正常结束。事件位置误差为本体／任务／历史 0.150197，当前双相机增强 0.097494，加入未来噪声位置后 0.108801。当前双相机对固定 60 个隔离示范中 49 个有改善。由 clean 证据选择 H17 当前双相机，训练目标为跨示范的本体参照未解释的位移，部署保持原生接口。训练／评测控制器 7194620/7194629 分别提交，先完成 128 更新的匹配短训，经洁净动作和恢复核查后续到 10k，固定 20 clean／120 Plus 与原生 10k 逐案比较。暂无该策略成绩。[视觉证据与训练说明](alignment/v137_event_waypoint/README.md)

CPU 7194555 已逐字节复核并恢复 20 对 v34 原始重复文件链接，减少 2,351,892,992 字节重复块，独有文件与历史路径全部保留。低秩腕部第二片已核验，累计 40 Plus 为 20/40 对原生 27/40，7 例退化、0 改善，背景为 3/12 对 8/12。仅未来噪声第一片 7194512 与宽范围腕部最后一片 7194500 已获得 H100 计算分配。[历史资产哈希](alignment/storage_duplicate_inventory_20261119/completed_v34_v36_aliases_7194555.json) · [低秩腕部第二片](alignment/v134_wrist_appearance_basis/development/verified_shard2.json)

局部光流匹配短训 7194424 正常结束。两臂各 128 次，未对齐预测头的核心动作和视频损失准确重现原生历史 128/128。142 窗的动作 MAE 从 0.0119332 到 0.0119140，两个活动格位移误差及分类 AP 基本相同，无扩大证据。该诊断未留盘策略或评分 Plus。[独立短训验收](alignment/v136_wrist_local_tracking/matched_qualification_verified.json)

事件位置 CPU 7194620 已完成训练准入。当前实际容量加全部已计预留为 398,276,861,184 B，低于 400 GB。实际 H100 7194655 已提交并等待优先级，匹配短训的 128 个固定窗中有 78 个有效目标且覆盖十个任务。CPU 7194629 已运行等待真实训练产物。仅未来噪声首片已写出真实 Simulator 评分，仍按分片完整核验后汇报。[训练 Slurm 回执](alignment/v137_event_waypoint/production/submission.json) · [容量实测](alignment/v137_event_waypoint/production/capacity.json)

## 2026-11-20 评测资源接续与任务位置引导的动作排序

事件位置训练 H100 7194655 已实际取得 GPU。额外候选从同样 308 个原始 clean 示范拟合两个读出，用预测事件位置为原生未来噪声候选排序。与普通共识和同规则的本体排序比较，保留共识夹爪指令与动作权重。阶段预测在训练侧采用按示范分组的交叉拟合。H100 7194770 已提交，尚无新结果。[新策略与资格计划](alignment/v138_waypoint_rerank/README.md)

低秩腕部后续分片的 475 MB 预留已完成共享盘复核，计入所有活跃预算约 398.405 GB。只交接旧 CPU 调度器，原第 3 片 GPU 7194546、完整评测计划及已完成录像均保持。新 CPU 7194782 接管相同作业记录，后续分片按原权重、案例与种子继续。[容量与原计划](alignment/v134_wrist_appearance_basis/development/larger_budget_plan.json) · [控制器接管](alignment/v134_wrist_appearance_basis/development/budget_extension_handoff_submission.json)

宽范围腕部全部 120 个 Plus 已独立核验。原生 65/120、干预 62/120，6 例由失败转成功、9 例由成功转失败，按任务重采样的描述区间 −9.17 至 +4.17 个百分点。光照各 32/40，背景 10/40 对原生 12/40，传感器 20/40 对 21/40。Clean 两者 20/20。最后补齐的 23 条均来自原锁定清单，未重跑前 117 个已采分案例。[完整逐案与分项](alignment/v130_wrist_feature_guard/development/summary.json)

同案核验原生、已完成的联合噪声共识、运动先验和宽范围腕部干预的 120 个闭环。四者均失败 44 案，背景均失败 26/40；按每案事后选最优已完成动作轨迹的描述上界为 76/120，背景仅 14/40。宽范围腕部的六个相对原生改善在其他候选均有所覆盖，没有独立新增成功。该汇总用于判断路线互补程度，不能当作可部署策略分数。低秩腕部预算接管后第 3 片 7194546 已完成并核验，第 4 片 7194840 已提交；前 60 Plus 为 32/60 对原生 38/60。[同案重叠](alignment/v130_wrist_feature_guard/development/completed_policy_overlap_20261120.json) · [低秩腕部实际接续](alignment/v134_wrist_appearance_basis/development/dispatch.json)

仅未来噪声第一片 7194512 已正常结束并独立核验。候选 16/20 对原生 18/20，两个新增失败均为背景纹理，下一片 7194913 已提交。事件位置对齐实际写到第 5,095 步，首个有目标的样本的辅助梯度在当前双相机与视频 LoRA 上均非零，未来位置的直接梯度为零。128 步匹配验证与后续更新仍待验收。[未来噪声配对核验](alignment/v135_video_noise_factorization/development/verified_shard1.json) · [事件位置实际更新](alignment/v137_event_waypoint/production/GPU_7194655/updates.jsonl)

## 2026-11-20 事件位置短训通过，腕部动作对应完成 10k

事件位置 128 步匹配对照逐步重现历史动作与视频损失 128/128，两臂通过恢复。142 个独立 clean 窗的动作 MAE 为 0.0120206→0.0119948，事件位置残差读出基本相同。短训达到原门槛，同一作业继续，已记录第 5,300 步，无闭环成绩。[匹配报告](alignment/v137_event_waypoint/production/GPU_7194655/short_qualification.json)

腕部动作对应 7192668 完成 5,000 次新 clean 更新，覆盖 308 个示范。累计 10k 的参数、优化器、随机数及物理动作恢复成功。独立持出 141 个配对在 7.5k→10k 间的排序 margin 为 0.02891→0.05591，动作 MAE 同期为 0.01250→0.01495。仍按原锁定比较已完成的 10k 权重，不从上述趋势推断控制收益。20 clean 的原生对照 7194983 与对齐 7194984 已提交。[训练真实性与权重](alignment/v129_motion_correspondence/production/GPU_7192668/completed.json) · [执行调度](alignment/v129_motion_correspondence/development/dispatch.json)

未来噪声一致性已独立验收 80 个成对 Plus，候选 43/80、匹配对照 46/80，4 例改善、7 例退化。背景 8/28 对 10/28，洁净控制均 20/20。剩余按锁定清单。图像运动 7193465 已真实超过 9.6k，动作评测备用节点与容量核验 7194973 已启动。[80 案结果](alignment/v126_future_noise_consistency/development/verified_prefix_clean20_plus80_20261120.json) · [图像运动训练进度](alignment/v133_new_visual_motion/production/GPU_7193465/progress.json)

## 2026-11-20 双视角空间对齐前 80 案及图像运动闭环接续

双视角空间对齐的 clean 选点为 5,000 步。重新核验其 20 clean、前 80 个 Plus 实际结果以及 5k 和 20k 两套原生参照，同案三臂共 300 条。clean 均 20/20，Plus 分别为 49/80、47/80、50/80。双视角相对同为 5k 的参照 9 胜 7 负，相对 20k 原生 6 胜 7 负。背景在该前缀为 9/28、10/28、9/28。这 80 案仅覆盖任务 00–06，按十任务重采样的区间留空。第 5 个 Plus 分片 7194679 正在原评测协议下运行。[逐案双参照](alignment/v114_dino_spatial_relation/closed_loop/verified_fixed_clean20_plus80_prefix.json)

同批 80 案上，七个有实测的策略仍共同失败 23 案，包含 15/28 个背景案例。双视角仅独立救回 1 个传感器噪声案例。15 个共败背景案例中，两套原生模型各有 8 个案例首次持续闭爪明显延迟或未出现，不能据此判断真实接触。即使对每案事后任选一个已运行策略，成绩也仅 57/80。这是互补性和错误定位证据，不用于选 checkpoint 或调权重。[配对重叠及命令记录](alignment/v114_dino_spatial_relation/closed_loop/development_overlap_prefix_20261120.json)

图像运动 7193465 正常完成 5,000 次新增 clean 更新（累计 10k），实际覆盖 308 个训练示范和 4,880 个不同窗口；7.5k 和 10k 两点完整恢复通过。142 个固定 clean 验证窗动作 MAE 由 0.0119604 到 0.0120278。固定协议使用 10k 做直接配对，尚无新闭环分数。已验证备用渲染节点和 475 MB 分支评测预算，容量计入预留为 398,649,596,416 字节。只替换原 CPU 等待器 7193456，接管 7195079 已实际运行并提交 clean 首片 7195152；GPU 训练、权重、案例和种子均保留。接管提交后首份空回执由 Python 版本差异触发，按 Slurm 原作业号补录，无重复提交。事件位置重排 H100 7194770 已实际运行，仍只做冻结策略的 clean 验证。本次新增训练提交为零，旧 32-token 与独立新动作头维持已有权重。[图像运动完成回执](alignment/v133_new_visual_motion/production/GPU_7193465/completed.json) · [接管](alignment/v133_new_visual_motion/development/resource_handoff.json) · [首片调度](alignment/v133_new_visual_motion/development/dispatch.json)

## 2026-11-20 腕部保边滤波的零训练检验与独立事件排序验收

固定双边算子只处理当前腕部图像，保留原生 5k 策略、外部相机、动作种子和重规划。外部相机使用同算子作为视角对照。CPU 通过平坦色保持、高反差边缘、局部纹理减弱、确定性及相机隔离检查；固定原 142 个独立 clean 窗和既有原生动作回放，真实 H100 7195244 已提交。未启动训练或 Plus rollouts。独立 CPU 复核旧开发集 120 个同状态起点，在预先固定滤波下腕部背景 RGB 差中位数 42.860→42.874，仅 14/40 下降，未显示消除大范围背景差异。像素结果不用于拟合或资格判断。[零训练方法与证据](alignment/v139_wrist_texture_filter/README.md)

冻结策略的事件位置排序 H100 7194770 已在 308 个原始 clean 训练示范提取视觉特征并开始隔离验证。新增 CPU 7195286 等待 GPU 成功终态后核对真实报告、示范划分、参数指纹声明、读出哈希、候选回退和原锁定准入门槛。双视角第 5 片在第 13 个案例已保存递增动作记录，分片未完整，成败留空。[事件排序独立核验回执](alignment/v138_waypoint_rerank/verification_submission.json)

事件位置重排 H100 7194770 正常结束。142 个隔离 clean 窗的完整/首四步动作 MAE：普通共识 0.011840/0.011703，本体重排 0.011874/0.011762，事件位置重排 0.011871/0.011750。事件重排实际在 25 窗改选动作块，未通过相对普通共识的双指标门槛，停止该设置进入直接开发评测。辅助读出仅拟合原始 clean 示范，策略参数指纹未变，未增加训练或 rollout。CPU 7195286 正在复核实际结果。[原始动作指标](alignment/v138_waypoint_rerank/GPU_7194770/completed.json)

事件排序独立 CPU 7195286 正常完成，确认 922 个原始 clean 拟合窗覆盖 308 个训练示范，与 142 个窗口／71 个验证示范隔离。重算动作误差、候选选择与准入决定均匹配实际 GPU 报告。未重采样候选动作。[独立验收](alignment/v138_waypoint_rerank/verified_clean_rerank.json)

未来噪声一致性已有 100 个固定 Plus 配对，匹配基线 61/100，候选 59/100，5 胜 7 负。背景 10/32 对 12/32，clean 都是 20/20，末片候选 7195330 已提交。腕部低秩干预前 80 个 Plus 为 42/80 对原生 47/80，3 胜 8 负，背景 6/28 对 10/28，clean 同为 20/20。[一致性前缀](alignment/v126_future_noise_consistency/development/verified_prefix_clean20_plus100_20261120.json) · [腕部前缀](alignment/v134_wrist_appearance_basis/development/verified_prefix_clean20_plus80_20261120.json)

动作保护和仅范数限幅已独立验收相同的前 60 个 Plus。原生 38/60、仅限幅 35/60、动作保护 39/60，背景相应为 9/20、8/20、10/20。动作保护 clean 20/20，原生 20/20，仅限幅 19/20。动作保护相对限幅有 6 例改善、2 例下降。前 60 案原七策略共同失败 17 例，新验收分支只救回其中两例，动作保护独立救回背景 `plus_t02_c1_v1_i07`，限幅独立救回传感器噪声 `plus_t01_c2_v0_i08`。成绩仍为开发集前缀，保持同一锁定评测。[动作保护配对](alignment/v123_action_protected_alignment/development/verified_prefix_clean20_plus60_20261120.json) · [共同失败复核](alignment/v123_action_protected_alignment/development/paired_shared_failure_prefix_20261120.json)

## 2026-11-20 腕部滤波终态、动作保护机制复核和腕部动作对应恢复

H100 7195244 正常完成腕部保边滤波。安装环境、固定同种子原生参照与历史 142 个独立验证窗逐点复现。腕部滤波完整动作 MAE 0.011981→0.015867，首四步 0.011867→0.016499，分别增加 32.4% 和 39.0%；腕部完整误差在 123/142 窗增大。外部相机同算子对照也退化。独立 CPU 已核验，不满足已锁 clean 资格，未跑此设置的 Plus，无新增策略更新。[固定滤波结果](alignment/v139_wrist_texture_filter/verified_clean_filter.json)

动作保护的真实 5,000 次匹配更新中，投影启用 4,376 次；两臂实际样本顺序一致，限幅对照无投影。相同 142 个隔离 clean 窗在累计 10k 时，动作 FM 0.005582→0.005535（59/71 个示范较低），空间对齐 MSE 0.050737→0.051427（71/71 个示范较高）。这是训练目标之间的取舍以及执行了预定更新的证据，不能当作 Plus 成功率。[逐窗和逐段统计](alignment/v123_action_protected_alignment/production/paired_clean_10000_projection_audit_20261120.json)

腕部动作对应候选 7194984 在首次动作前因两路 canonical RGB 哈希不匹配退出，本体、指令和物理起点均相同。CPU 7195362 已实际接续，在候选发生前无评分结果且匹配原生 7194983 保持。候选 7195367 使用已通过完整重置和 IPC 的节点，checkpoint、案例、种子和执行源码不变，无额外容量预算。匹配原生 10k 首片已独立核验 clean 20/20。[渲染错误与恢复](alignment/v129_motion_correspondence/development/reset_recovery_7194984.json) · [原生 clean 逐例](alignment/v129_motion_correspondence/development/matched_native/verified_shard0.json)

动作保护的背景摩卡壶案例再次核对真实动作和两视角既有录像。原生／仅限幅／动作保护的首次持续闭爪分别从第 68／71／71 步开始，三者均打开炉子。动作保护在后续夹取阶段第 242 至 310 步持续发闭爪命令，录像显示摩卡壶在结束时已移到炉上。仅限幅第二段持续闭爪仅第 245 至 248 步，原生也有短的后续闭爪段，两者到 520 步仍未完成，终帧壶均留在原处。观察仅解释这一个案例中的可见阶段差别，不能用夹爪命令代替接触，也不能外推为总体增益。[实际命令、逐例背景结果和原始录像索引](alignment/v123_action_protected_alignment/development/background_commands_prefix20_20261120.json)

双视角空间对齐再独立验收 20 个 Plus。在固定前 100 个中，对齐 63/100，同为 5k 原生 63/100（9 胜 9 负），20k 原生 66/100（6 胜 9 负）。背景分别 11/32、12/32、11/32，clean 三者仍 20/20。最后 20 个作业 7195391 已提交。[100 个同案结果](alignment/v114_dino_spatial_relation/closed_loop/verified_fixed_clean20_plus100_prefix.json)

图像运动对齐的真实 clean 首片 7195152 和同为 10k 的原生 7194983 已独立核对全部 20 起点，皆 20/20，逐条实际动作数组全部不同。图像运动首个 Plus 分片 7195480 已实际取得 GPU，尚无 Plus 分数。本轮未提交新的策略训练，旧 32-token 和独立新动作头仍保留既有 checkpoint。[同权重预算配对及原录像](alignment/v133_new_visual_motion/development/paired_clean20_20261120.json) · [Plus 实际调度](alignment/v133_new_visual_motion/development/dispatch.json)

## 2026-11-20 噪声一致性完整闭环与新的 clean 夹取监督检查

未来噪声一致性已经完成全部 280 条同案实际闭环并独立核对，三类各 40 条 Plus／组。候选 61/120、同配置无一致性对照 65/120，6 胜 10 负，按任务重采样的描述区间 −7.5 至 +0.83 个百分点。背景 10/40 对 12/40，clean 两者均 20/20。完整直接评测不支持该加入项改善 OOD。[完整结果](alignment/v126_future_noise_consistency/development/summary.json)

动作保护的已验收前 80 个 Plus 为 49/80，原生 47/80，仅限幅 45/80。背景分别 12/28、10/28、10/28。对原生新增背景成功来自任务 02 的摩卡壶两种初始状态和任务 05 的书本收纳一种初始状态，任务 01 丢失一案。当前前缀仍只覆盖任务 00–06。低秩腕部前 100 案为 58/100 对 63/100，背景 8/32 对 12/32。仅未来噪声前 40 案为 24/40 对 27/40。其余固定案例继续按原协议。[动作保护](alignment/v123_action_protected_alignment/development/verified_prefix_clean20_plus80_20261120.json) · [低秩腕部](alignment/v134_wrist_appearance_basis/development/verified_prefix_clean20_plus100_20261120.json) · [仅未来噪声](alignment/v135_video_noise_factorization/development/verified_prefix_clean20_plus40_20261120.json)

短暂张爪规则在原生 5k／20k 的 40 个背景纹理开发案中只触及 3／4 个失败。即使每个触及的失败都获救、现有成功均保持，两者都最多 15/40。新 clean 夹取抬升标签 CPU 7195637 完成 542 个训练事件和 124 个独立验证事件；任务与已执行时间整体准确率 90.3%，在同任务近位姿的 34 对中仅排对 18 对。冻结 H17 H100 7195717 已开始读出，策略参数不改、只用原始 clean 示范和验证数据，不使用真实未来作为模型输入。标签代表保持闭爪并抬升且保留相对指间距，不是实际接触真值。[张爪检查](alignment/v140_grasp_continuity/completed.json) · [抬升监督](alignment/v141_clean_carry_targets/README.md)

腕部动作对应在恢复后 clean 20/20，同预算原生也为 20/20。首次 Plus 两组 7195698／7195699 在已用过的节点上仍出现两路 RGB 起点不匹配，均未执行动作。已保留故障和原固定设置，新 CPU 7195743 在图像运动首片已经验收的节点提交对应 7195746／7195747。图像运动首片候选 15/20，等同为 10k 的匹配原生完成后再作配对结论。双视角最后 20 案 7195391 已在原节点运行；同一排队作业的回填窗口依据之前 10–25 分钟分片实际用时设置，未重跑或换案例。本轮未启动新策略训练。[渲染恢复逐项记录](alignment/v129_motion_correspondence/development/shard_render_recovery_history) · [图像运动首片](alignment/v133_new_visual_motion/development/verified_shard1.json)

## 2026-11-20 完整原生接口矩阵、图像运动首片和空间夹取几何

双视角空间对齐 140 条开发闭环完成并由 CPU 7195920 独立验收。Clean 20/20，Plus 66/120，背景纹理 11/40。固定逐案重核后，原生 5k 65/120（相对 10 胜 9 负），原生 20k 68/120（相对 8 胜 10 负）。另一个 CPU 7196019 正处理旧锁定格式的 20k 匹配报告。低秩腕部完整配对为 61/120 对 65/120，4 胜 8 负，背景为 8/40 对 12/40，两边 clean 20/20。[双视角原始验收](alignment/v114_dino_spatial_relation/closed_loop/full_results/summary.json) · [低秩完整结果](alignment/v134_wrist_appearance_basis/development/summary.json)

同一 140 案核对 16 个已完成原生接口策略共 2,240 条记录，逐条匹配 RGB、本体、物理初态、指令、案例和策略随机数。整体最佳仍为三次噪声共识 69/120，对应 clean 20/20。即使事后每案都选表现最好的某个已运行策略，最多仅覆盖 80/120 和背景 16/40，背景仍有 24/40 在这 16 个策略中共同失败。该上界仅限报告列出的已运行完整轨迹，并非可部署结果或新方法天花板。[完整同案矩阵](alignment/reports/fixed_development_completed_matrix_20261120_et1019_spatial.json)

图像运动的累计 10k 候选与同为 10k 的原生已通过首个 20 案同起点配对。Clean 各 20/20，Plus 15/20 对 18/20，0 胜 3 负，其中两例背景纹理。其余案例继续按锁定清单。成功的对照 7195746 通过备用节点的所有精确重置。对失败归档做像素回读后，相同物理起点前两路渲染的差异均可复算：重复失败同在主节点物理编号 4，但图像哈希并不相同；备用节点编号 4 则完全精确。证据说明须按分配保留严格校验，不能用插槽编号断定硬件故障。[第一片真实配对](alignment/v133_new_visual_motion/development/paired_clean20_plus20_20261120.json) · [原像素审计](alignment/v129_motion_correspondence/development/render_allocation_pixel_audit_20261120.json)

夹取抬升冻结探针 7195717 已真实完成，并通过独立 CPU 复算。仅本体、加入外部、加入腕部、双相机在 34 对相近位姿上分别正确 14、28、20、18；这些配对只有 10 个不同负例。按负例等权，腕部约 79.2%、外部约 66.7%、本体约 66.3%。真实未来标签只在纯离线回归中揭示，仍只把完整动作 MAE 由 0.04885 降至 0.04859，区间跨零；连续抬升与指间距目标没有改善。未提交新策略训练。下一方向从原始 clean 训练示范投影实际接近的夹取位置，CPU 7196004 已实际运行，先核对相机几何覆盖和偏移。[独立读出](alignment/v141_clean_carry_targets/verified_vision_readout.json) · [动作关联](alignment/v141_clean_carry_targets/clean_action_signal.json) · [空间几何](alignment/v142_projected_grasp/README.md)

双视角原 20k 同案比较 CPU 7196019 正常结束，固定 120 案配对 8 胜 10 负，背景 3 胜 3 负。新空间夹取 CPU 7196004 正常结束。隔离验证 124/124 个闭爪末端点落在当前腕部几何视锥，腕部位移中位数约 1.01 个原生 token，外部相机约 0.41，闭爪后第 16 步的腕部视锥覆盖则只有 89/124。此项确认近时距空间目标的几何覆盖，不能用于宣称 RGB 定位或控制改善。下一项是 clean 图像的像素方向与遮挡核验，再决定是否将目标用于动作实际读取的特征。[正式对照](alignment/v114_dino_spatial_relation/closed_loop/full_results/matched_comparison.json) · [投影资料](alignment/v142_projected_grasp/completed.json)

## 2026-11-20 实际原图坐标、机械手遮挡与百案动作保护

动作保护已复核 100 个固定 Plus。动作保护 65/100，原生 63/100，仅范数限幅 60/100。背景分别 14/32、12/32、12/32，动作保护相对原生 3 胜 1 负。最后两臂仍按原清单运行。腕部动作对应前 20 Plus 是 17/20 对同为 10k 的原生 18/20，一个背景纹理退化；两组 clean 均 20/20。剩余按原协议。[动作保护前缀](alignment/v123_action_protected_alignment/development/verified_prefix_clean20_plus100_20261120.json) · [腕部对应前缀](alignment/v129_motion_correspondence/development/paired_clean20_plus20_20261120.json)

夹取几何 H100 7196271 完成。六个校准标记的推理图像重投影最大误差 0.132 像素，两像素轴相对原生 OpenGL 缓冲反向。原始 LIBERO-10 clean 腕部视频与同时刻位姿的独立光流／极线核查中，33/35 个有效示范支持同样的两轴方向，中位残差 0.341 px，次优 4.051 px；另外 5 个运动或匹配不足。手部自遮挡为训练 191/538、独立验证 49/124，环境物体深度仍未知。修复前两次校准的 XML 参数回写精度和 NumPy bool 序列化错误，原始记录均保留。校准图像和标记不进入训练。[像素与深度](alignment/v142_projected_grasp/RGB_7196271/completed.json) · [原 clean 图像方向](alignment/v142_projected_grasp/dataset_pixel_axes.json)

纯任务、已用时与位姿在 124 个 clean 窗的位置平均误差为 0.703 个原生 token。只在离线动作关联回归揭示未来真实像面位置，原 8 步动作 MAE 0.04884→0.04586，首 4 步 0.04704→0.04314。它属于标签动作关联，不是部署结果。冻结当前腕部 H17 的局部读出已实现，空间顺序及局部权重 CPU 检查通过，原生宽视野同维度对照保留。原策略权重无更新。[纯本体与真实标签参照](alignment/v142_projected_grasp/pose_action_control.json) · [定位方法](alignment/v142_projected_grasp/wrist_readout.py)

冻结定位读出 H100 7196350 已实际启动。固定 538 个训练事件与 124 个隔离验证事件，使用原始 clean 图像、已核验的像素轴及原生 5k 权重。区域中心由按示范分折的本体模型给出，不读真实目标位置；局部／宽腕部摘要维数一致。主对照比较位置误差，另记录手部遮挡分项。无新增策略迭代或闭环成绩。[锁定计划与作业](alignment/v142_projected_grasp/wrist_readout_submission.json)



## 2026-11-23T21:03:09.835822+00:00 用户要求的 32-token clean 排查复核

存量六份来源 SHA 和五组 100 条真实 clean 起点／checkpoint／动作索引种子重新核对通过。同一 none20k 零更新恢复原生 784，5/20→20/20，15 胜 0 负。旧 32 只训练 475136 动作 Q/V LoRA，未完成完整动作头从头训练。归一化与动作执行既有审计未支持推理协议为主因。7238640、7241684 实测仍 JobHeldUser，Priority=0。本轮 0 新训练／0 新 rollout／0 新作业，旧结果不改。[本次核验](alignment/clean_interface_diagnosis_20261118/requested_review_20261123T210309Z/findings.md)。


## 2026-11-23T21:11:54.071113+00:00 现有背景迁移诊断完整收束

v511 两份 H100 7257738／7257739 和独立 CPU 7257740 全部完成。40 背景开发案中教师相对漂移更小，外部 40/40、腕部 29/40；时序变化方向余弦更好仅 14/40、6/40，十任务均值分别 3/10、0/10。真实数据支持检验当前空间键值目标，不支持宣称更好的未来动态教师或控制收益。本轮无训练更新，无新增计分 rollout，旧 32 不续训。CPU 7259502 已确认重复副本，字节保全合并 7259590 运行中。[结果](alignment/v511_joint_target_background_transfer/findings.md)。


## 2026-11-23T21:16:07.113129+00:00 存储保全完成，下一项配对协议固定但训练未恢复

CPU7259590 COMPLETED0:0，保留全部原路径和SHA的13组硬链接合并实减1,472,165,376B，团队399,922,315,776→398,450,150,400B。原v3／唯一内容均不涉及。[存储回执](alignment/storage_preservation_20261123/README.md)。下一项固定为v184共同10k权重及AdamW，两臂同序新增5000，其中16先资格；完整原生784，联合当前KV/V-JEPA2 clean历史，lambda0.001，真实GPU前缀验证后才条件复用原生15k基线。教师／层／主LR／动作头不再并改，执行无教师。当前因最新直接用户训练hold，0新优化更新／0新GPU提交。[具体协议](alignment/native_kv_alignment_followup/README.md)。


## 2026-11-23T21:35:04.782052+00:00 明确人类授权后，原生KV实验已启动真实Slurm链

直接人类回复解除训练暂停，仅作用于新配对实验，旧失败32和无关挂起任务不恢复。CPU7259951已COMPLETED0:0，三项真实CPU夹具、308/71划分、38份冻结来源和容量通过，预计399,762,150,400B<400GB。H100资格7259965已RUNNING，CPU7259966依赖资格，主5000候选7259967依赖CPU资格，CPU终点审计7259968，评测派发7260010依赖终点审计。保留共同v184权重/AdamW、原生784、原动作头、原动作/视频目标，仅新加lambda0.001当前KV关系。新控制成功率尚无，完成状态不能按排队或已分配推断。[真实入口](alignment/native_kv_alignment_followup/README.md)。


## 2026-11-23T21:49:14.731207+00:00 新KV资格保存前文件名错误已定位，原模型更新代码不改

原H1007259965完成16个无辅助真实更新且逐点复现旧native损失，在checkpoint前容量日志路径PosixPath+str处FAILED。0持久checkpoint、0候选对齐更新、0新rollout。16个丢弃更新及496分配H100秒保留，后续依赖全部未运行取消，不记策略失败。原协议和38份源码快照保留，仅修文件名括号；CPU7260523真实运行原save_checked提取函数的临时文件／模型写入测试并重做原三项夹具，已产生全部通过记录，完整容量复核还在进行。新资格7260524保留依赖等待CPU，审核7260525→主5000候选7260526→终点审核7260527→固定开发派发7260528。旧32／旧挂起分支不释放，唯一权重和正式结果不改。[实际错误与源码](alignment/native_kv_alignment_followup/recovery_7259965/failure.json) · [恢复链](alignment/native_kv_alignment_followup/recovery_submission.json)。


## 2026-11-23T21:51:41.460460+00:00 文件名恢复CPU已完成，H100恢复资格真实运行

CPU7260523 COMPLETED0:0／180秒，实际save_checked临时checkpoint及容量日志写入／恢复测试通过，原三项autograd与RNG夹具通过。只改training.py容量记录路径括号，41份当前来源逐个SHA已复核。新执行计划84bec32d54df7b00692aa3307c00de20652d94cf761f6b09bf23124d4062a85f；原ccb537及失败source快照保留。H1007260524已RUNNING计算节点010-20，新的候选优化与恢复尚未完成。7260525审核→7260526主5000→7260527终点审核→7260528固定140开发派发均依赖未运行；新成功率为空，旧失败32不续训。[恢复详情](alignment/native_kv_alignment_followup/README.md)。


## 2026-11-23T21:58:09.005062+00:00 新KV数据重复范围和汇总接口已实际核实

当前锁定5000更新是4880个不同窗口／308train episodes，全部308都覆盖三阶段，但与父策略v184上一段RGB窗口顺序完全重复；改变的是训练噪声和新辅助目标，不称扩大图像覆盖。独立验证仍71episodes隔离。CPU7260708对新汇总程序用临时旧结果完成整合测试：配对wins/losses／分母精确，错checkpoint拒绝，0新rollout。H1007260524仍真实运行，基线16更新已重现，当前进入实际保存／cold restore；本候选仍无新闭环成功率。[覆盖](alignment/native_kv_alignment_followup/training_coverage_contract.json)。


## 2026-11-23T22:07:45.325622+00:00 新KV两臂真实资格与独立CPU均完成

GPU7260524 COMPLETED0:0／766秒、CPU7260525 COMPLETED0:0／74秒。两臂各16保留更新、19实际调用，通过完整参数/AdamW/RNG/下一更新和cold restore；无辅助17前缀复现旧基线。候选辅助实际到video LoRA0.116076、bridge0.00397964。固定20验证窗MAE无辅助0.012751766／候选0.012732402，非闭环结论。7260526主5000暂受COE运行GPU分钟额度，已保留编号转ice-gpu/coc-ice，预算不缩减；还没主更新/新成功率。旧native15k教师指标只读补测7260847排队。[完整资格](alignment/native_kv_alignment_followup/qualification_findings.md)。


## 2026-11-23T22:12:07.991565+00:00 原预抓取切换clean20已独立完成，KV主线仍待调度

既有H1007256643和CPU7256644 COMPELETED0:0，原clean20/20／0切换／动作与native一致。原恢复链自动派发已锁定的Plus7260586–7260591及审核7260592，此次没有新增变体或提交重复评测。当前新KV5000主训练7260526和旧native教师补测7260847都仍Slurm Priority队列，真实主更新和新控制成功率为空。[旧控制真实结果](alignment/v494_pregrasp_policy_switch/clean_completion_findings_20261123.md)。


## 2026-11-23T22:20:28.861027+00:00 主训练保持有效队列，已完成旧OOD20分片核验

7260526主5000及7260847只读基线补测经最新sacct/squeue均PENDING/Priority，不重启或重复提交。根据真实完整5000旧作业6642秒和新smoke1.223秒/更新，允许3h最短backfill、4h最大；为适应1张空闲H100仅余7CPU的实际碎片，请求CPU8→6，数值线程8、源文件、5000步和teacher/loss全不改，非累计GPU预算。旧冻结切换首20Plus已由CPU7261154独立完成审核，18/20对18/20、0切换，无新收益；仅20子集，剩余100由原链排队，不能称全Plus成绩。当前新KV主更新及新闭环结果仍为空。[有效队列快照](alignment/native_kv_alignment_followup/latest_wait_snapshot.json)。


## 2026-11-23T22:36:07.517549+00:00 已有16步checkpoint的CPU机制补证完成

CPU7261528 COMPLETED0:0／78秒，三个checkpoint SHA/FP32/指纹逐一验证。候选−无辅助的参数变化相对普通16步更新L2：video4.98%、bridge4.51%、Q4.71%、V4.37%；视频B@A乘积差异5.00%。不支持“只被动作头吸收”，也不代表BF16特征／控制改善。主5000仍为同一7260526排队；CPU观察7261639只在授权COE提交名额实际释放时转派同一主作业，不修改其他项目／额度或重复提交GPU。H200当前也无可分配CPU，未迁移。[实际增量证据](alignment/native_kv_alignment_followup/matched16_parameter_effect.md)。

## 2026-11-24T02:22:21.194664+00:00 首个开发分片继续等待资源，新增只读clean梯度诊断已真实通过CPU并提交GPU

上一轮为实际进展：完整终点审核/曲线和time-only资源恢复已执行，不是重述准备。本轮先重新检查原GPU7266991仍真实PENDING；不会因排队或观察超时重启、补造成功率或改变固定140清单。

新增CPU7267260实际COMPLETED0:0/268秒，几何度量五项数值检查与数据/source/权重点核验通过；固定原训练前30行，30episodes/十任务各三个名义时间段，不依赖rollout成败。GPU7267423已提交ICE，COE首先被QOSMaxSubmitJobPerUserLimit拒绝，原错误保留。它只读三个已有权重点C0(10k)/matched15k/currentKV15k，同30clean窗、原action+video主目标和lambda0.001辅助梯度，共90测量；不训练、不生成新checkpoint、不评测Plus，不影响原评测。

该诊断将检查真实可训练参数上的梯度量级/方向与保存的AdamW二阶矩度量。后者不是实际AdamW更新或控制因果证据，禁止由CPUfixture、梯度方向或辅助下降直接宣称OOD收益。全部GPU恢复/梯度/状态不变测量当前尚未运行，不提前报告结果。[固定范围与限制](alignment/native_kv_alignment_followup/gradient_diagnosis/README.md) · [真实提交](alignment/native_kv_alignment_followup/gradient_diagnosis/submission.json)。


## 2026-11-24T02:23:53.263196+00:00 首个开发GPU分片已真实启动

Slurm7266991真实RUNNING在compute-node，分区coe-gpu/coe-ice，time-limit00:40:00。CPU迁移桥在允许名额出现后成功使用获准COE队列；实际GPUpreflight已打印AUTHORIZED_H100_ALLOCATION。当前仍初始化，尚无完成trial和新成功率。前面本轮开始时的PENDING是历史观察，不是当前状态。

只读梯度诊断CPU7267260已COMPLETED268秒，GPU7267423已实际提交，当前测量仍not run；其固定90测量不会更新策略，也不影响140开发评测。完整新模型/原始正式结果都保留，目标尚未实现。[真实GPU启动观察](alignment/native_kv_alignment_followup/development/first_actual_GPU_start.json) · [诊断契约](alignment/native_kv_alignment_followup/gradient_diagnosis/README.md)。


## 2026-11-24T02:30:19.321939+00:00 新候选首片通过真实部署/重置/IPC，进入实际scoring

H1007266991仍真实RUNNING。持久状态已进入scoring，模型SHA与锁定15k终点一致、参数指纹与冻结评测plan一致；actual reset proof四次全部exact，IPC_action_equivalence的物理动作bitwise_equal为true。已进入真实trial执行，当前观察完成3条，分片审核尚未完成，不提前给整体clean/OOD成功率。读出的是实际GPU文件，不是CPU夹具或旧模型结果。

只读梯度GPU7267423仍pending；本轮尝试把这一个自己的待运行请求迁移COE被QOS配额拒绝，原ICE40分钟请求保留，没有取消/重提/改其他项目。原140案例与模型/动作/RNG协议均不改。[真实部署观察](alignment/native_kv_alignment_followup/development/deployment_observed_7266991.json)。


## 2026-11-24T02:38:04.769759+00:00 新clean20已实际完成并审核：20/20，首个OOD分片已提交

首片GPU7266991实际COMPLETED0:0/973秒；冻结控制器已生成verified_shard0，全部20条clean结果合法、checkpoint/protocol和case列表一致。新候选20/20，共同v18410k20/20、匹配无新增KV15k20/20（两者复用旧已核验结果，不算新seed/新rollout），配对新增成功0/失去成功0。此开发小样本只说明未观察到clean成功率下降，不能证明普遍等价或OOD收益。

原控制器已自动提交第一片OOD GPU7267889，剩余120个固定Plus案例尚未完成。只读梯度GPU7267423仍排队，无测量结果；没有加步数或修改模型/教师/loss/动作头/数据和case清单。全部科学源保持冻结。[clean原始来源与说明](alignment/native_kv_alignment_followup/development/clean_findings.md)。


## 2026-11-24T02:51:25.385939+00:00 只读梯度结果审核已接入并通过CPU检查，两个GPU请求仍排队

OOD7267889、只读梯度7267423均由实际Slurm确认PENDING，原调度器7260528仍RUNNING；不是失败/停止，不重启或重投。已完成clean20/20结论不变，新OOD和梯度结果为空。

新增独立CPU审核将严格检查所有90固定点/窗口和全部参数组、原始标量计算及GPU状态不变凭据，不选择有利行。新汇总器代码审查复现了generator无len的错误，原源码/实际TypeError/旧标量fixture收据保留；只影响尚未执行的后处理。修复后CPU7268137实际COMPLETED0:0，新检查涵盖generator、unavailable渲染、各向异性/零梯度与错误cosine/范数/非有限值拒绝。它不替代真正GPU梯度证明。

真实CPU后处理7268180已提交，严格afterok GPU7267423+CPU7268137，尚未运行。没有任何策略更新、新checkpoint、Plus训练或新case选择，原140比较保持冻结。[审核提交](alignment/native_kv_alignment_followup/gradient_diagnosis/review_submission.json) · [问题复现与修复范围](alignment/native_kv_alignment_followup/gradient_diagnosis/analysis_recovery/README.md)。


## 2026-11-24T03:20:40.753077+00:00 首个OOD分片已真实获配H100，正在初始化

原GPU7267889在compute-node实际RUNNING，使用coe-gpu/coe-ice，固定TimeLimit00:40:00；不是补跑或新策略。原140开发调度7260528正常运行，clean20/20已完成，第一片OOD尚无经过审核的trial或成功率。只读梯度GPU7267423仍PENDING，未推断其结果。此前PENDING为历史观察，未因等待重启或修改案例/协议。[实际OOD启动观察](alignment/native_kv_alignment_followup/development/first_OOD_GPU_start.json)。


## 2026-11-24T03:27:16.271413+00:00 首个OOD仍初始化；只读诊断队列桥已实际启动且保护检查通过

原OOD GPU7267889在H10001313实际RUNNING，已完成C0暂存校验135.906秒，尚无完成且经过审核的OOD trial。不是新模型或补跑；原固定140清单、动作协议与source52未改。

只读诊断GPU7267423仍PENDING。观察到较新的评测通过允许的COE迁移启动、较早诊断仍留ICE，新增单请求CPU桥7268952已实际RUNNING并生成admission.json，归属、具体Command、运行中/held/其他项目的拒绝检查通过。它只尝试将原诊断请求迁入COE，Slurm配额拒绝会保留原请求；不新建GPU、不取消、不release或提优先级，不修改模型、数据、原评测控制器和旧held支线。

首次CPU桥提交带历史CPU7267260依赖被Slurm拒绝；已从sacct确认该CPU真正COMPLETED0:0后去掉已满足的调度依赖，实际worker启动仍再次核对。原错误、重试参数和范围保留。[提交与恢复](alignment/native_kv_alignment_followup/gradient_diagnosis/queue_bridge_submission.json) · [实际保护检查](alignment/native_kv_alignment_followup/gradient_diagnosis/queue_bridge/admission.json)。新OOD成功率与90梯度结果仍为空。


## 2026-11-24T03:28:40.461707+00:00 较早只读诊断已成功迁入获准COE，仍待并发资源

CPU队列桥7268952的实际scontrol迁移返回0；原只读GPU7267423现为coe-gpu/coe-ice，未取消重提。当前状态PENDING，Reason=MaxGRESRunMinsPerUser；提交名额问题已解除，但仍须满足Slurm并发资源限制，不是本项目GPU小时预算用尽，也不代表90测量已完成。Scope保护不触碰模型、case或其他项目。[实际迁移凭据](alignment/native_kv_alignment_followup/gradient_diagnosis/queue_migration_accepted.json)。

首个OOD GPU7267889继续在H10001313真实运行，持久状态仍是reset、0已完成trial；以接下来的actualreset/IPC/逐例文件为证，不推测成功率。clean20/20既有结果不变，原140和源码保持冻结。


## 2026-11-24T03:35:39.748681+00:00 OOD已真实执行，90只读诊断也已获配GPU

OOD GPU7267889通过实际四次严格reset、IPC物理动作逐值相等和固定15k checkpoint/fingerprint验证，持久状态scoring，当前记录14条；完整分片尚未审核，不报告整体OOD成功率。已记录的真实520step策略失败按原规则保留，不重跑改善分数。

只读梯度GPU7267423已在H100 compute-node实际RUNNING、获准COE，处于初始化。CPU桥合法迁移已完成，不再以排队当作它的当前状态；90测量仍未产生，不能把CPU数值fixture当作模型梯度。原后处理7268180继续等待该GPU成功结束，全部90固定窗口/点和状态不变证明缺一不可。

两个GPU并行、未增加训练步数或新策略，没有把Plus进入训练。模型/教师/损失/初始点及原140案例不变，clean20/20已完成结论仍有效，OOD和梯度不提前解释。[实际并行观察](alignment/native_kv_alignment_followup/parallel_actual_GPU_progress.json)。


## 2026-11-24T03:52:23.150377+00:00 首20 OOD与全部90梯度测量均已真实完成并审核

OOD7267889实际COMPLETED0:0/1125秒，首片20case候选17/20、匹配15k17/20、共同10k18/20；相对匹配逐例完全相同。只完成前两个任务为主的预定首片，剩余100 OOD未完成，不能外推全120或完整Plus。下一片GPU7269410已由原控制器提交。

只读诊断GPU7267423 COMPLETED0:0/512秒，三个checkpoint各30窗全部90测量齐全，三份参数/AdamW/RNG不变证明通过；独立CPU7268180 COMPLETED0:0/1秒，全部case矩阵和450参数组标量检查通过。全参数加权辅助/主梯度中位0.486%/0.547%/0.547%，cosine近正交，既不能由负号计数称强冲突，也不能当作实际AdamW更新或OOD因果。

有依据的单一后续候选仅提高固定权重0.001→0.01，其他方法因素/共同初始化/5000预算/样本及噪声顺序保持。基于clean梯度的代数缩放已实际完成，不是训练结果；尚未启动训练，先完成原全部140、容量和保存恢复资格。不是用户审批新门槛，沿用既有广泛授权。[诊断解释](alignment/native_kv_alignment_followup/gradient_diagnosis/interpretation.md) · [20例子集真实对照](alignment/native_kv_alignment_followup/development/first20_OOD_findings.md) · [条件后续契约](alignment/native_kv_alignment_followup/weight_scale_preview/conditional_followup.json)。


## 12 月 7 日 · 合爪前位置补偿的固定 clean 对照

仅用 308 条原始 clean 示范标定，302 条提供合格的首个合爪时点。70 个独立 clean 开局中，原时序与等时等待均为 53/70，位置补偿为 55/70，只有四案触发。两条新增成功来自同一任务，零回归，低于事先锁定的三条净改善门槛。已解封面板上按固定规则复现 18 个抓取窗口，11 案有足够时长。双侧接触且物体移动超过 2 cm 的数量为 5、4、4。6 条可测的原漏抓案在三组均未抓稳。无新增 Plus 完整策略评分。另封存的 306 条保留未评分。[配对结果与作业证据](/path/to/reports/cosmos_close_clock_dec07/findings.md)

## 12 月 7 日 · 用目标局部 DINOv2 特征选择原始示范

CPU 7624223 完成并逐条独立核验。用 308 条原始 clean 示范和 1,075 条物理候选迁移拟合，独立 70 个 clean 开局上的 233 条既有候选用于验证。匹配几何、整图、目标局部和打乱目标的选择成功分别为 57、59、58、55。目标局部排序准确率从 65.7% 升到 67.6%，改变 10 条选择，净增一条、零回归，未通过固定门槛。Plus 完整新评分为零，306 个保留案例未用。 [固定实验与逐例结果](/path/to/reports/cosmos_visual_donor_metric_dec07/findings.md)

## 12 月 7 日 · 给 clean 示范迁移增加任务阶段监督

从原始 308 个 clean 开局的 1,075 条已验签动作回放提取抓持、运输和终止任务谓词。短测 7624329 已完成，三开局十条命令及结束结果精确复现。十任务数组 7624330 均已运行。拟合 7624421 和共享归档 7624455 等待真实依赖。按固定协议保留 binary 对照和错配进度对照，还没有 70 案的选择结果或新的 Plus 结果。 [证据与作业状态](/path/to/reports/cosmos_phase_donor_dec07/status.md)

## 12 月 7 日 · 最新独立面板的跨策略任务目标诊断

98 条已打分对照轨迹的原动作和退出状态已按案复现。52 条当前图像主 OOD 失败中，23 条有现成替代策略完整成功。29 条三组共同失败中只有 4 条的终点目标可分布在不同轨迹上全部覆盖，24 条至少有一个目标始终未达到。27 个共同未达可移动目标里，14 个曾在某个条件中双指抓稳，20 个曾移动超过 2 cm，二者按独立条件计数。无新策略评分或训练，306 个保留案未用。[完整检查](/path/to/reports/cosmos_cross_actor_goals_dec07/findings.md)

## 12 月 7 日 · 原始 clean 同目标的两相机表示对齐

7624841 完成。从 308 个原始 clean 示范提取 921 个双相机共同可见目标拟合 16 维共同表示。69 个固定独立验证开局可测。原宽度、独立 PCA、正确配对及错配控制的双视角误差为 0.550、0.611、0.612、0.599 cm，仅腕部为 0.956、0.988、0.980、0.968 cm。未达到已锁定的联合条件，无新增 Plus 评分。 [完整方法和验证](/path/to/reports/cosmos_paired_view_alignment_dec07/findings.md)

原阶段监督数组到期。六个任务的 175 个 clean 开局与 603 条完整动作标签已落盘；任务 0、4、5、7 超时。恢复 7625050、7625052、7625054、7625056 仅补这四任务，拆成不重叠的 16 个子片，已有 11 片获配 CPU。原拟合已因依赖撤销，7625058 等待恢复合并。尚无新排序成功数或正式 Plus 策略结果。[恢复记录](/path/to/reports/cosmos_phase_donor_dec07/status.md)

## 12 月 7 日 · 阶段监督排序完整验证

训练 1,075 条原始 clean 轨迹全部恢复并核验。二元监督 57/70，真实阶段监督 58/70，错配阶段 60/70。真实阶段净增一条，未达到固定的 Plus 准入条件。条件调度结束且未发 GPU 评测。[完整实验](/path/to/reports/cosmos_phase_donor_dec07/findings.md)

## 12 月 7 日 · 运输失稳的配对降速测试

已解封的 15 个失稳开局来自 10 个不同物理初态。拆分位姿指令后，8/14 在原开爪时仍有持续双指接触，原动作 3/15，等时等待 2/14。两种干预分别有一个同案在原开爪前完成。拆分的八个抓持保留案全部是杯子放盘，仍未完成该目标。该物理对照没有新增正式 Plus 策略得分。[逐案与等时对照](/path/to/reports/cosmos_carry_pacing_dec07/findings.md)

## 12 月 7 日 · 抓持后的杯盘水平对位对照

八条保住抓持的减速轨迹在开爪后 24 步内都发生杯盘接触，但都未进入 3 cm 水平范围。用真实坐标做 12 步水平修正，终点放置为 6/8，等时等待为 1/8。整任务为 4/8 对 1/8，两种条件互相比有四案转胜、一案转败。只用原始 clean 双视角观测拟合杯盘修正，实际超出容差的验证误差为等权 1.010 cm、边界加权 0.976 cm、错配 1.207 cm。加权相对等权的差未达到 0.15 cm，未推进到线上策略。无新增正式独立 Plus 策略评分。[物理证据](/path/to/reports/cosmos_carry_pacing_dec07/findings.md) · [Clean 读出](/path/to/reports/cosmos_plate_margin_dec07/findings.md)

## 2026-12-07 当前视觉杯盘修正已完成配对 clean 回放

八个固定 clean 起点四臂共 32 条有效，原始／等时等待／几何修正／视觉修正整任务 4／5／3／4，结束杯盘谓词 4／5／5／5。四次触发中，三个开夹点尚无双指同时接触。视觉修正未过预先固定的推进规则。没有新增 Plus 正式成绩，也未访问封存 306 案。7625812_0 和 7625835 均完成，失败的数组作业 7625812_1 与重试均保留。前序共享归档 7625525 和 7625651 完成，总占用核验为 399,480,121,856 bytes。[完整判读与日志](/path/to/reports/cosmos_observed_placement_dec07/findings.md)

## 2026-12-07 当前视觉接触读出与开夹前缀迁移已完成

原始 clean 254 train／56 val 示范与 1,659／732 窗。局部视觉／仅本体 history AUC 0.95468／0.94825，配对区间含 0，未过推进门槛。38 个已验证实际开夹前缀中 31 稳定、7 未稳定。局部、本体、全图误判抓稳各 5/7、7/7、4/7，真实稳定检出 30/31、31/31、31/31。只平衡训练闭合时长后，本体误报 1/7，检出降到 22/31。无策略更新，零新增 Plus 成绩。私有共享归档作业 7626150 尚待最终容量回执。[实验与逐例结果](/path/to/reports/cosmos_visual_grasp_guard_dec07/findings.md)

共享归档 7626150 已完结，四个新读出资产回执核验成功。团队当前 399,482,417,664 bytes。

## 2026-12-07 两种 clean 来源减速规则的官方开发动作带对照已完成

基于 clean 动作强度和基于原始 clean 参考示范的开夹计划分别触发 117、160 案，共 831 条原始、等时等待和拆分物理回放。固定 40 clean、240 非布局 Plus OOD 旧开发起点。强度拆分为 clean 38/40、OOD 176/240；开夹计划拆分为 34/40、170/240；原始 38/40、188/240。开夹计划在同源时刻仍双指接触 112/148 对原始 106/148。两组拆分新增转败均在原动作带耗尽时止，不能代替实时策略结局。均未达推进门槛，不新增正式闭环成绩。保留 306 案，原始阈值只用 clean 训练。已取消错配任务编号的作业，修复后独立验明全部有效作业。 [完整证据](/path/to/reports/cosmos_release_clock_pace_dec07/findings.md)

## 2026-12-07 固定动作带截尾的真实闭环对照完成

已暴露 7 个机制诊断案例的 21 条新真实闭环全部通过。四个按固定带转败选出的 clean，原始／等待／拆分均 4/4。三个按固定带转胜选出的 OOD 为 0/3、2/3、1/3。干预后重新读取真实观测并生成不同动作包，原动作前缀全部逐元素核验。无新增训练。冻结等时等待在完整已暴露 280 案直接开发评测，7627540 pilot 运行，16 生产 GPU 分片和报告 7627557 依赖；无新完整面板成绩、306 保护案仍未读。 [全部诊断证据](/path/to/reports/cosmos_live_release_pace_dec07/findings.md)

七案私有归档完成，21 个闭环动作数组均已校验，共享总占用 399,482,957,824 bytes。面板 pilot 7627540 已通过，分片开始实际运行。

## 2026-12-07 完整等时等待真实闭环门槛检查完成

在 280 个已暴露官方 Long 开局上完成 160 个触发配对的独立动作审计。153 对为新跑，合计 306 条新闭环；七对精确复用，120 案未触发等价复用。Clean 两臂均 38/40，OOD 均 188/240，三胜三负，配对任务区间 −2.50 到 +2.08 个百分点。未达净增八案门槛，保护的 306 案未用。RGB 恢复及子进程入口修复均只补缺，结果汇总 7627557 完成。 [完整评测](/path/to/reports/cosmos_live_wait_panel_dec07/findings.md)

六个翻转案例的 CPU 阶段诊断 7628101 已通过，复现 12 条动作轨迹的评分结局。五个终点未满足的物体目标此前均出现持续双指接触和超过 2 厘米的物体位移，另两个未满足条件为微波炉门未关。私有归档 7627795 已独立核对文件哈希和索引，团队实占 399,486,049,792 字节。 [阶段回读](/path/to/reports/cosmos_live_wait_panel_dec07/flip_stage_findings.json) · [归档回执](/path/to/reports/cosmos_live_wait_panel_dec07/shared_receipt.json)

## 2026-12-07 腕部坐标对齐与现有独立面板起点核验

新读出用原始 clean 的 208 条示范、514 个顺序观测对拟合。7628255 完成，独立脚本复算 106 个验证对。主时点水平误差为原单帧 0.730 cm、两帧直接平均 0.690 cm、腕部对齐 0.680 cm；未过预定的实际执行状态验证门槛。零新闭环，零策略训练更新。首次启动错误和修复日志保留。[对齐结果](/path/to/reports/cosmos_wrist_frame_alignment_dec07/findings.md)

7628320 核对项目内先前已查看的 312 个配对结果。40 个主要物理起点每个有六种扰动和对应 clean，按任务和物理起点共同重采样。当前图像系统相对原生为 +21.25 个百分点，区间 +4.58 至 +36.25。相对匹配均值为 +4.17，区间 −7.08 至 +15.42。原始计分和封存评测不变。[敏感性结果](/path/to/reports/cosmos_released_robustness_audit_dec07/findings.md)

## 2026-12-07 抓取前分视角融合通过原始 clean 定位验证

7628473 已完成。原始 308 条 clean 训练示范的 485 时点拟合，独立 69 条的 110 时点验证。原首帧 0.568 cm，学习联合时点融合 0.565 cm，新增分视角融合 0.527 cm，八项任务改善，clean 无报警。独立逐例复算通过。既有两臂的 25 次历史回退物理回读 7628577 已完成。旧对齐头 22 次中 17 次实际物体位移小于 0.25 cm，四次转胜全部在此组。待完成的新读出 shadow 共有 317 个旧时点；7628611 已运行。尚无新增策略成绩或封存结果。[证据](/path/to/reports/cosmos_preclosure_view_fusion_dec07/findings.md)

抓取前融合完整读出核验 7629055 已完成。221 个旧开发开局、317 个时点原头数值逐值复现。新融合 15 个 OOD 开局触发，15 个有读出的 clean 开局均未触发。第八片写完 22 个合格收据后达时限，独立计数后保留结果。320 个旧开发案例中 28 个真实闭环已冻结，试跑 7629427 已运行，后续 7629445–49 和汇总 7629450 依赖。零新完整闭环分数、封存案例未读。[逐案读出与协议](/path/to/reports/cosmos_preclosure_view_fusion_dec07/findings.md)

抓取前分视角融合正试已完成 28 条真实闭环，另 292 条为同契约等价复用。旧开发集原策略/旧对齐/新融合 clean 各 38/40，主要 OOD 185/240、187/240、183/240，布局各 35/40。新融合对旧门控新增两胜六负，未过冻结的净增三案门槛。第 5 片首次双相机复位失败，仅恢复缺项。独立核验 7629604 正常退出。物理回放和私有归档另走 7629667–69。封存评测无新增读出。 [全量、配对区间和动作回退分解](/path/to/reports/cosmos_preclosure_view_fusion_dec07/findings.md)

## 12 月 7 日 · 放置过程的视觉排序与首帧校准

仅用原始 clean LIBERO-10 拟合。308 条训练示范提供 501 对真实前后帧，70 条独立验证示范提供 112 对。固定网格 DINOv2 分数的正确排序为 112/112，加入时序配对损失后放置转折准确率仍为 92.33%，误报率仍为 10.06%。同轨迹首帧校准将转折准确率提高到 93.29%，单当前分数校准为 92.43%，同任务错配首帧为 92.77%。真实首帧误报率为 9.02%，另两组为 10.76% 和 10.06%。两组新方案均未达冻结准入。无新增闭环、Plus 训练输入或封存测试评分。[配对训练](/path/to/reports/cosmos_placement_transition_dec07/findings.md) · [首帧校准](/path/to/reports/cosmos_placement_reference_dec07/findings.md)

两组权重与折外验证结果已验签并存课程共享盘。实际占用 399,487,583,232 字节，低于 400 GB。 [共享盘回执](/path/to/reports/cosmos_placement_transition_dec07/shared_receipt.json)

## 12 月 7 日 · 背景纹理失败的双指接触复盘

40 对相同物理开局的背景／clean 存档轨迹全部复现，80 条实际物理回放，共 1,627 CPU 秒。背景原生 6/40、守卫 28/40，前者六条成功全部由后者覆盖。12 个背景失败中，11 个开局出现 13 个从未达成的可移动物体谓词。8 个闭夹期间双指均未接触目标，2 个只有单指，3 个曾连续双指接触。同一目标的 clean 对应轨迹有 12 个形成双指接触。旧几何检测的六个近目标闭夹中，四个实际没有触到，两个只有单指。其中仅一案出现持续单指且未转为双指，clean 对应案在几乎同一步也先单指。25 对开局同时改变控制器路由，另 15 对保持检索大类，分层结果独立复算。零新策略评分、零 Plus 训练和封存访问。[全部证据](/path/to/reports/cosmos_pad_contact_dec07/findings.md)

## 12 月 7 日 · 合爪前双视角匹配、真实位移校准与局部物理干预

7630976 在原始 308 条 clean 训练、69 条可测 clean 验证示范上完成原加和／同坐标双视角乘积／错位乘积对照。平均水平误差为 0.717／0.674／0.699 cm，首帧保留为 0.568 cm。新方法没有达到冻结的两项误差门槛。7631126 使用同一 308 训练示范的 659 条真实早晚配对，其中 40 次实际位移至少 1 cm。15 个自然移动验证样本中 6 个超出旧网格，学习置信融合的误差为 8.973 cm，固定融合为 9.038 cm；小位移组 0.689 对首帧 0.578 cm，未达到推进条件。7631067 完成 4 个已暴露背景失败的原动作／等时等待／真值水平纠偏，持续双指分别为 0／0／1，恢复的摩卡壶移动 16.97 cm。共用原动作前缀和后续 40 步逐案验收。局部干预使用真值，仅是物理诊断。零新策略评分、Plus 训练输入和保护案例访问。[双视角匹配](/path/to/reports/cosmos_dual_view_contact_match_dec07/findings.md) · [真实位移校准](/path/to/reports/cosmos_clean_motion_trust_dec07/findings.md) · [局部物理对照](/path/to/reports/cosmos_close_pose_oracle_dec07/findings.md)

旧 9×9 网格的几何误差下限已用干净真值独立核验。6 个网格外移动样本即便取最近的格内点，按示范平均仍至少偏差 16.32 cm。这里是当前固定候选范围的限制，不能用重新调融合系数解决。[验证记录](/path/to/reports/cosmos_clean_motion_trust_dec07/grid_range_verified.json)

两项 clean 训练权重与验证结果均已私有归档并验签，共享盘实际 399,487,695,872 字节。双视角个人重复权重按字节比较后清理。

## 12 月 7 日 · 真实位移的宽范围三维目标搜索

7631374 完成。只用 308 条原始 clean 训练示范的 659 个早晚配对。15 个真实移动验证样本上，同训练窄网格 8.078 cm，直接宽网格 1.426 cm，自适应宽网格 3.579 cm。6 个原网格外样本中宽网格直接定位 4/6、自适应 2/6 在 3 cm 内；静止自适应 0.556 cm，首帧 0.578 cm。仅扩范围、保留旧视觉权重的对照在静止组严重退化。独立复算全部 151 条定位值。首次作业 7631364 收敛验收退出，调紧同一目标的求解精度后跑通。宽网格权重私有归档，团队实占 399,488,367,104 字节。清理 60 个可再生项目缓存恢复个人 scratch 写入。旧开发前缀锁定 40 个背景及 15 个 clean 检索开局，试跑 7631478 正在运行，后续 7631479／7631493／7631538 依赖其实际验收。无新完整策略评分，无保护案例访问。[原始 clean 结果](/path/to/Conv_AI/alignment/research_week_20261204/wide_clean_relocalization_20261207/findings.md) · [执行前缀协议](/path/to/Conv_AI/alignment/research_week_20261204/wide_clean_relocalization_20261207/prefix_protocol.md)

## 12 月 8 日 · 宽网格实际背景前缀与书本物理离群复盘

7631478、有效数组分片与独立恢复 7631645 完成全部 55 开局／80 检查，逐帧核对两相机和本体哈希与旧回执一致。背景 40 案 60 检查只有一个真实位移 ≥1 cm，clean 15 案 20 检查也只有一个。两类预测更新上限 0.822／0.690 cm，均低于固定 2 cm。闭环调度 7631538 明确未提交策略。保留全量背景第一帧／自适应平均误差 15.519／15.451 cm；网格内 39 案 59 检查的描述性误差为 0.868／0.801 cm。物理作业 7631740 对离群书本比较同物理开局的 clean 和背景原生／守卫四条已存动作，全部在第一步显著移动且没有指垫接触，第 40 步位移同为 587.12 cm，原失败照常计入。所有旧评分和保护清单未改。两份负采样复现均过 clean 门槛，未用于重选主模型。[本轮完整报告](/path/to/Conv_AI/alignment/research_week_20261204/wide_clean_relocalization_20261207/findings.md) · [物理复盘](/path/to/Conv_AI/alignment/research_week_20261204/wide_clean_relocalization_20261207/outlier_verified.json) · [三个定位种子](/path/to/Conv_AI/alignment/research_week_20261204/wide_clean_relocalization_20261207/replica_findings.md)

12 月 8 日：7631478、有效数组分片和独立补跑 7631645 完成全部 55 个旧开局和 80 条检查，当前图像及本体哈希均与旧回执逐值一致。60 个背景检查中只有 1 个目标真实移动 ≥1 cm，是第 40 步离开搜索范围约 587.12 cm 的书本。7631740 验明同初态 clean 与背景、原生与守卫四条旧动作在首步均发生跳离，均无指垫接触，原真实失败保留。完整背景第一帧／自适应误差 15.519／15.451 cm；网格内 39 案为 0.868／0.801 cm。背景与 clean 最大预测移动为 0.822／0.690 cm，原锁定 2 cm 阈值零触发。汇总 7631493 与门槛执行 7631538 完成，未提交新策略闭环，独立 306 案未用。两次负采样复现均通过 clean 准入，主模型不变。所有训练权重和原始执行证据均已私有验签，共享盘实际 399,488,602,624 字节。[完整报告](/path/to/Conv_AI/alignment/research_week_20261204/wide_clean_relocalization_20261207/findings.md) · [三种负样本种子](/path/to/Conv_AI/alignment/research_week_20261204/wide_clean_relocalization_20261207/replica_findings.md) · [执行归档验签](/path/to/Conv_AI/alignment/research_week_20261204/wide_clean_relocalization_20261207/execution_shared_receipt.json)

## 12 月 8 日 · 后续抓取前的宽搜索读回

从同一旧开发面板的 40 个 clean 和 40 个背景纹理开局，按动作前缀与 clean 示范计划锁定下一个计划目标，得到 6 个 clean 和 24 个背景开局。GPU 7632105、7632103、7632104 全部完成，累计 1,068 H100 秒。严格核对起始双摄像头、本体、物理状态和原动作哈希。背景目标无一移动达到 1 cm，最大 0.322 cm。首帧沿用、当前窄搜索、当前宽搜索的背景平均定位误差分别为 0.614、0.881、1.593 cm。宽搜索在 6 个背景、3 个 clean 开局给出至少 2 cm 的位置修正，9 例都使估计变差。按预先冻结的门槛，不提交这一调整的闭环分支。新增策略评分、Plus 训练输入和独立 306 案的读取均为零。此处结论限于可按原动作前缀确定下一目标的检索轨迹。[逐例回放](alignment/research_week_20261204/late_target_readback_20261208/verified.json) · [入选规则与来源哈希](alignment/research_week_20261204/late_target_readback_20261208/lock.json)

后续抓取读回的三份原始分片日志与完整逐例结果已在私有共享盘按 SHA-256 核验归档，共享空间现占 399,488,637,952 字节。[原始证据](/path/to/shared/assets/cosmos_visual_alignment/wide_relocalization_dec07/late_target_readback_20261208.tar.xz)

## 12 月 8 日 · 首目标损失阶段与同轨迹高度对照

40 个旧背景开局逐目标核对 clean 计划和既有双指接触记录。16 个开局只有一个可移动目标，24 个用原始夹爪动作前缀的 clean 示范一致性归因。12 个所有旧路径均失败的背景开局中，7 个首目标从未持续双指抓持（5 个无指垫触碰、2 个只触碰一侧），3 个有持续接触但没放好（其中 2 个先移动、后稳定接触），1 个放到后失去，1 个保住首目标但全任务失败。同原始起点的 clean 配对有 11/12 保住首目标。

四个先前近目标而无指垫接触的旧开局，原动作、已有特权 XY、相同 XY 加有界 Z 使用相同物理开局、接管前命令和原动作尾段，最多执行 520 步。末帧保住目标及整任务成功均为 0/4、1/4、0/4。XY 的摩卡壶在 414 步完成，加入 Z 失去这一成功。加入 Z 让另一个汤罐抓稳、抬高并保持至开爪，但未放到目标区域。实际 Z 位置相对 XY 下降约 0.16 到 0.78 cm。结论限于该 8 步校正。未准入新的高度读出训练。7632399、7632402、7632398、7632400 均完成，合计 928 CPU 秒。真值只用于物理诊断，本轮 0 GPU、0 新策略评分、0 Plus 训练输入，独立 306 案仍封存。共享空间实占 399,488,727,040 字节。[逐例和原始日志](/path/to/shared/assets/cosmos_visual_alignment/wide_relocalization_dec07/first_stage_dec08_results.tar.xz) · [个人项目源码](/path/to/Conv_AI/alignment/research_week_20261204/first_stage_dec08_source.tar.xz)

等时等待的完整尾段补齐。7632532、7632531、7632529、7632530 均完成，共 390 CPU 秒。同一物理起点、8 步插入时间和截断后的原始动作尾段下，等待为 0/4，XY 为 1/4。仅 XY 条件救回摩卡壶个案，使用特权位置，属于物理机制证据。没有修改策略、训练数据、老评分或保留面板。共享空间实占 399,488,748,544 字节。[逐例配对及原始日志](/path/to/shared/assets/cosmos_visual_alignment/wide_relocalization_dec07/first_stage_equal_wait_dec08.tar.xz) · [个人源码](/path/to/Conv_AI/alignment/research_week_20261204/first_stage_equal_wait_source.tar.xz)

## 12 月 8 日 · Clean 接触位置读出与老轨迹迁移

308 条原始 clean 示范拟合接触手位相对目标中心的平均偏移。70 条独立 clean 示例，首帧冻结 DINOv2、任务均值视觉、乱配视觉、本体对照的水平误差依次为 1.233、2.123、2.295、1.532 cm。冻结接触窗中每任务只有一个首目标角色，因而细分角色的偏移与按任务的偏移相同。在四个旧物理开局中，仅三案有首目标角色的 clean 支持（24、35、27 条）。在相同原动作及 8 步 XY 校正规则下，视觉与任务均值两组都在同一摩卡壶开局抓稳并保住首目标，整任务均 0/3。两组的有界平移建议相差 1.09 至 1.59 cm。7632704、7632703、7632705 共 224 CPU 秒全部结束。这仍是固定已暴露动作后段的机制对照。无 Plus 训练数据、无新增完整策略得分、无新保留集访问。共享空间实占 399,488,768,512 字节。[逐例误差、动作与终局](/path/to/shared/assets/cosmos_visual_alignment/wide_relocalization_dec07/clean_contact_transfer_dec08_results.tar.xz) · [个人源码](/path/to/Conv_AI/alignment/research_week_20261204/clean_contact_transfer_source.tar.xz)

摩卡壶个案完整谓词复核，CPU 7632750 完成，72 秒。原动作使炉具开着并在第 409 步放好第二壶，首壶一直未完成。特权 XY 在第 184 和 414 步依次完成两壶。任务均值和视觉分别在第 180 和 181 步完成首壶，第二壶均未达成。全部条件炉具谓词保持为真。按原命令执行的后续段会接收到不同物理状态，结果不能分辨是哪种状态变量造成第二壶失败。共享盘归档前实测 399,488,768,512 字节，本档新增文件和目录项预算不超过 3,145,728 字节。[三谓词逐案证据](/path/to/shared/assets/cosmos_visual_alignment/wide_relocalization_dec07/moka_terminal_readback_dec08.tar.xz) · [个人源码](/path/to/Conv_AI/alignment/research_week_20261204/moka_terminal_readback_source.tar.xz)

## 12 月 8 日 · 首壶放置后切回 Cosmos 的闭环对照

冻结四个已暴露的同任务背景开局与其四个同物理 clean 配对。既有检索策略两臂共享 clean 首抓模板、八个开爪 XY 校正命令和种子规则。实验组在计划放爪之后，使用实时双相机和本体的 clean 训练读出，连续两个动作块概率不少于 0.5 才切回原生 Cosmos。切换前动作和初态逐值一致。16 条有效完整策略轨迹，clean 均 3/4，背景保持检索 2/4，视觉重规划 1/4，零救回、一例回归。同起点旧策略历史值为 clean 4/4、背景 3/4，该参照没有本轮共有的首抓改动。

物理诊断确认六次切换中四次在实际完成首壶后、两次为误触发，各有一个 clean 和背景误触发。回归 plus_long_0136_i26 切换时已经放好首壶，终点保住首壶，但第二壶未完成。焦点 plus_long_0113_i17 两臂均未完成首壶，未触发。背景 plus_long_0119_i46 在五个检查点都已放好首壶，读出全低于阈值。该变体不晋级。新策略开发结果与原正式面板分开，旧评分保持原样，训练数据限于原始 clean，独立的 306 案仍封存。

原四个作业因旧启动器不能创建共享凭据而在首动作前退出，共 721 H100 秒。节点临时权重校验恢复；GPU 7633009 的双摄像头复位基础设施失败另耗 312 秒，后续两案放回已证明各自精确初态的节点。有效作业分配 1,384 H100 秒，实际共 2,417 秒。回放物理真值没有进入策略。共享盘写前实测 399,488,772,608 B，提交文件及目录项保守上界 3,145,728 B，合计低于 400 GB。[实际闭环](alignment/research_week_20261204/moka_replan_verified.json) · [物理回放](alignment/research_week_20261204/moka_replan_physics_verified.json) · [私有证据包](/path/to/shared/assets/cosmos_visual_alignment/wide_relocalization_dec07/moka_visual_replan_dec08_evidence.tar.xz)

## 2026-12-08 第二次抓取的腕部与图像位置更新

16 条新闭环和 8 条同物理开局复用轨迹已验签。沿用原参照、更新腕部参照、更新腕部并加入实时目标图像的 clean 都为 3/4，背景纹理分别为 2/4、1/4、2/4。图像救回仅腕部更新退化的 plus_long_0136_i26，相对原方案零转胜、零转败。CPU 7633447 按相同动作复放全部 8 个开局并核对任务结果。按预定规则不晋级，无新训练，306 个保留案例未读。真实 GPU 分配 1,564 H100 秒，其中两次首动作前复位失败 229 秒。共享容量入档前实测 399,489,086,976 B，写入后保守上界 399,489,742,336 B。技术报告和逐案结果在证据包的 findings.md 与 verified.json。[源代码与冻结清单](/path/to/Conv_AI/alignment/research_week_20261204/wide_clean_relocalization_20261207/findings.md) · [私有逐例动作与物理回执](/path/to/shared/assets/cosmos_visual_alignment/wide_relocalization_dec07/moka_second_reanchor_dec08_evidence.tar.xz)

## 2026-12-08 接收区对齐及首帧差分的子目标读出

十任务拟合用 308 条原始 clean 示范，独立验证用 70 条。预定外部接收区差分的假完成为 15/376，同结构当前帧为 12/376，未过准入。双相机差分为 11/376，同结构当前帧为 12/376。双壶任务第 200 步后只有 3/146 个 clean 训练标注点仍未放好第一只壶，5 个验证示范对此没有负例。由 CPU 7633536 完成拟合。

次要机制诊断已逐条核验 8 个旧开局两个相邻检查点的图像与动作。最终检查点有 3 个首壶未就位、5 个首壶就位。原固定网格、双相机当前接收区、双相机接收区首帧差分的假完成为 2/3、1/3、0/3，漏报完成为 1/5、1/5、3/5。主方案未进入 Plus；次要读出由旧动作固定回放，新增闭环评分为零。独立 306 个保留案例没有读取。共享容量写前 399,489,460,224 B，写后保守上界 399,492,474,880 B。[权重、逐帧读数和作业日志](/path/to/shared/assets/cosmos_visual_alignment/wide_relocalization_dec07/goal_delta_readout_dec08.tar.xz) · [个人源码](/path/to/Conv_AI/alignment/research_week_20261204/residual_goal_readout/findings.md)

## 2026-12-08 在原定开爪时修正物体与接收区的水平位置

六类主 OOD 的 52 条原失败中，现存替代策略成功过 23 条，三组共同失败 29 条。对全部 12 个原开爪时仍握稳的开局，原动作、等时等待和真值水平修正均逐值复现前缀并运行完整预算。整任务分别成功 0/12、1/12、5/12，终局局部目标为 0/12、3/12、9/12。水平修正相对等待四个不同物理起点转胜、无转败。四个 CPU 分片使用 950 秒。这是已暴露案例的动作干预并使用真值，不计作策略成绩。

旧 clean 开爪条件只有杯碟角色有合格训练事件。直接核对原始 clean 记录的目标区进入状态和同帧索引后，得到可注册的相邻正负状态，书本训练 33/33、独立验证 8/8，布丁训练 29/29、独立验证 7/7。这些记录只来自原始 clean LIBERO-10，尚未拟合新模型或执行新策略。独立 306 案未访问。共享容量归档前 399,492,089,344 B，写入后的保守上界 399,492,482,560 B。[逐案物理回放和原始 clean 标签](/path/to/shared/assets/cosmos_visual_alignment/wide_relocalization_dec07/retained_opening_geometry_dec08.tar.xz) · [个人源码](/path/to/Conv_AI/alignment/research_week_20261204/pre_release_geometry/findings.md)

## 2026-12-08 放置位置的双相机对齐读出

书本与布丁分别以 33、29 条原始 clean LIBERO-10 示范训练，以 8、7 条独立 clean 验证。单纯本体、相同维度固定网格、同世界位置双视角的 XY RMSE 依次为书本 2.58、2.55、2.39 cm，布丁 2.27、1.39、1.42 cm。书本对齐优于固定网格 0.16 cm，低于冻结 0.20 cm 阈值。两组未进入新闭环。学习分支严格复用帧时序和原始数据，H100 分配 490 秒。

只对七条已暴露 Open/Place 轨迹复放，开爪前按同一图像与物理状态比较三组，书本 2 例的 RMSE 分别为 4.89、5.49、5.67 cm，布丁 5 例分别为 1.21、1.57、0.95 cm。这些是固定动作观察诊断。自动审查拒绝读取可能包含保留案例的清单，后续只用已归档的七条明确已暴露案例。独立 306 个保留案例没有访问。共享盘写前实测 399,492,210,176 字节，写后保守上界 399,492,865,536 字节。[已验收的权重及逐帧回执](/path/to/shared/assets/cosmos_visual_alignment/wide_relocalization_dec07/aligned_placement_readout_dec08.tar.xz) · [个人源码](/path/to/Conv_AI/alignment/research_week_20261204/pre_release_geometry/findings.md)

## 2026-12-08 放置目标区的最短位移与限时修正

使用 12 个既有失败开局和相同已验收动作前缀，对比原动作、等时等待、真值移向中心、真值移向最近内区及限时内区伺服。各条件整任务成功数依次为 0、1、5、2、4，终局局部目标成立数为 0、3、9、4、9。两批 12 条新增物理回放只用于诊断，没有策略评分。原开爪点 2 例已经水平入区，其中 2 例仍超出高度范围。限时伺服的开爪时水平缺口中位数为 0.29 cm，固定增益为 1.19 cm。

两个角色仅以原始 clean 示范训练直接最短移动，使用已暴露的 clean episode 划分复核。同维的既有 XY 先预测再投影控制整体表现更稳。书本对齐先预测再投影和直接回归的误差为 1.51 和 1.97 cm，已经水平位于内区时仍建议非平凡动作的帧数为 9/36 和 22/36。布丁对应误差为 1.24 和 1.41 cm，非平凡建议为 2/9 和 7/9。两组均未晋级。Plus 训练输入和新闭环策略结果为零，独立保留的 306 个案例没有读取。共享容量写入后保守上界 399,493,208,576 B。[逐例动作、统计和权重](/path/to/shared/assets/cosmos_visual_alignment/wide_relocalization_dec07/minimum_region_correction_dec08.tar.xz) · [个人源码](/path/to/Conv_AI/alignment/research_week_20261204/pre_release_geometry/findings.md)


## 2026-12-08 · 布丁开爪前的闭环修正

七个旧案例、四组共 28 条直接闭环均已完成并核对。六个 OOD 案例中，原执行、等时等待、本体位置修正和双相机对齐修正分别为 1/6、1/6、2/6、2/6。五个触发案例中依次为 0/5、0/5、1/5、1/5。唯一转胜为旧光照案例 `plus_long_2487_i17`，两个修正臂均在原计划开爪之前触发模拟器成功，未测释放后稳定。唯一的 clean 开局四组均成功且未触发。原执行逐条复现旧动作，三个首次动作前失败均已保留并单列。没有新增训练，306 个保留案例未读，正式结果维持原记录。

五个触发开局的 20 条实际动作均由独立物理回放验收。有效 H100 分配 1,900 秒，三次首动作前基础设施失败 459 秒，共 0.655 GPU 小时。证据包逐成员验签。共享盘写前实测 399,492,926,464 字节，写后保守上界 399,493,975,040 字节。个人 scratch 文件数硬配额已满，源码包保存到现有个人项目记录内。[逐例结果、原始日志和物理回执](/path/to/shared/assets/cosmos_visual_alignment/wide_relocalization_dec07/pudding_center_live_dec08.tar.xz) · [个人源码](/path/to/Conv_AI/alignment/research_week_20261204/pre_release_geometry/findings.md)


## 2026-12-08 · 实际开爪后的布丁稳定性

对上轮所有五个触发开局（3 个物理初态）完成 18 段实录动作和六条反事实延伸。原执行、等时等待、本体水平修正和双相机对齐视觉修正，在开爪后第 17–24 步持续满足布丁谓词的案例为 0/5、0/5、5/5、5/5；同时无指尖接触为 0/5、0/5、4/5、5/5；所有谓词持续满足且无指尖接触为 0/5、0/5、1/5、1/5。唯一整任务转胜的两条路径分别补齐 5、4 个静止闭爪命令后，再接原开爪后命令或定腕开爪，布丁保持在目标且脱离手指。继续闭爪对照在终点仍有指接触。

回接旧完整动作查明，其余四个开局的杯子谓词始终没有满足。其中两个从未持续双指抓持杯子，另两个抓到了但没有放到杯盘目标；一个布丁局部目标在更晚时刻也再次失去。实验只回答延伸命令下的短时稳定性。五个 CPU 分配 7634805–7634809 共 1075 秒，新增策略评分及训练均为零，306 案封存不变。

在已暴露的 52 个主 OOD 失败中，零起始任务 04 和 06 共占 33 个，其中 19 个在三组旧策略中都失败。仅瓷杯已经抓稳且移动却未放盘的归类，两个任务各有 9 和 8 个。这个分布来自已发布的逐目标动作回放统计，不作为训练观测或独立验证。后续优先核对跨两个任务的杯盘放置阶段。团队共享盘写后保守上界 399,493,784,576 字节。[逐步释放后结果和日志](/path/to/shared/assets/cosmos_visual_alignment/wide_relocalization_dec07/pudding_release_persistence_dec08.tar.xz) · [个人项目源码](/path/to/Conv_AI/alignment/research_week_20261204/pre_release_geometry/findings.md)


## 2026-12-13 · Object location supervision 扩展

完成并复核三组只使用原始 clean LIBERO-10 的位置监督实验。真实同场景负样本条件的 67/67 强制选择与对照相同，位置先验已达 98.7% episode 加权准确率。1.5 cm 对照新增 21 个正确局部排序，进入 2 cm 的全图定位 88.41%，原对照 88.89%。逐任务留出视觉读出在固定开爪提前量上，世界坐标 1.954 cm、腕部坐标 1.956 cm。三个进入策略评测的门槛均未通过。独立复核分别覆盖原控制、每点精度及任务排除。拟合总分配墙钟 208 CPU 作业秒，含一个保留日志的聚合修复，GPU 分配为零。

旧结果保持原协议。四面板原策略 356/600、完整路由 446/600 OOD，clean 97/100、96/100。新版位置头未生成新增部署策略得分。已暴露的后续物理检查限定为旧档五个瓷杯开爪案例，封存的 306 案未访问。两包新拟合权重及逐行证据的团队共享容量在最后一次写后确认是 399,494,147,072 字节，低于 400,000,000,000。[综合报告](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/decision.md) · [英文论文稿](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/paper_draft.md) · [共享权重及证据第一包](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/shared_receipt.json) · [逐任务留出权重及证据](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/transfer_shared_receipt.json)

杯碟物理诊断 7732653 已完成。五个旧案例覆盖三个物理初态，四组共 20 条定时动作。原动作、等时等待、XY、XY 加下移的整任务是 0/5、0/5、1/5、1/5。脱手并持续放置是 0/5、0/5、2/5、2/5。已存的三组对照逐例精确复现，下移组没有逐案成败翻转。该高度目标未达到新视觉头立项门槛。对原接触记录做固定提前量审计，提前 8 步有 4/5、提前 16 步有 3/5 进入连续双指接触。提前 16 步会漏掉两条残余水平误差最大轨迹。新增计分部署策略为零，未开启保留测试。[物理诊断](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/xyz_oracle/findings.md) · [接触窗口](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/xyz_oracle/timing_eligibility.json)

归档作业 7732785 完成，私有共享包逐成员 SHA-256 校验通过。写后团队空间实测 399,494,163,968 字节。[归档凭证](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/release_shared_receipt.json) · [论文配图](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/xyz_oracle/cup_release_replay.pdf) · [下一项触发与时间预算实验](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/reachability_experiment.md)


## 2026-12-13 · 稳定抓持触发与原开爪截止时间

已锁定曾公开面板中两个杯碟任务的全部 64 例，其中 clean 8、主要六类扰动 48、语言 8。39 例采用已存 current-image 动作，25 例采用发布结果明确复用的 native 动作。对照为原动作、原始训练集的任务匹配盘子先验、同时刻真实盘子位置。两种修正都只改原动作中的水平分量，最多 12 条命令，不改变开爪时刻、夹爪命令和原动作长度。无合格抓持窗口也纳入配对分母。CPU 小批验收 7732976_9 已启动。较大的数组提交触发 Slurm 作业提交数上限，已改为一个通过验收后执行的独立 CPU 批次 7732978，其他项目作业不变。此处未记录任何新增训练或正式策略得分。

已有 clean 标签的独立核对已完成。原动作开爪时，盘子训练先验的平均水平误差为 1.96 cm，5/8 个 clean 验证窗口会被误判为落在原始示范的放置误差范围之外。提前 16 步，7/8 个真实目标位置仍在该范围外，3/8 需要超过 3 cm 的水平移动。这些数字只测量当前几何和参考范围，不衡量策略是否成功。[执行协议](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/contact_deadline/protocol.md) · [clean 标签量化](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/contact_deadline/clean_support.md)

主批次 7732976_9、7732978 已完成并独立复核 64 例。原动作、clean 位置先验、当前盘子真值的主 OOD 整任务为 16/48、12/48、17/48，终点杯子在盘子中为 25/48、27/48、35/48，统一可观察的脱手后放置为 26/42、26/42、32/42。真实位置相对等时先验增加八个杯子成功、零杯子退步。相对原动作，整任务新增三例、失去两例，16 个物理初态的描述区间为 −8.33 至 +12.50 pp。Clean 整任务为 8/8、5/8、6/8。较好局部结果没有达到训练视觉修正的整任务门槛。两个旧任务的谓词是合取，已确认八个新杯子终点成功未完成第二目标。归档作业 7733398 独立核验共享限额。已精确重构 192 条分支动作哈希。下一物理复现验收 7733457 针对两个不同物理初态，没有执行新策略。[完整报告](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/contact_deadline/findings.md) · [动作注册表](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/contact_deadline/restart_registry.json)

固定截止时间的完整证据包 7733398 已完成。归档逐成员校验 45 项，共享盘写后实测 399,494,345,216 字节，低于 400 GB。新 motion 校准从另一 clean 任务的示范估计八步位移，将两个留出任务的杯体水平位移误差从 3.78、4.19 cm 降至 0.75、0.64 cm。对同一原始图像标注较短控制预算后，46 条训练示范中 25 条至少有一次可达代理标签翻转。该代理是统计几何判断，闭环恢复仍需验证。后续原生动作专家重新规划实验协议已固定。 [私有归档](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/deadline_shared_receipt.json) · [条件标签核对](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/contact_deadline/clean_support.md) · [第二目标的续接对照](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/contact_deadline/replanning_protocol.md)

下一阶段物理验收 7733457 顺利结束，304 秒。两个不同物理初态的六个开爪后重启状态均在独立作业中复现，动作和状态哈希、杯子脱手与第二目标均已写实。两个真实位置分支进入独立验收时，杯子稳定且第二目标尚未达成。新原生策略的续接还没有运行。[六组重启状态](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/contact_deadline/anchor-7733457.json) · [下一项配对对照](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/contact_deadline/replanning_protocol.md)


## 2026-12-13 · 从验证过的释放后状态重新规划

四臂配对代码和验收清单已冻结。冻结 v184 的两条旧背景路径使用原始 784-token 接口、原指令、相同释放后时钟与 520 步上限。H100 作业 7733653 已启动。立即与延迟重新规划共用真实盘子位置分支的相同物理状态，要求两个当前视角和本体输入哈希匹配。同一时刻先计算同种子动作块，延迟对照只记它的哈希，继续执行旧后缀。独立 CPU 作业 7733674 已启动，为主要 OOD 48 例及 clean 8 例补齐状态校验。50 例有共同的释放后窗口，其中 2 例复用已独立复现的结果。其余 6 例保留原动作结果和完整分母。未开启封存测试，未追加训练。本记录写入时 H100 验收结果尚未产生。[两例验收协议](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/contact_deadline/continuation_smoke.md) · [成组配对协议](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/contact_deadline/replanning_protocol.md)

CPU 作业 7733674 已完成，303 秒，成功独立复核其余 48 例，并与先前的两例合并为已匹配的 50 个切换状态和 6 个未触发案例。所有 150 个条件状态的第二目标在切换时仍未达成。GPU 7733653 成功载入基础模型后，在绑定后训练权重前遇到训练计划路径类型错误。没有产生策略动作或分数。保留失败日志、原源码和锁。修复只转换路径类型和收尾异常，检查点、案例和种子规则核对一致。相同验收由 7733778 继续。[完整物理复核](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/contact_deadline/anchor_panel_verified.json) · [重试锁](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/contact_deadline/continuation_smoke_retry_lock.json)

冻结续接重试 7733778 已通过两例四臂验收。相同当前位置分支的切换状态、输入和首包完全匹配。立即重新规划分别在第 124、127 条实际动作处改变控制。两例在当前盘子和训练盘子先验下均保住第一只杯子，原始复合指令的续接未完成第二只杯子，8 条路径均到 520 步上限。这个样本只作技术验收。已冻结完整开发面板的 56 例分母，其中 48 例执行新配对、2 例复用验收、6 例无合格切换窗口复用原结果。原队列遇到 QOS 提交上限，8 个作业首先转至 ICE H100，三个仍排队的自身作业已原地改至同型 COE 队列。没有重提或修改其他项目作业。额外的 7733991 只改变两个旧诊断案例的第二目标指令，不纳入 56 例比较。

只读清单发现旧双指接触规则下，双杯任务的第二只杯子有 28/31 个原始训练示范支持，杯子与布丁任务的布丁只有 2/29。它可能来自事件资格筛选或数据本身。CPU 7734035 检查同一 60 条原始 clean 示范的记录状态，只用官方谓词与脱手条件恢复阶段标签。共享归档 7734046 有独立容量检查。上述三个新增结果线路均未写入未完成得分。[已完成验收](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/contact_deadline/continuation_smoke_findings.md) · [固定 56 例执行清单](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/contact_deadline/native_panel/execution.json) · [只变更剩余任务指令的对照](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/contact_deadline/remaining_goal.md) · [原始训练标签支持](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/contact_deadline/clean_handoff_support.json)

续接验收 7733778 的八条轨迹已核验，两案例的原任务指令均未恢复第二目标。试验共享包 7734046 已校验 38 项，确认课共享存储实测 399,494,479,872 字节。正式面板首两组 7733950、7733951 因验收清单误用相对路径在任何策略动作之前退出。已保留旧计划并从 Slurm 实际工作目录校验八组完整路径和 SHA-256，未变样例、配置或模型。只重提两个未得分分片 7734114、7734115，其余作业仍按原编号运行或等待。原始 clean 阶段复核 7734035 检查 15,233 个已保存状态。布丁任务 29/29 终点满足官方谓词，其中 27/29 终点仍有夹指接触，另外两条仅有较短的已记录离手尾段，0/29 有连续八帧离手终段。这个差异支持将目标达成与持续离手分开监督。全 308 条 clean 训练示范的同核查 7734165 已启动。[两例续接结果](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/contact_deadline/continuation_smoke_findings.md) · [已归档凭证](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/native_handoff_shared_receipt.json) · [clean 阶段标签分析](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/contact_deadline/clean_phase_findings.md)


## 2026-12-14 · 放置阶段标签与冻结策略续接

原始 308 条训练示范的 CPU 核验 7734165 完成。82,549 个保存状态均有腕部姿态配对。493 个终点满足放置谓词，其中 361 个有至少八帧连续脱手。71 个在示范结束时仍有接触，61 个只有一至七帧脱手。作业 7734195 补回两项杯碟任务的完整时间标签。导出的 17,135 条原始帧和角色记录分别标注目标达成、夹指接触和脱手稳定，不从未记录的未来构造失败标签。[训练标签](alignment/research_week_20261204/object_binding_20261213/contact_deadline/clean_censoring_findings.md)

在相同独立示范折上，掩掉未知尾段将 24 帧 Brier 从 0.04255 降为 0.01218，41 个实测失稳的 AP 从 0.47524 降为 0.33385。一个离散时间模型的 Brier 为 0.01382，AP 为 0.10998。两个 CPU 对照分别为 7734314、7734393。独立 clean 验证 7734439 审计 71 个原分配案例。70 个原已登记示范的 24 帧已观察失稳只覆盖 7 个窗口和 5 条示范。验证 episode 无训练用途。[独立验证](alignment/research_week_20261204/object_binding_20261213/contact_deadline/clean_phase_validation_verified.json)

只改为第二目标指令的同节点重试 7734407 通过图像、物理、动作前缀和 RNG 核验。两条轨迹在第 124 和 127 条命令分别改变动作。两种指令都保住已放置的第一只杯子，均未完成第二目标。此前 7733991 的跨节点输入配对检查失败，该次不计分。完整 56 例续接继续。7734114 在第二臂的渲染进程退出，已保存并核验其第一臂完整原轨迹。7734483 只重跑缺失结果，必要时在同一切换状态补读一次动作包验证匹配。[两例指令结果](alignment/research_week_20261204/object_binding_20261213/contact_deadline/remaining_goal_verified.json) · [恢复锁](alignment/research_week_20261204/object_binding_20261213/contact_deadline/native_panel/retry_0_7734114.json)

下一项视觉读出区分当前谓词和脱手完成，并比较姿态先验、仅相位监督、绝对位置监督、接收物相对位置监督。初次登记 7734538 发现本地缩编视频与原始 HDF5 腕部信号不匹配，未产出视觉得分。改用原始 HDF5 双相机和同刻腕部，已锁定 16 帧采样。CPU 登记、H100 编码和 CPU 拟合为 7734559、7734560、7734578。尚无新视觉读出得分。[观测配对修复](alignment/research_week_20261204/object_binding_20261213/contact_deadline/phase_visual_raw.md) · [固定拟合设置](alignment/research_week_20261204/object_binding_20261213/contact_deadline/phase_visual_training.md)

7733956 和 7734115 在渲染进程异常退出后分别由 7734597 和 7734596 补齐。两条已完成的延迟分支继续沿用。7734483 已完成并经独立验证，6 个案例的 24 条结果全部有效，其中一条延迟轨迹沿用已保存的动作，补读的配对首包没有执行额外物理命令。五个原始成功分片另有 30 个新案例、120 条结果已核验。完整面板还要等待另两个恢复分片。最终复核作业 7734635 以三项恢复成功为前提。

7734559 的十路原始 RGB 小范围读取收到 HTTP 429，没有生成完整样本。CPU 7734616 改为依次并行两项、逐文件流式读取，核对官方文件摘要并在每项结束时清理本节点原文件。前两个任务已经通过下载摘要和逐帧注册。新的视觉提取和 CPU 拟合为 7734621 和 7734666。CPU 环境缺少 sklearn，替换为与现有版本在有 ties 和样本权重时逐项一致的 AP 计算，四种头的 CPU 路径、检查点保存和恢复已通过独立小样本测试。所有实验训练与正式得分尚未完成。

私有归档 7734620 已完成，39 项逐文件校验，课共享盘实测 399,494,756,352 字节。个人 scratch 的元数据分区实际达到文件数硬限制，7734596 和 7734597 分别留下 16 和 18 条新轨迹后写盘失败。34 条已保存结果通过独立动作校验，两个原始延迟控制同时继续沿用。最后 7+5 条的计划已精确锁定，在 7734842、7734843 中直接写到私有共享盘，7734876 负责完整汇总。仅移除了 157 个项目自有的空 Python 缓存目录，未删除已保存实验结果。

原始画面流式登记 7734616 也因个人 scratch 的同一硬配额提前退出。前四项全部保存并保留，7734862 只重建第 4–9 个任务并在共享盘写出，已通过容量预检。后续同结构冻结编码 7734890、拟合 7734894、独立 checkpoint 验证 7734899 均按上一步成功依赖编排。尚无新拟合结果。

在新增策略结果不齐时，按全部 48/8 固定分母计算了最紧的算术可能区间。主 OOD 的当前盘子立即重新规划可为 21–24/48，沿用后缀 18–20/48，训练盘子先验立即重规划 16–19/48，原始前缀立即重规划 17–21/48。最不利的缺失分配下立即相对延迟仍多一个成功，相对原始前缀仍可能打平。clean 的四组结果已齐，为 7、7、7、8/8。区间是缺失结果的界限，不是统计推断或最终结果。[中间界限](/path/to/reports/cosmos_contact_deadline_recovery_20261214/interim_eval_bounds.json)


## 2026-12-14 · 完整冻结策略续接评测

两项最后补齐 7735110、7734843 均完成，全部 56 个案例由 CPU 7735111 独立读回，50 个可切换案例共 200 条完整动作轨迹。六个无共同切换点的案例在每一组保留原结果。两种当前位置条件中，立即重规划和沿用后缀分别为 23/48 和 19/48，逐案为 6 个改善和 2 个退步，+8.33 pp，基于物理初态的描述区间为 [−4.17, +18.75] pp。固定即时重规划后，同一真实位置前缀相对任务位置先验为 23/48 对 18/48，5 个改善，0 个退步。相对原始前缀为 23/48 对 20/48，3 个改善，0 个退步。四组 clean 为 7、7、7、8/8，背景纹理全为 0/8。共同切换时已稳定放置第一只杯子的 32 例，两种后续动作均保留 32/32，整任务分别 17/32 和 23/32。这里的真实盘子位置是模拟器诊断输入，用于检验可达到的中间状态，未生成新视觉控制器成绩。[逐案表](alignment/research_week_20261204/object_binding_20261213/contact_deadline/native_panel/verified.csv) · [完整结果](alignment/research_week_20261204/object_binding_20261213/contact_deadline/native_panel/findings.md) · [英文报告](alignment/research_week_20261204/object_binding_20261213/paper_draft.pdf)

视觉对照的数据登记也已完整验证，覆盖 308/70 条原始训练/独立验证示范，8,703/1,931 个帧与角色记录，5,310/1,191 对原始双摄像头帧。登记后课程私有盘实测 399,675,598,336 字节。GPU 编码未分配，改用 CPU BF16 执行同一冻结 DINOv2，确保四种头共用特征。CPU 编码 7735205、拟合 7735210、独立权重恢复 7735211 正在运行或等待依赖，尚无新视觉指标。7735469 只在编码失败或超时时补齐缺失任务。


完整配对归档 7735499 已完成，403 项文件逐成员校验通过。写后共享盘覆盖 399,686,252,544 字节。这组冻结动作专家运行总分配 4.268 H100 小时，包含明确失败的基础设施分配时长。CPU 标注和本轮的视觉小头拟合不计入该 GPU 用时。

原始 clean 图像编码 7735205 已写出全部十个任务、6,501 对双视角特征，在末尾容量扫描时触及墙钟。7735469 独立读取并保留全部编码文件。7735591 实际完成四组每组三 seed、一共 12 个读出头，每头 700 次更新。7735593 全部用保存的 checkpoint 独立恢复，1,931 个原始 clean 验证帧与角色的概率逐元素相同。7735925 同样复核了原始验证示范上的两组位置误差。视觉头的脱手 Brier 为 0.01090，相对姿态先验 0.01447。相对监督相对世界坐标将横向相对误差从 4.84 cm 降到 4.51 cm，配对变化区间为 −0.405 至 −0.249 cm，脱手 Brier 从 0.01097 升到 0.01132。所有方法的当前角色排序在相同的 42 条有区别目标的验证示范上为 97.6%。这批结果支持先验、视觉、几何监督和实际控制四层结论分别报告。[中文总结果](alignment/research_week_20261204/object_binding_20261213/latest_findings.md) · [英文报告](alignment/research_week_20261204/object_binding_20261213/paper_draft.pdf)

四个原始相机帧包按哈希迁移至课程私有共享盘，原路径保持可读。释放个人 scratch 102,293,820 字节，写后共享盘实测 399,796,192,768 字节，低于限制。另清理了 157 个项目自有空 Python 缓存目录。[迁移凭证](/path/to/reports/cosmos_contact_deadline_recovery_20261214/raw_asset_move_receipt.json)

## 2026-12-14 · 学习到的脱手信号与冻结动作专家

上一阶段实际完成 56 个释放后配对及 12 个独立恢复的读出头。本阶段固定现有三个种子、两个任务的目标角色及 56 个已暴露开发案例，用原始 clean 的独立验证例校准姿态、视觉、相对位置头。两任务第一目标共 14 个验证示范、229 帧，阈值对应按 episode 加权的 4.68%、4.86%、4.86% 负帧误报率。动作带的只读独立核查覆盖 56 例，49 例可观察到合格开爪窗口，原始动作带合计 518 个评分帧。输入含已执行夹爪命令与当前图像和状态，物理谓词只用作评分。

首次 GPU 姿态与图像读出和 CPU 基准的最大概率绝对差为 0、0.000203、0.000342。试跑 7736178；锁定剩余开发案例作业 7736249、7736250、7736251、7736252 在试跑成功后执行。四案例闭环 7736283 也依赖前置试跑，使用同卡重渲染并在切换前核对两路图像和本体哈希。动作专家及 520 步预算固定。原来的动作带作为共同前缀，所以本轮配对衡量切换机制。正式封存集保持封存。 [试验协议](alignment/research_week_20261204/object_binding_20261213/learned_handoff/protocol.md) · [相同节点控制协议](alignment/research_week_20261204/object_binding_20261213/learned_handoff/continuation_protocol.md)


## 2026-12-14 · 时间捷径与相位困难样本

CPU 7736311 用 14 条独立原始示范的 201 个当前观测固定图像、本体和目标角色，将输入的步数加 32。姿态头平均脱手概率上升 7.29 个百分点，视觉头上升 0.60，相对坐标头上升 0.72。自然配对 7736362 找到 154 个训练对与 28 个独立验证对，配对保持同任务和角色、接近的姿态和时间，使用相反的脱手标签。7736379 完成两种配对各三 seed、每头 700 次更新，7736403 独立恢复六个头，验证集概率逐项一致。自然配对相对随机负例将脱手 Brier 从 0.011392 降至 0.010441，28 对困难样本的相对正确率从 73.3% 降至 70.0%，平均相对 XY 误差从 4.55 升至 4.63 cm。当前证据只支持小幅改善 clean 概率校准。该新损失未用新 OOD 数据评测。[结果和检查点](alignment/research_week_20261204/object_binding_20261213/pose_matched/findings.md)

CPU 7736689 对两项杯碟任务 9 条独立示范的松爪前两个固定区间做了只读复算，每区间九帧。提前 1–16 个源命令的相对 XY 误差，世界坐标头 4.12 cm、相对坐标头 4.36 cm。提前 17–32 个命令，分别 3.32 和 3.72 cm。末段固定训练相对中心为 2.21 cm，但会把五个超出训练释放带的观测全部误判为在带内。该带是 clean 几何参照。作业重用了六个检查点，未拟合。第一次 7736665 在读取参考路径类型时停止，保留日志，修正后协议、案例和权重不变。[带宽核验](alignment/research_week_20261204/object_binding_20261213/pose_matched/release_margin_7736689.json) · [独立复算](alignment/research_week_20261204/object_binding_20261213/pose_matched/release_margin_independent.json)

原始回放分片 7736250 在渲染进程提前退出前保存两例。7736472 只补其余病例，等待原失败依赖的旧闭环作业 7736396 已替换为 7736550。已有六个结束目录经逐文件摘要迁移，个人原路径继续可读，课共享盘实测 399,800,179,200/400,000,000 字节。[私有搬迁凭证](alignment/research_week_20261204/object_binding_20261213/learned_handoff/first_terminal_storage.json)

56 条固定原动作回放的只读分析已完整核验。48 例 OOD 中 44 例有评估机会，姿态及视觉头的 case-weighted Brier 为 0.460 和 0.445。两者均切换 44 例，其中各有 20 例切换时无已测稳定放置。完全一致的切换决定为 55/56，唯一差异为一个案例的 120 对 152。该表为读出结果；新动作闭环仍在运行。7736398 在首例动作续接时渲染子进程以 EOF 退出，未保存有效病例。对应备用 7736844 只在原失败后放行。 [读出明细](alignment/research_week_20261204/object_binding_20261213/learned_handoff/detector_verified.json) · [切换时刻](alignment/research_week_20261204/object_binding_20261213/learned_handoff/trace_decisions.json)

十任务持物数据核算 7736846 完成。按同一角色的持续脱手训练终点确定几何范围，12/16 个任务角色通过最少 12 条训练示范的支持要求。有效持物窗口为 711 个训练窗口（238 条原始示范）和 160 个验证窗口（53 条原始独立示范），分别有 226 和 54 个位于训练范围内。首次 7736828 使用统一作业号拼接标签路径失败，已按特征收据逐任务选源恢复。7736915 正从相同初始化运行额外近窗坐标损失和近窗区域分类损失，7736925 在成功后独立恢复。两个损失只使用同批原始 clean 示范和已冻结的 DINO 特征。训练阶段无新 OOD。 [覆盖审计](alignment/research_week_20261204/object_binding_20261213/pose_matched/placement_support_7736846.json) · [匹配训练协议](alignment/research_week_20261204/object_binding_20261213/pose_matched/placement_fit_protocol.md)

原生策略续接已有 28/56 例通过独立回读，包含 24 例 OOD 和四例 clean。正式完整闭环率仍待两组恢复。7736550 同样因渲染子进程 EOF、未生成有效行已终止，7737019 只恢复该分片缺失案例，运行在 011-28。恢复程序按案例重建渲染进程并保留每例已完成结果。程序仍核对原先的前缀、物理起点、摄像机读数、动作检查点和随机规则。7736844 正在 011-13 恢复分片 3。两批结束目录及旧本项目物理诊断两目录迁入私有盘，原路径保留，最新凭证为 399,803,502,592/400,000,000,000 字节。 [恢复规则](alignment/research_week_20261204/object_binding_20261213/learned_handoff/recovery_transport_lock.json) · [搬迁凭证](alignment/research_week_20261204/object_binding_20261213/learned_handoff/native_terminal_storage.json)

7736915 已完成六个新读出头。7736925 完成独立恢复，六个新头和三个原基线头在 160 个验证窗上的坐标与概率逐项一致。原相对坐标、关键窗坐标加权和关键窗区域损失的 Brier 分别为 0.2143、0.1379 和 0.1094。区域相对关键窗坐标改善 0.0285，配对描述区间改善 0.0022–0.0568，误判已对准由 6 降至 2，误判未对准由 25 降至 19。关键窗坐标的向量误差为 3.20 cm，区域头为 5.27 cm。原权重的输出梯度初始强度不匹配，已经固定比值并运行 7737155，拟合后由 7737169 恢复。无新动作训练或正式评测。 [中文结果](alignment/research_week_20261204/object_binding_20261213/latest_findings.md) · [决策图](alignment/research_week_20261204/object_binding_20261213/pose_matched/placement_margin.pdf)

低梯度区域头 7737155 与反向高梯度关键窗坐标头 7737272 均已完成，7737169 和 7737277 独立恢复概率和坐标，最大差为 0。低梯度区域 Brier 0.1428，普通窗口坐标 0.1379，两者配对差 +0.0049 [−0.0223, +0.0323]。高梯度窗口坐标 Brier 0.0891、相对 XY 2.08 cm。相对普通窗口坐标的 Brier 差为 −0.0488 [−0.0843, −0.0184]。相对强区域损失的差为 −0.0203 [−0.0475, +0.0074]。强区域损失误报已对准为 2，强坐标为 4。强坐标误拒为 13，强区域为 19。两臂的额外梯度只匹配第一个共同批次；结果是同一 clean 验证折上的探索性机制证据。私有共享盘最新写后实测 399,808,985,600/400,000,000,000 字节。 [完整图](alignment/research_week_20261204/object_binding_20261213/pose_matched/placement_margin.pdf)

7737019、7737196 的隔离渲染恢复全部完成，7737312 独立验证整套 56 案例。旧前缀化动作带为 OOD 16/48、clean 8/8，姿态门控和视觉门控均为 OOD 21/48、clean 8/8。两门控在 55/56 例做出同样的切换决定，唯一动作分歧为背景纹理案例，第 120 和 152 条命令切换，两组在 520 步上限失败。所有背景纹理均为 0/8。此处为冻结动作专家在共同旧动作前缀后的开发续接，非新训端到端策略。3.559 分配 H100 小时中 1.438 小时来自四次渲染失败分配。项目新接收区读出 7737373 在 12 条独立 clean 示范的 23 个已注册当前观测上保持随机状态并复现两分数与坐标，最大绝对差 6.21e−7。[闭环报告](alignment/research_week_20261204/object_binding_20261213/learned_handoff/findings.md) · [新读出核验](alignment/research_week_20261204/object_binding_20261213/pose_matched/receiver_decision_7737373.json)

归档 7737549 完成，最后两批续接的全部动作和记录经摘要校验后迁入私有共享区，旧路径继续可读。论文证据包已独立核对 17 个成员的摘要。写后共享盘实测 399,811,149,312/400,000,000,000 字节。

## 2026-12-14 开爪前闭环位置监督

已锁定上轮同一批外部开发案例：四个独立工程试跑和后续 52 个固定案例，保持 8 步动作包、520 步预算和旧 v184 权重。新试验从每个开局自行生成全部原生动作，在首次符合历史闭爪条件的开爪包上比较原生、坐标评分门控和区域评分门控。两种门控使用同一修正向量，扣除原动作包预期的平面移动，仅改开爪前的 XY。真实接触、物体位置和后续观察只用于评分。开爪时刻和其他动作维度固定。原始 clean 记录的人工已知松爪时刻逐例对齐 9/9，6/9 有 1–7 个闭爪动作可改。四例 Slurm 试跑 7737823 已提交。未记录控制成功率。 [实验协议](alignment/research_week_20261204/object_binding_20261213/preopening_control/protocol.md) · [松爪时钟核验](alignment/research_week_20261204/object_binding_20261213/preopening_control/clean_timing.json)

四例直接从开局闭环的工程试跑通过 7737994 的独立验证。原原生、坐标门控和区域门控成功均为 clean 2/2、背景 1/2；四例中两个门控执行完全相同。两个案例实际施加修正。一个失败的背景案例开爪前未接触目标杯，原生与修正的真实杯碟位置相同。另一背景案例两种路径均成功，分别执行 390 和 240 条动作，两者开爪位置都在训练区内。CPU 7738144 实际重放了前三例的五条不同轨迹。 [试跑报告](alignment/research_week_20261204/object_binding_20261213/preopening_control/pilot_findings.md)

完整扩展共 52 个锁定补充开发案例。启动阶段遇到个人盘 MDT0001 文件数硬配额，若干分片停在写入已校验 C0 的记录之前，没有动作或得分。原生分片 7737997_0 继续运行，7738635 经私有共享盘启动路径已实际跑模型，余下分片 7738659 已提交至 ICE H100。锁、模型、动作和成员不变。独立自动汇总 7738746 在三个作业结束后执行，缺少任何案例时返回独立复核的中间结果。四个结束的试跑目录已按哈希迁移且原路径可读，课共享盘 399,813,519,360/400,000,000,000 字节。 [源代码快照](alignment/research_week_20261204/object_binding_20261213/preopening_control/preopening_extensions_source.tar.gz)

接触读出 7738372 已拟合四组、每组三 seed，7738482 独立逐项恢复全部十二个头。96 个开爪前窗口、43 条独立 clean 示范上，姿态及角色基线的加权 Brier 0.0502，加入视觉和相对位置后 0.0432，配对描述区间 [−0.0185, +0.0064]。误放行由 3 次降到 1 次，漏掉真实接触从 6 次升到 12 次。姿态基线已能正确排序全部 295 个同一观测的角色对。新接触读出未接入固定闭环对照。基于同一原始 split 的 16 步历史读出 7738649 已拟合，7738650 等待独立读回 checkpoint。 [接触对照设计](alignment/research_week_20261204/object_binding_20261213/preopening_control/grasp_fit_protocol.md)

时序接触读出 7738649 已完成，CPU 7738650 独立恢复全部九个头，预测最大差 0。93 个开爪前窗口、42 条独立 clean 示范中，当前观测、加腕部历史、再加物体相对运动的 Brier 分别为 0.02816、0.02640、0.02708。相对运动对腕部历史的差为 +0.00067，配对描述区间 [−0.00004, +0.00145]。各组误放行一例。结果不支持把此时序量当作接触控制收益。扩展案例在不同 CPU 上比较重建编辑时出现 5.55e−17 的浮点舍入。只读复核单独保留 2×10⁻¹⁵ 的重算 XY 容差，原始动作、摘要、实际编辑、时间和得分仍逐项核对。冻结评测实现未改动。

一项实际夹住目标杯的相机视角案例显示，包起点的视觉杯碟误差 10.97 cm，预期沿编辑方向移动 1.32 cm，实际 0.05 cm，三臂整任务全部失败。布局案例中相同修正规则预期移动 0.67 cm、实测 0.57 cm，原生和编辑路径均完成任务。两项来自配对动作直接回读。CPU 7738859 只在四个已锁定的工程案例上测试在当前真实位置下、相同开爪前余量可产生的物理偏移，保护正式数据且无新策略训练。

7738859 和 7738899 已完成八例固定时间物理诊断，合计六例开爪前有双指接触和正编辑空间。相机视角案例只有三条闭爪动作。原生、学习修正、真实位置诊断在开爪前分别超出接收区 2.51、2.57、2.48 cm。已知当前位置的诊断仅将杯子移动 0.15 cm，未进入参照区。八例中仅此一例在真实位置条件实际施加修正。诊断停在开爪前，没有新的整任务得分。原始分片 7737997_0 在约 34 分钟的实际墙钟后退出，保留独立核验过的前两例，恢复作业 7738939 跳过已完成案例。完整独立汇总 7738746 已更新依赖。

真实位置物理诊断扩至 16/56 个锁定案例，12 例既有双指接触又有可编辑动作。原生、坐标门控及区域门控在同一开爪端点进入训练参照区均为 9/12，真实位置分支为 10/12，实际编辑四例。已有明确七步实例把机器人初始状态扰动下的杯子从区外 0.85 cm 移到区内 0.54 cm。三步相机例仍在区外。全量 CPU 诊断在闭环独立汇总成功后执行，试跑因原观测噪声断言中断的两例已按正确无相机回放配置补齐。

闭环独立快照已验 28 例，clean 三组皆 8/8，已验证 OOD 中原生 11/20、坐标 12/20、区域 11/20。坐标组额外完成的光照案例，三组第一次放置均稳定，差别出现在第二目标。旧动作复用审计在相同 28 例中仅有 8 条完整动作逐项相等，其余从第一条就有差异，未用旧动作替代新试验。课程共享盘 7739144 实测 399,817,696,768/400,000,000,000 字节。

部分 GPU 渲染进程在较慢案例退出，7739084、7739138 在相应原分片退出后补缺。已经退出的四个案例另由 7739250 逐例恢复，同时避免与原分片重复。小程序 7739312 只比对三条短动作前缀中策略实际读取的所有像素、本体和物理状态，验证能否省略每个动作包内部未被读取的画面。未产生新策略得分。

已完成逐像素验收的判定。区别相机调度前，首个相机读数已经无法逐像素复现。跨独立渲染器的 48 步对照 7739401 在三个案例的全部物理状态和本体读数均一致，两个 RGB 流在七个策略读取时刻均有差异，验收失败。7739453 在同一渲染器上软重置，第二次连官方初态热身后的物理数组都不完全相同，未采分。未用于恢复或改变已锁定的观测流程。继续原协议恢复皆保留已确认有效动作。7739250_6 已完成此前渲染失败的背景案例 plus_long_0215_i39，7739138 随后继续其余病例。原分片 4–7 均已实际超时，恢复作业为 7739413、7739084、7739138 和只处理已确认失败案例的 7739250；0/8/9/12 的剩余作业 7739510 已按分片绑定退出条件。完整闭环核验 7738746，后置 CPU 物理诊断 7738982 和汇总 7739200。

最新独立快照为 35/56，clean 三组 8/8；已核验的 27 个 OOD 中原生 15、坐标门控 16、区域门控 15。在三组共同可观察的 23 个 OOD 首次开爪窗口中，均有 17 个稳定放置。30 次可读分数中 12 次跨阈值分歧，3 次实际执行分歧。坐标门控多完成的一例仍为光照案例。7739413_5 已真实完成两个缺失病例并复用两条已有记录；剩余分片仍在运行或等待。

两个存在整体任务得失的分片已完成额外 CPU 物理复核，收据为 7739781 和 7739771。光照案例中原生开爪前在训练区域内 1.03 cm，坐标门控在区内 0.68 cm，真实位置条件保留原动作，表明任务收益不能归因于首次放置更准。传感器噪声例原生、真实位置、学习修正于开爪前分别在参照区外 0.21、0.16、0.96 cm。真实位置只要求小幅纠正，学习编辑方向导致偏差增大。两批 CPU 结果会在全量汇总中复用。

已从 10 个原始 clean LIBERO-10 任务逐条回读 211 个短期原始放置窗。两项锁定的原始标签试跑 7739914 先核验 13 个，7739956 只补剩余 198 个。原状态、原动作、两个物体的当前标签均按同一时刻逐项匹配。CPU 7739973 使用 176 个原始训练窗拟合匹配的简化位移控制，35 个原始独立验证窗不参加拟合。清洁验证的平均开爪位置误差从静态预测的 2.024 cm 降为按动作预测平移的 1.806 cm；再加按任务角色的平均抓取偏移旋转为 1.804 cm，按观测视觉推断抓取偏移旋转为 1.809 cm。视觉偏移相对固定偏移的差为 +0.0046 cm，按 episode 配对区间 [−0.0035, +0.0131]。可观察到简单动作项对预测目标有用，额外旋转形式未显示收益。首次独立比较因字典键转成的角色记录顺序不同退出。按任务与角色键排序后 7740180 独立复算全部数值完全相同，未改训练记录。无新策略训练或正式 OOD 评测。

当前真实策略评测的相机案例 plus_long_0960_i35 在多个节点反复触发 MuJoCo/EGL read_pixels 的 SIGABRT；同组布局例 plus_long_2148_i00 在 7739510_0 中已完成。该渲染错误仍保持未评分，未用旧动作或不同读数规则填补。

06:04 时的独立快照已核验 41/56。8 个 clean 全部验完且三臂均 8/8。33 个已验证 OOD 中原生 20、坐标门控 20、区域门控 19；29 个共同可观察的 OOD 放置窗口中首次稳定脱手分别为 22、21、21。坐标门控相比原生一得一失。15 例保持未计分，部分重复异常定位为 MuJoCo 的 EGL read_pixels 触发 SIGABRT。四个原协议恢复分片仍运行，独立汇总和仅对可用样例的 CPU 物理复核已登记依赖，未额外提交同一病例。当前结果和备选单变量开爪时点门控已写入独立中英文稿。

## 2026-12-14 06:43 EST · 物体定位与可用修正动作

已核验 45/56 个锁定开局，共 61 条实际执行轨迹，继续按完全相同的动作复用。Clean 三组 8/8。旧 LIBERO-Plus Long 两任务扰动子集，原策略、坐标门控、区域门控完整任务 23/37、23/37、22/37。三组共同可观测的首次稳定放置是 25/33、24/33、24/33。坐标门控完整任务相对原策略一赢一输，即使每例事后从两个已有动作中选较好的一个，首次稳定放置也只到 25/33。缺失 11 例不计入分母。渲染 SIGABRT 和超时继续单列。尾项 7740430_5 仍运行，原核验 7738746 和新增逐案例汇总 7740644 设为 afterany 依赖。没有重跑已评分失败。

clean 时序位移拟合 7740427、7740440 复算一致。35 个独立验证窗口的运动误差从 0.707 降至 0.579 cm，反序对照为 0.589 cm。CPU 7740455 在 25 个释放窗口的 225 次配对前缀回放中，提前施加同一微调比最后一步多移动 1.336 mm，按 14 个不同物理起点汇总。CPU 7740516 使用同一开爪后动作，24 个 OOD 持物窗口中原生、坐标与真实位置稳定放置 20、19、21 次。均为物理诊断。没有新增策略训练，没有动用 306 个保留案例。

提前一包预警 7740672、7740684 独立逐字节复算通过。原 42 例中 34 个扰动发生 3 次准时预警、4 次误报，4 个夹持失败均未命中。全局单阈值针对这四例最多只能准时命中一例。另在 clean 验证集 57 个对齐窗口中，基线与加入当前预测距离的 Brier 差为 −0.0010，区间 [−0.0038,+0.0019]。原始作业与精确回读是 7740753、7740770。早期字段名错误 7740409、元组回读错误 7740673 保留，没有删除证据。

[中文结果](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/README.md) · [8 页英文稿，正文冻结于 42 例](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/paper.pdf) · [45 例逐案记录](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/update_0643/rollouts.csv) · [可复算证据包](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/object_location_evidence_45.zip)。个人 scratch 所在 MDT0001 文件数达到分配上限，新增文件写入个人目录，原模型和轨迹保留共享存储。旧 784-token 5k 配对的 280 条记录和最终校验码已复核，clean 均 20/20，OOD 对照 66/120、对齐 65/120，未加入放置的开发表。

## 2026-12-14 06:50 EST · 同一修正提前八步的检查已完成

CPU 7740834 已完成。固定 45 例中 29 例无坐标动作变化、1 例前一包未全闭合、2 例接触不满足。其余 13 例跨 6 个起点，39 次物理回放全部通过。11 例与较早实验重合，开爪坐标和稳定窗口逐值相同。原策略、原时机修正、同一修正提前八步分别稳定 9/13、8/13、8/13。提前相对原时机救回 1767、损失 1682。提前诊断使用未来动作差，不能作为策略收益，未对这两例选阈值。共享目录 CPU 7740838 复量为 399,819,887,104 字节，低于 400 GB 十进制上限。GPU 7740430_5 仍在执行 1771，待原 7738746 汇总后 7740644、7740889 单列新增核验。

[中文报告](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/README.md) · [九页英文稿及 45 例更新](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/placement_study.pdf) · [13 例重排回放](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/retimed13/replayed.csv) · [完整证据包](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/placement_study_evidence.zip)。压缩包 SHA-256 为 `4346892bcd1e3b6cc8a91b26333290f26749d89f92ba992c9c280eeac9880b71`，已重新解压并从表格独立计算指标，包内 177 个文件，原始证据哈希 196 个。

## 2026-12-14 07:22 EST · 物体定位误差与修正动作选择

原闭环尾项 7740430_5 已在渲染读取时异常退出。严格汇总 7738746 因缺项退出 2，7740644 和 7740889 复核完成。确认 45/56 个开局、61 条实际执行轨迹。11 例未计分。clean 三组 8/8，两个已暴露的 Plus 任务扰动中，原策略、坐标门控、区域门控完整任务为 23/37、23/37、22/37。无新策略闭环。未动 306 个保留案例或 v3 final。

CPU 作业 7740947、7740985 完成同一起点的 33×5 个选项，首例 5 个重复检查不计分。只有原动作、±X 和 ±Y 的开爪前水平动作发生差别。之后 24 步固定。在 27 个扰动持物窗口、15 个物理起点中，原动作放稳 22 次，开爪前和 t+16 监督的历史模型都为 17 次。原失败仅 1 个可救，原成功 12 个可被修坏。真实当前位置诊断为 23 次，事后固定 −Y 也达到 23 次。7740983、7740984 预测复算一致。7741062、7741063 的保守决策放稳 21 次，5 个放行都超出误差半径。13 选 5 均匀保留的平均为 20.08 次。

7741158 输入逐字节匹配 33/33。7741174、7741175 以 54 条 clean 示范拟合夹爪约束并独立复算。视觉定位平均误差从 23.62 降到 17.68 mm，放稳仍为 17/27。7741247、7741248 新增相对代价监督和坐标对照，7741260、7741261 单独检查权重。9 个小头各 700 步并恢复成功。动作和视频模型冻结。初始梯度匹配导致 seed 17 权重 335.16，融合定位误差 42.13 mm。沿用坐标权重后为 15.41 mm，对照 15.31 mm。几何教师在训练 114/145、验证 28/31 里五选项皆为零，无法说明控制改善。新头没有评测 OOD。下一步仅建议先核实独立 clean 示范中物理候选的成败差异，未启动。

[中文报告](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/after_release/README.md) · [九页英文研究稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/after_release/paper.pdf) · [五种候选](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/after_release/final/options.csv) · [独立解压复算通过的证据包](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/after_release/location_evidence.zip)。课程共享目录 7741262 实测 399,824,408,064/400,000,000,000 字节。两份新增权重保存在课程共享目录，报告和代码因 scratch 文件数到限放在个人目录。

## 2026-12-14 · 位置监督的物理检验与单独估计动作修正量

clean LIBERO-10 的 176 个窗口共 880 个候选完成。7741347 检测到控制器内部状态未复原，已保留失败记录。每个候选建立独立模拟器并恢复完整前缀后，7741374 在逆序重复 5 种动作时结果完全一致。7741405 和 7741406 完成两组 CPU 回放。验证 31 个窗口里 21 个可检验持续放稳，原动作 21/21，3 个能改变结果的窗口有 2 个被几何监督漏掉。训练集原动作 104/106，14 个关键窗口漏 7 个，按精度筛选仍漏 6/13。两组都没有可以靠这 4 个水平修正救回的持续放置失败。其余 49 个记录只计入 t+16。

单独估计修正量后，验证位移误差 13.71 降至 10.97 mm，仍只检出 1/3 个关键窗口，误报 2 增至 5。7741436 在优化前因漏导入 sys 退出，7741437、7741438 取消。7741467 训练 6 个定位头，7741468 精确恢复 6 个新头和 3 个旧头。匹配幅度的定位误差从 15.41 变为 14.41 mm，差值区间 [−5.26,+2.93]，没有稳定提升证据。课程空间 7741469 复核为 399,826,978,304/400,000,000,000 字节。

旧扰动面板事后复核发现，原视觉读出改坏的 5 次里，3 次选择在真实当前坐标下也是几何最优之一。没有用新头评测扰动，没有新策略闭环，没有动保留 306 例和 v3 final。仅建议下一步先查提前一个动作包能否救回失败，尚未运行。

[中文报告](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/clean_physics/README.md) · [12 页英文研究稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/clean_physics/paper.pdf) · [逐例最优动作](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/clean_physics/guarantee.csv) · [旧扰动复核](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/clean_physics/old_panel.csv) · [独立解压复算通过的证据包](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/clean_physics/clean_physics_evidence.zip)

## 2026-12-14 · 相同修正提前八步的配对检验

完成上一轮提出的等幅时机检验。固定 20 个原生 clean、70 个检索 clean 开局及 33 个旧杯子窗口。符合命令与长度条件的 100 个窗口各有九种选择。768 条新物理回放加 132 条已核验的旧选项。另有 23 次重复检查、7 次未改动的炉灶轨迹检查。没有重新执行完整策略、改写原表或使用保留 306 例及 v3 final。

原生开爪前沿修正方向平均增量 6.56 mm [4.04, 9.25]。提前和末包都没有救回局部失败。原生 13/15，另两例和检索的五例是在操作炉灶时尚未碰到咖啡壶，七条旧完整任务均成功。检索可修复数从晚到早为 3 到 5，两个时点均双指接触时为 3 到 2。旧扰动 27 个窗口、15 个实际起点，原动作放稳 22 个，晚到早可修复 1 到 2 个，可改坏 12 到 17 个。最后一包用视觉估计与夹持约束视觉估计分别为 22/27，各救回 0485、改坏 1684。提前唯一新增机会是 1767。当前证据不支持宣称闭环 OOD 净提升。

7741749 的存档导入因 MagickWand 失败，保留已通过的两份先导记录和错误。7741769、7741796、7741844、7741866、7741883、7741948 均完成，合计含失败分配 5.15333 CPU 核时，GPU 0 小时。本轮未写入课程共享盘。证据包 345 个文件哈希和独立解压复算通过。后续只建议先比较目标物当前接触监督与时间对照，未启动。

[中文结果](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/earlier_packet/README.md) · [11 页英文研究稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/earlier_packet/paper.pdf) · [逐窗口结果](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/earlier_packet/cases.csv) · [视觉修正](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/earlier_packet/substitution.csv) · [接触检查](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/earlier_packet/carry.csv) · [独立复算记录](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/earlier_packet/reproduction.md) · [证据包](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/earlier_packet/timing_evidence.zip)

## 2026-12-14 · 手腕相对定位与接触监督已完成

本批 36 个轻量网络拟合、保存恢复和相机复核均已完成。308 条 clean 训练示范，70 条已暴露的开发示范。世界坐标换成手腕偏移后，按示范等权的目标相对 XY 误差 21.53 → 19.30 mm，双指接触时 22.55 → 15.22 mm，仅平移 15.39 mm。只平均前后两次放置目标预测进一步降至 13.99 mm。原定接触判别在保留 301/316 个真阳性时，时钟模型误收 18/875，加腕图误收 35/875，未确认优势。

67 个干净决策点恢复 134 对双相机观测。复用每例 9 个已有物理分支，临近开爪时在原轨迹和四个修改间选。原生 15 例原始、世界、手腕分别 13、12、13。检索 52 例为 37、39、39。两种坐标在检索组改变 13 个动作选择，放置成败全部相同。两组均为旧案例和固定后缀，无新增完整策略或 OOD 成绩。六个失败分配保留在案，含失败分配共 0.256 H100 小时。共享盘最近实测 399,841,604,096 字节。解压后独立复算与 430 份哈希均通过。

[中文报告](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/current_contact/README.md) · [九页英文稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/current_contact/paper.pdf) · [逐项选择](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/current_contact/mixed.csv) · [复算包](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/current_contact/contact_evidence.zip)

## 2026-12-14 · 松手前动作后果预测与真实反馈 · 已完成

在 103 条干净训练示范的 104 个同状态窗口上训练位移和修改量回归。固定检索策略，8 个任务各 24 个新生成的干净开发开局，174 个决策点可改，18 个边界保留，888 条实际执行记录。整项任务保持原动作 139/192，原公式 140/192，分开学习和联合学习均 141/192。联合手腕模型相对原动作 3 胜 1 负，+1.04 个百分点，任务内配对 95% 区间 −1.04 至 +3.13，精确 p = 0.625。首次稳定放置两组均 144/174。只有 19 个起点的整项结果随候选改变。动作带来的额外位移预测误差 12.63 → 9.13 毫米，分开学习 9.05 毫米。手腕坐标比世界坐标更准，46 个动作选择不同但没有整项成败变化。不计为 Cosmos 或 Plus 新成绩。

全部 1,344 个选择可复算，1,271 个文件的清单通过，含失败分配共 0.478 GPU 小时。团队盘测量 399,841,633,792 字节。仅提出在保留实时反馈下比较提前 8 步的匹配动作调整，尚未运行。

[中文报告](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/predict_release/README.md) · [英文稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/predict_release/paper.pdf) · [逐例对照](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/predict_release/paired.csv) · [复算包](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/predict_release/release_evidence.zip)

## 2026-12-14 · 提前调整动作与下一次手腕反馈

完成 8 个干净任务的 256 个全新开局，冻结检索策略。主实验 3,016 条，查看结果后再做分段验证 376 条，合计 3,392 条模拟。提前 8 步后可挽回的失败从 12/68 变为 14/68，原本成功却可能改坏的开局从 17/188 增至 35/188。主比较净增加 2 个机会，配对 95% 区间 −1.17 至 +2.73 个百分点。手腕定位保持同一提前方向，只在下一次重规划时移动参考，189/256 到 194/256，5 胜 0 负，首次稳定放置均为 186/230。只改闭爪段 193，只改开爪起始段 191。典型抓取偏移同方向 190 到 197，仍保留视觉目标和接触门控。结果为探索性，不计为 Cosmos 或 Plus 新成绩。

独立解压后复算 6,400 个决策及配对指标通过。28 个实验分配含 3 个已记录的失败，合计 1.52 GPU 小时。团队盘实测 399,841,633,792 字节。下一步只建议在新起点固定典型偏移和动作，检验一次反馈修正，尚未启动。

[中文报告](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/shift_feedback/README.md) · [十页英文稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/shift_feedback/paper.pdf) · [分段案例](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/shift_feedback/split_changes.csv) · [复算证据](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/shift_feedback/feedback_evidence.zip)

## 2026-12-14 · 同方向反馈的独立复验和定位误差诊断

锁定 8 个干净 LIBERO 任务各 128 个新开局。普通反馈配典型抓取偏移 796/1,024，维持同一方向、仅下一次反馈跟随修正 794/1,024。11 个新增成功、13 个退步，−0.20 个百分点，任务内配对区间 −1.17 至 +0.78，精确双侧 p = 0.839。上一批 7 胜 0 负的信号未复现。保持原动作 774，逐帧视觉定位配普通反馈 787、修正反馈 788。双指接触的 810 个起点中，手中物体 XY 误差从典型偏移的 11.40 降至视觉分支的 6.22 毫米，普通反馈下少完成 9 个任务。动作改变与任务收益分别报告。

主数据 5,120 个决策、2,728 条实际轨迹。另在主结果封存后，补齐 5,672 个缺失方向。合计 8,400 条模拟，仍只有 1,024 个开局。922 个允许修改的起点上，普通反馈配典型偏移 711 个成功。只替换手中物体为真值仍为 711，只替换接收目标为真值为 716。均为事后查表。下一步仅建议检验接收目标定位监督，尚未启动。仅适用于干净的检索控制器实验。

作业 7744570_2 采集时退出 134，只补采当时未保存的一个输入。总计费约 2.27 GPU 小时、45.59 CPU 核小时。团队盘 399,841,633,792 字节。独立解压核对和复算通过。证据包不包含相机原图、模型和仿真器安装。

[中文报告](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/confirm_feedback/README.md) · [英文研究稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/confirm_feedback/paper.pdf) · [配对结果](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/confirm_feedback/paired.csv) · [真值诊断](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/confirm_feedback/substitution_totals.csv) · [复算包](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/confirm_feedback/confirmation_evidence.zip)

## 2026-12-14 · 接收目标位置监督的独立检验 · 已完成

8 个干净 LIBERO 任务各 256 个新开局。固定示范检索、典型抓取偏移、普通手腕反馈和接触判断，只换松手前决策使用的接收目标 XY。242 条示范训练，54 条验证。主比较局部 DINOv2 相对任务均值，决策时误差 11.34 → 3.36 mm。整项成功 1,547 → 1,580 / 2,048，35 胜 2 负，+1.61 个百分点，任务内配对 95% 区间 +1.07 至 +2.20，精确双侧 p = 1.02 × 10⁻⁸。1,838 个可调整开局，其中 402 个改变动作选择。两个放杯子任务贡献 32 次净增。另六项合计仅净增 1 次。局部 RGB 1,582，已有检测器 1,576。没有确认局部 DINO 优于这两种视觉基线。本轮没有新增 Cosmos 或 Plus 成绩。

16,384 个决策、4,197 条不同轨迹，采集分配合计 3.94 H100 小时。14 次 GPU 初始化失败，两次输入采集中断，只补未保存输入 v0_s200 和 v5_s200。全部 32 个回放分片完成。团队盘 399,842,536,960 字节。解压后重建位置读出、动作和逐例结果通过。下一步仅建议冻结局部 RGB 和 DINO，在未用于开发的外观变化下做相同布局的对照，未启动。

[中文说明](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/receiver_alignment/README.md) · [英文研究稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/receiver_alignment/paper.pdf) · [逐例配对](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/receiver_alignment/paired.csv) · [私有复算包](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/receiver_alignment/receiver_evidence.zip) · [独立核验](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/receiver_alignment/pack-7745767.log)

## 2026-12-14 · 目标外观变化与任务成败 · 已完成

沿用 8 个任务的 2,048 个原开局。只改变初始接收目标定位图。干净 DINOv2 和 RGB 分别完成 1,580、1,582 次。合成空间变化下分别为 1575、1574 次。预定的两者差距变化为 +0.146 个百分点，配对 95% 区间 [-0.146, +0.488]。检索、反馈与其他视觉输入保持原样。额外五种传感器变换仅施加于这一路，不能折算为完整 LIBERO-Plus 或 Cosmos 成绩。

复用 4,197 条，补齐 5,203 条，实际 9,400 条模拟记录支持 81,920 个锁定选择。初态未通过的两个分片按原协议在匹配机型重做。CPU 分配 38.04 核小时，新增 GPU 0 小时，团队空间 399,847,109,120 字节。独立解压复算通过。

[中文结果](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/receiver_transfer/README.md) · [英文稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/receiver_transfer/paper.pdf) · [配对成绩](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/receiver_transfer/paired.csv) · [证据包](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/receiver_transfer/transfer_evidence.zip) · [核验记录](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/receiver_transfer/pack-7746462.log)

## 2026-12-14 · 第二次抓取的位置监督 · 已完成

6 个已知双物体任务，186 条训练示范，42 条独立验证。局部位置估计的验证误差 3.91 mm，任务均值 19.15 mm。1,536 个新开局，每个开局实际执行六组，共 9,216 条。Base 1159，Registered 1165，Local 1159，Rewarp 1148，Mean 1107，Rolled 1085。主比较 Local 相对 Base 转成功 27，转失败 27，净差 +0.000 个百分点，配对 95% 区间 [-0.911, +0.911]。同一定位下 Local 相对 Rewarp 净差 +11 例。限定于干净任务上的示范检索控制器。本轮没有新增 Cosmos 或 Plus 评测。

含失败或取消分片，GPU 0.862 小时。共享区最后读数 399,847,657,472 字节。独立解压复算通过。旧结果与检查点未覆盖。

[中文报告](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/second_grasp/README.md) · [英文稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/second_grasp/paper.pdf) · [配对成绩](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/second_grasp/cases.csv) · [协议](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/second_grasp/protocol.md) · [证据包](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/second_grasp/second_grasp_evidence.zip) · [复算](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/second_grasp/pack-7747250.log)

**搬运诊断补查。** 186 条干净训练示范中只有 1 条在记录终点未满足第二件的放置条件，42 条验证全满足。原控制器的 208 次第二件未放好里有 116 次达到至少四步双指接触。现有接触标记不能识别全部失败。验证示范缺少反例，未训练新判别器，未将评测失败用于训练。[证据与限制](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/grasp_feasibility/README.md)

## 2026-12-14 · 双指接触与物体搬运 · 已完成

186 条原始干净训练示范，42 条留出。冻结 DINOv2，同结构读出，留出三维毫米误差为接触 24.48、几何 17.08。按原轨迹复原 Base 和 Local 各 1,536 个开局，200,229 条运动步骤。Base 固定观察点的接触和几何误差分别为 21.52 和 19.64 mm，接触减几何 +1.88 mm，配对区间 [+1.44, +2.33]。208 次第二件未放好，73 次满足四步稳定抬升。原策略所有成绩保留，未产生新闭环或 Plus 成绩。受影响的缓存相机批次 7747443 完整排除，修复后的 7747504 在所有场景复核中匹配原参考。
事后检验中，训练“曾经接触”标签的三维误差为 19.52 mm。手腕坐标系下直接预测三维偏移只用原始示范中 640 个双指接触帧。H 后 8 步使用更新的机器人位姿，Base 早期抬稳可测子集（1,148/1,187）水平误差为固定跟手 10.43、机器人 10.16、加入视觉 4.80 mm。所有可测起点（1,491/1,536）分别为 19.50、18.98、13.96 mm。下一步固定读出做新开局验证。[完整数据](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/carry_state/relative_tasks.csv)。
分配 GPU 0.138 小时，CPU 15.46 核小时，共享区 399,847,952,384 字节。[中文报告](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/carry_state/README.md) · [英文稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/carry_state/paper.pdf) · [配对结果](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/carry_state/measured.csv) · [独立复算](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/carry_state/logs/bundle-7748034.log) · [证据包](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/carry_state/carry_evidence.zip)

## 2026-12-14 · 独立开局上的手腕相对位置监督 · 已完成

六个已知任务共 96 个新开局，和 5061 条记录核对，重复 0 个。原 Base 决定动作。主比较在 93 个可测开局上只看机器人和增加视觉的平均水平误差分别为 17.29、12.62 mm，误差减少 +4.67 mm，配对区间 [+3.49, +5.92]。预设定位标准通过。模型没有参与动作选择。保留两次被隔离的前缀采集，GPU 0.364 小时，CPU 3.75 核小时。
[结论](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/relative_validation/README.md) · [研究稿及独立验证](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/relative_validation/paper_with_validation.pdf) · [逐例](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/relative_validation/cases.csv) · [数值复算](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/relative_validation/fresh_evidence.zip) · [独立验证日志](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/relative_validation/logs/bundle-9999999-login.log)

## 2026-12-14 · 握持偏移与放置闭环 · 已完成

六个熟悉的 LIBERO-10 任务，独立开局 768 个，各 128 个。原策略 581/768，纯状态偏移校正 574/768，新增两路 H 视觉 580/768，错配图像 571/768。主比较 12 胜 6 负，+0.78 个百分点，95% 区间 [−0.26, +1.82]，p=0.238。12 胜中 9 个原策略也成功。对原策略 7 胜 8 负。预设标准未通过，保留原策略。已暴露开发样本的 1,536 个开局单列。没有训练新策略，也没有运行 Cosmos 或 Plus 正式评测。
物体水平估计平均改善 5.13 mm，714 个同步动作段的路径误差改善 0.86 mm。保留异常布丁轨迹与失败日志。含失败调度在内分配 GPU 1.128 小时、CPU 40.57 核小时，课程共享区 399,847,952,384 字节。私有证据复算通过。
[中文报告](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/wrist_control/README.md) · [英文稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/wrist_control/wrist_placement.pdf) · [主结果明细](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/wrist_control/new/cases.csv) · [交叉结果](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/wrist_control/new/triple.csv) · [独立复算](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/wrist_control/logs/archive-7749411.log) · [证据包](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/wrist_control/wrist_evidence.zip)

## 2026-12-14 · 放置精度与松爪检验 · 已完成

六个熟悉任务各 128 个新开局，与历史 5,925 条记录均无重复。Vision 相对 Base 的主指标差为 −0.17 [−0.98, +0.62] 个百分点，括号内为 95% 配对区间。原任务分别成功 569/768 与 564/768，松爪后连续八步满足要求的分别为 455/768 与 449/768。保留 Base。视觉定位与短程跟踪改善，尚无证据表明本校正相对原策略提高放置精度或成功率。
本轮未训练新模型，未运行 Cosmos 或 Plus。计算资源含失败分配，共 1.195 GPU 小时和 22.05 CPU 核小时，课程共享目录实测 399,847,952,384 字节。
[中文结论](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/placement_tolerance/README.md) · [英文稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/placement_tolerance/placement.pdf) · [离线交互图](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/placement_tolerance/explorer.html) · [配对表](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/placement_tolerance/new/paired.csv) · [复算记录](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/placement_tolerance/logs/archive-7749990.log) · [私有证据包](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/placement_tolerance/placement_evidence.zip)

## 2026-12-14 · 物体跟随监督与移除夹爪接触 · 已完成

复用已暴露的 768 个开局，未新增策略结果。186 条训练示范的 3,289 对位置，42 条留出示范的 719 对。8 步运动监督的示范位移误差 5.44 mm，同权重接触对照 5.86 mm。在 745 个可测搬运开局上，高度敏感度均方误差为 0.03614 与 0.03402，预定误差降低 −0.002120，95% 配对区间 [−0.004362, +0.000006]。不延长训练，保留 Base。
1,133 个已成功的策略记录上测量松爪后目标保持。Vision 有接触但满足目标的 83 条中，79 条移除全部碰撞后仍保持。按指令末尾检查手指无接触的 455 条中有 12 条移除后失去目标，2 条在末步恢复。另对全部成功记录补做 2,266 次分部位重放。共计 21.37 CPU 核小时、0 GPU 小时，不含归档。无共享区新增写入，私有归档解压复算通过。此结果未评估 Cosmos 或 LIBERO-Plus。
[中文报告](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/physical_support/README.md) · [英文稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/physical_support/support.pdf) · [复算日志](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/physical_support/logs/archive-7750457.log)

## 2026-12-14 · 物体位置监督与第二次松爪时机 · 已完成

6 个已知任务各 128 个新 clean 程序开局，已排除 6,693 个旧开局。保留原时间 587/768，能提前就提前 584/768，Vision 583/768，Robot 586/768，典型握持偏移 587/768。主比较 0 胜 4 负，−0.52 个百分点，配对百分位区间 [−1.04, −0.13]，精确 p = 0.125，未通过。保留原策略。
687 次提案中 566 次可实际改动。成败改变 17 次，可救回 7 次，原成功可损失 10 次。沿决策方向的绝对误差中位数由 Robot 的 4.57 降到 Vision 的 2.30 毫米。原规则用真实偏移也未选中 7 个可救回开局。事后换成松爪前最近的真值仍然漏掉全部 7 个。全表保留黄油极端轨迹。未更改政策、阈值或开局，未运行 Cosmos 或 Plus。含失败分配 1.145 GPU 小时和 16.005 CPU 核小时，不含归档，未写入共享目录。
[中文报告](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/release_timing/README.md) · [英文稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/release_timing/timing.pdf) · [逐例浏览](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/release_timing/explore.html) · [17 个变化案例](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/release_timing/stats/native_switches.csv) · [证据包](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/release_timing/timing_evidence.zip) · [解压复算日志](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/release_timing/logs/archive-7751098.log)

## 2026-12-14 · 从物体位置到松爪造成的位移差 · 已完成

**这轮保留原松爪时机。** 在 768 个已看过的 clean 开局里，原计划完成 564 次，视觉位移模型完成 555 次。模型选了 304 次提前松爪，没救回失败，损失 9 次成功。这次只允许提前 4 条指令。即使预知两个结果，每次都选对，最多也只能完成 566 次，比原计划多 2 次。

原始 186/42 条 clean 示范上得到 163 条有效拟合数据与 35 条留出数据。对已看过的 768 个开局固定评测，两种时机都能执行 588 次。未用 Plus 或更新 Cosmos。使用 7.511 CPU 核小时，不含归档，无新增 GPU 分配或共享存储写入。
[中文记录](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/outcome_dynamics/README.md) · [英文稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/outcome_dynamics/effects.pdf) · [交互图](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/outcome_dynamics/cases.html) · [结果发生变化的全部案例](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/outcome_dynamics/stats/decisive.csv) · [私有证据](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/outcome_dynamics/outcomes_private.zip) · [解压复算](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/outcome_dynamics/logs/package-7751874.log)

## 2026-12-14 · 根据手腕附近的物体位置选择是否修改轨迹

186 个训练开局、42 个验证开局各配 6 条不同训练示范，1,368 个配对通过验收。验证集 252 对，原轨迹 197 次成功，视觉修正 198 次，救回 4 次，损失 3 次。机器人估计也同意才改为 198 次，已知成败后的选择上限 201 次。训练的正反例没有同时满足预设支持门槛，未拟合选择器。 该试验初始配准用真实布局，属于检索与反馈控制的 clean 开发诊断。未改 Cosmos 或 Plus 正式记录。合计 19.428 CPU 核小时和 0.234 GPU 小时，不含本地整理和打包。
[中文记录](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/wrist_selection/README.md) · [英文稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/wrist_selection/selection.pdf) · [交互查看](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/wrist_selection/cases.html) · [逐例记录](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/wrist_selection/stats/assignments.csv) · [私有复算包](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/wrist_selection/wrist_private.zip) · [解压核验](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/wrist_selection/logs/package-7753099.log)

## 2026-12-14 · 手腕修正对物体水平余量和任务完成的配对影响

6 项 clean 任务的 768 个新开局已核实。原轨迹 641/768，视觉修正 645/768，8 例救回、4 例损失。净变化 +0.52 个百分点，95% 区间 −0.39 至 +1.43。690 对有可比测量，开爪指令后 16 步的水平余量变化误差，静态视觉 7.343 mm，猜零 6.798 mm，首项检验未通过。仅用历史训练对拟合的视觉预测器误差 6.622 mm，机器人估计偏移 6.652 mm，事后单比例对照 6.656 mm。612 对在测量前已双边停止计分。保留原控制器。3 个相机校验失败分片保留日志，仅按原清单补齐缺项。评分作业 7753517，计入失败共 1.184 GPU 小时、19.476 CPU 核小时，不含本机分析和打包。无新 Plus 评测，未写课程共享目录。
[中文报告](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/placement_margin/README.md) · [英文稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/placement_margin/margin.pdf) · [交互回放](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/placement_margin/cases.html) · [逐例记录](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/placement_margin/stats/pairs.csv) · [私有复算包](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/placement_margin/margin_private.zip) · [解压复核](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/placement_margin/logs/archive-7753675.log)

## 2026-12-14 · 按物体位置检索整条示范，检验历史成功率和分目标监督

6 个任务，1,536 个程序化 clean 开局。最近邻成功 1,118，历史成功率 1,346，整任务监督 1,323，分目标监督 1,327。分目标相对整任务救回 24 次、损失 20 次，95% 区间 −0.59 至 +1.11 个百分点，主检验未通过。旧开发集 12 个物理起点的 72 个扰动输入，依次为 50、61、58、53 次成功。历史规则的扰动优势相对同起点 clean 缩小 1.39 个百分点，尚无抗扰动提升证据。62 对选中同一示范的开局中有 9 对丢掉成功、4 对变为成功。后续配准设计尚未执行。

共 9,720 条计分轨迹，另有 12 条验收重复不计分。两次 CPU 错误均保留原日志，修复后审计完成。实验分配 32.289 CPU 核小时和 0.05361 GPU 小时，另计打包复核。没有训练 Cosmos 或使用封存评测，未写课程共享目录。
[中文结果](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/goal_selection/README.md) · [英文研究稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/goal_selection/study.pdf) · [逐例对照](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/goal_selection/explore.html) · [计分协议](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/goal_selection/protocol.md) · [复算包](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/personal_archives_20261214/goal_selection_private.zip) · [复算日志](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/goal_selection/logs/archive-7754169.log)

## 2026-12-14 · 图像定位误差、示范配准与重复输入核验

六项任务 186 个训练开局做四折校准。42 个验证开局中预测损失下降 6.12%，改善 266.6 mm⁴，配对 95% 区间 −580.7 至 +1,174.2。四项其他任务 28 个开局损失增加 3.12%。未达到原定执行门槛，未启动加权控制器。复用 9,720 条既有轨迹，1,620 份相机位置读出逐值一致。旧开发集 12 个物理起点的 359 对共同示范有 69 对翻转，其中 62 对失败侧真实场景定位误差更高。原定 72 个扰动输入中，46 个成功数有变化，43 个方向一致。六组光照输入经预处理相同，去重后为 66 个输入、39/41 方向一致。该比值不是控制成功率。第一次 CPU 核验因重新载入状态后出现极小数值差而失败。恢复原初始化及静置流程后已逐值通过。含失败用量 0.06306 GPU 小时、2.23167 CPU 核小时，打包另计。没有新增策略训练、任务轨迹或课程共享目录写入。
[中文报告](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/registration_uncertainty/README.md) · [14 页研究稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/registration_uncertainty/study.pdf) · [共同示范逐例对照](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/registration_uncertainty/explore.html) · [独立复算日志](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/registration_uncertainty/logs/archive-7754568.log) · [私有复算包](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/personal_archives_20261214/registration_uncertainty_private.zip)

## 2026-12-14 · 位置与位移联合监督及绝对坐标的配对控制检验

308 条训练示范与 70 条已有验证示范。768 个新 clean 开局上，三项平均误差从 6.853 mm 降至绝对位置 6.397 mm 和联合监督 6.391 mm。联合额外改善 0.006 mm，区间跨零，未通过准入，未进入策略。看过定位后追加的闭环比较固定同一历史选择器，原读出 675/768，绝对位置 691/768，救回 35，失去 19，净差 +2.08 个百分点，配对区间 [+0.26, +3.91]。两组共享训练库。首次子进程导入失败已修复。实际计分 1642 条，另 12 条复核不计分。没有执行新 Plus 或改动 Cosmos。

[中文报告](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/joint_location/README.md) · [19 页英文稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/joint_location/study.pdf) · [逐例检视](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/joint_location/explore.html) · [压缩包复算](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/joint_location/archive-7755104.log) · [个人归档](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/personal_archives_20261214/joint_location_private.zip)

## 2026-12-14 · 分离示范库后的物体位置监督与外观检验

已完成。两个互补分组内部定位示范与动作库互斥。六任务 384 个新物理开局，已暴露的开发外观模板，6,144 次计分和 12 次反序复核。固定 Original 选择的示范后，绝对位置监督使 clean 从 615/768 到 626/768，扰动从 1,561/2,304 到 1,536/2,304。扰动净差 −1.09 个百分点，95% 区间 [−2.47, +0.26]。扰动相对 clean 的优势变化 −2.52 个百分点，固定任务区间 [−4.95, −0.04]。去掉双杯任务会使扰动净差转正。未达到稳健性准入。完整数据定位器也在同图离线比较中出现 clean 改善、扰动退化。新敏感性损失仅实现与验梯度。未训练新损失、未开保留集、未更改 Cosmos。

[研究摘要](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/independent_field/README.md) · [英文稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/independent_field/study.pdf) · [逐例对照](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/independent_field/paired.csv) · [独立重算](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/independent_field/archive-7755948.log) · [私有归档](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/personal_archives_20261214/independent_field_private.zip)

## 2026-12-14 · 物体位置监督与手腕目标稳定性

已完成。六任务 12 组定位器，新训练 Stable 和等惩罚值的 Ridge 共 24 个。只用 clean 训练，42 条验证示范和另 768 个 clean 开局均通过。开发评测复用 384 个旧开局，新增 6,144 条、复用 6,144 条，另 6 条旧策略复核一致。Stable 的 clean 为 620/768，扰动合计 1580/2304。相对 Absolute、Ridge、Original 的扰动净差和配对 95% 区间按百分点计分别为 +1.91 [+0.82, +2.99]、+1.78 [+0.82, +2.78]、+0.82 [-0.43, +2.08]。预设闭环标准未通过。仅为已暴露开发数据，没有打开 306 个保留案例或更新 Cosmos。

[中文结论](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/stable_location/README.md) · [英文研究稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/stable_location/study.pdf) · [逐条结果](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/stable_location/paired_controls.csv) · [私有复核](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/stable_location/archive_receipt.txt) · [证据包](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/stable_location/stable_location_private.zip)

## 2026-12-14 · 均匀位置监督与轨迹加权的配对检验

已完成。复用三种定位器并新增与 Stable 等惩罚值的 Equal，四组共享检索和执行规则。只用 clean 示范训练，六任务 768 个新开局，24,576 条计分轨迹，24 条逆序复核。扰动下 Stable 3336/4608，Equal 3326/4608，分歧 100 胜 90 负，配对差 +0.22 [-0.41, +0.85] 个百分点。扰动差减 clean 差为 +1.13 [+0.02, +2.28]，相对 Original 的扰动差为 +0.56 [-0.28, +1.43]。均匀惩罚比 Absolute 多完成 53 次，轨迹加权多完成 63 次。事后逐条核对，两组共同救回 135 次、共同丢失 67 次。扰动差减原画面差虽然为正，但其中包含 Stable 在原画面少完成的 14 次。没有证据确认它能稳定超过 Original。建议保留 Equal 作为必要对照，停止在这批数据上继续调轨迹权重。 自定义开发开局，扰动设置已见，未打开 306 个保留案例。

[中文结论](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/weight_test/README.md) · [英文研究稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/weight_test/study.pdf) · [配对记录](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/weight_test/paired.csv) · [独立复核](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/weight_test/archive_receipt.txt) · [私有归档](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/personal_archives_20261214/weight_evidence.zip)

## 2026-12-14 · 物体位置偏差的代价与闭环对照

已完成。用 186 条 clean 训练示范和另 42 条验证示范测量 1 cm 位置错误的损失。7,380 条计分轨迹含 540 条无偏移执行。验证 Brier 从 0.09336 降到 0.09005，平均改善集中在个别任务。按位置区分的贡献较明确，轴向增量不确定。随后在已见的六任务开发场景新增 6,144 条闭环。扰动下 Axis 3339/4608，Equal 3326/4608，配对 126 胜 113 负，净差 +0.28 [-0.37, +0.93] 个百分点。扰动差减 clean 差 +0.87 [-0.35, +2.08]，相对 Original 的扰动差 +0.63 [-0.24, +1.52]。风险加权让高风险坐标的综合误差略降，但没有确认额外闭环收益，暂不扩大这个损失。 未使用 306 个保留案例，未更新 Cosmos。

[中文结论](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/role_cost/README.md) · [英文研究稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/role_cost/study.pdf) · [配对记录](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/role_cost/paired.csv) · [独立复核](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/role_cost/archive_receipt.txt) · [私有归档](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/personal_archives_20261214/role_cost.zip)

## 2026-12-14 · 多物体位置误差与任务成功

六个任务，186 条训练和 42 条验证示范。计分 12,340 次模拟，另有 106 次逆序重放。将真实定位偏差逐个加回，已知所有单位置效果后，组合预测仍错 11/168 次。5 张表中，同一位置改动可随其他位置而产生相反效果。29 张表有某种位置更准却从成功变为失败的组合。在已见的自定义开发面板上，扰动组 Pair 3319/4608，Main 3315/4608。Pair 单独成功 49 次，Main 单独成功 45 次。配对差 +0.09 [-0.30, +0.48] 个百分点。相对 Equal 差 -0.15 [-0.93, +0.63]，相对 Original 差 +0.20 [-0.41, +0.80]。扰动净差减原画面净差 +0.09 [-0.72, +0.87]。稳健性判据未通过。 这是使用示范动作库的控制器，未更新 Cosmos，未打开 306 个保留案例。

[中文结论](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/combined_errors/README.md) · [英文研究稿](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/combined_errors/study.pdf) · [逐例查看](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/combined_errors/explorer.html) · [独立复核](/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/combined_errors/archive_receipt.txt) · [私有归档](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/personal_archives_20261214/combined_errors.zip)

## 2026-12-14 · 连续物体位置与离散动作选择

186 条训练示范，42 条验证。连续定位把水平平方误差从 56.56 降至 30.66 mm²。只准在旧坐标中逐处选择，131/168 次成功，Equal 为 133/168。效果预测未超过预测零影响，未启动新模拟。128/168 组的新连续坐标在计划手腕误差上优于全部旧组合，尚未执行这些新坐标。自建开发面板整组切换分析在查看后追加，三类扰动 3354/4608 对 3326/4608，差 +0.61 个百分点 [−0.02, +1.24]。不作正式 OOD 收益结论。306 个预留案例未打开。

[中文说明](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/site_value_20261214/README.md) · [英文稿](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/site_value_20261214/study.pdf) · [复核](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/site_value_20261214/archive_receipt.txt)

## 2026-12-15 · 连续平面坐标修正与示范迁移的闭环对照

主实验及两项探索性对照已完成。768 个新起点，18,432 次主实验和 12,288 次补充执行，30 次一致性复核不计分。三种已知扰动合计，Continuous 为 3791/4608，Equal 为 3381/4608，Kernel 为 3639/4608。相对 Kernel 增加 3.30 个百分点 [2.15, 4.47]，干净环境增加 3.65 个百分点。按物理起点配对。去除本任务的共享校准标签后为 3817/4608，限制为三种估计的最近凸组合后为 3707/4608。平均控制效果提升，针对新扰动的额外收益仍待独立检验。保留的 306 个案例未使用。复核 8,312,533 条动作和 43 份重算结果。

[中文说明](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/README.md) · [英文稿](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/study.pdf) · [交互案例](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/viewer.html) · [复核](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/archive_receipt.txt)

## 2026-12-15 · 新外观下的位置修正与场景交换

冻结旧模型。自建的 32 组外观跨 6 个任务、768 个新物理起点。扰动执行 Continuous 3948/4608，Kernel 3832/4608，差 +2.52 [+1.52, +3.47] 个百分点。干净差 +2.86 [+1.04, +4.69]。主检验为扰动差减干净差，-0.35 [-2.28, +1.61] 个百分点。未通过预先指定的额外鲁棒性标准。附加交换对照在扰动下为 3690/4608。18 次重复检查不计分，保留 306 个预留案例未访问。未重新训练、变更旧结果或写入课程共享区。

[中文说明](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/README.md) · [英文稿](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/study.pdf) · [逐例查看](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/dashboard.html) · [归档校验](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/archive_receipt.txt)

## 2026-12-15 · 手腕示范以外的物体位置监督

顺序为纯手腕、抓取物、放置目标、两者。干净成功数 572、605、583、605，每组 768。自建扰动成功数 1586、1695、1649、1758，每组 2304。两类监督相对手腕在扰动下差 +7.47 [+5.73, +9.24] 个百分点。相对干净的额外差 +3.17 [+0.17, +6.29] 个百分点。结果限于已查看的六任务开发场景及独立轨迹控制器。未访问 306 个保留案例，也未写入共享区。24 次逆序复测不计分。

[中文总结](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/README.md) · [英文稿](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/study.pdf) · [案例](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/paired.csv) · [归档](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/receipt.txt)

## 2026-12-15 · 位置监督的方向修正与抓取验证

独立示范控制器在六项固定任务的 768 个新起点上完成配对测试。主实验 12,288 次。自建扰动下手腕 A、投影 L、添加横向修正 T、位置监督 B 分别成功 1551、1592、1630、1763 次，各 2304。主比较 B − L 为 +7.42 [+5.86, +9.03] 个百分点。B − A 为 +9.20 [+6.94, +11.41]，扣除原图后的差为 +3.99 [+0.26, +7.64]。单看 B − L 扣除原图后为 +2.73 [-0.56, +6.03]，仍含零。三个篮子任务净减 6 次，其他任务净增 218 次。

看过结果后用同样起点做了 6144 次等长对照。B − N 为 +7.86 [+5.82, +9.85]，B − M 为 +21.44 [+18.97, +23.91] 个百分点。未另计独立样本。旧回放 1238 次和逆序验收 36 次不计分。未使用 306 个保留案例，不更新 Cosmos 和共享目录。分配 GPU 344 秒，含 GPU 作业主机共分配 CPU 76.00 核时。

[中文报告和英文论文下载](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/transport_stages_20261215/report.html) · [私有复核包](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/transport_stages_20261215/transport.zip)。最终清单 SHA256 为 `1e8bc2d893d9abd584fad291e90603365b49681666b80b6483a5988808473fda`。

## 2026-12-15 · 物体位置监督下的首次抓取与放置

冻结位置监督与参考示范，复用同一批 768 个起点。新增 9,216 条抓取和 6,144 条放置执行，42 条技术检查不计分。42 条独立示范的首次抓取偏移误差从均值预测的 12.01 降到动作条件预测的 9.98 毫米。扰动下保留原示范完成 1763/2304，视觉偏移 1733，固定均值 1731，动作条件 1735，同向放置补偿 1741，反向补偿 1682。相对原示范，动作条件差 −1.22 [−2.56, +0.09] 个百分点，同向补偿差 −0.95 [−2.17, +0.17]。保留原示范。仅计算到图表核验，使用 58.78 CPU 核时，无 GPU、共享区写入、正式成绩或保留案例。新增部分属于开发实验。

[中文报告](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/grasp_targets_20261215/README.md) · [13 页英文稿](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/grasp_targets_20261215/paper.pdf) · [成败案例图](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/grasp_targets_20261215/grip_cases.png) · [复核说明](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/grasp_targets_20261215/GUIDE.md) · [私有归档](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/grasp_targets_20261215/grip_study.zip)

## 2026-12-15 · 物体位置监督跨控制器验证

已完成。按完整任务名匹配六项任务，每项四个起点。72 个原生 v184 记录全部复现。只在首个闭合指令段加修正，69 个触发场景产生 138 条新闭环轨迹。三例未触发继续沿用原策略。背景纹理与光照合计，原生 26/48，腕部 27/48，物体 26/48，物体相对腕部 -2.08 个百分点，起点配对区间 [-8.33, +4.17]。同场景完整示范控制为 29/48 和 33/48。这是已暴露的开发子集。另有 138 段局部方向校正，未计入任务成功。未新增策略训练或共享目录写入。

[简报](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/README.md) · [分任务](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/by_task.md) · [逐案](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/cases.csv) · [16 页英文研究稿](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/paper.pdf) · [复核](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/GUIDE.md)

## 2026-12-15 · 物体位置监督与闭合前的运动响应

已完成。相同 48 个已暴露扰动案例，物体原方向 B 26/48，校准方向 CB 28/48，新增成功 3、丢失 1，差值 +4.17 个百分点，按起点重采样的 95% 描述区间 [+0.00, +10.42]。未触发的 3 例仍计入。共新增 136 条，2 条动作完全相同并复用。校准前后共 274 条不同执行通过独立 CPU 物理检查。未更新策略或重跑正式集。不能从开发子集外推到完整基准。

[简报](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/response_20261215/README.md) · [配对](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/response_20261215/contrasts.csv) · [英文稿第 17–18 页](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/response_20261215/paper.pdf) · [复查](/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/response_20261215/GUIDE.md)

## 2026-12-15 · 提前一组动作与物体位置预警

已完成。186 条 clean 示范拟合的预警器在验证中提前一组预报闭合 17/42，时钟为 16/42，原生 clean 为 9/24。两项覆盖门槛均未通过，没有更新视频策略，也没有新增闭环任务。160 段物理回放中，69 个有原生闭合的场景计入主分析。相同物体修正提前八步使手腕相对原生多移动 1.168 毫米，向参考点多靠近 0.323 毫米。相对腕部监督的额外改善只有 0.024 [−0.122, 0.174] 毫米。两个已暴露开发档案中，只换 clean 物体预测分别改变 2/48 和 0/48 个光照与纹理报警，换轨迹则改变 11/48 和 4/48 个。停止将预警器直接用于策略。未触及预留集。

[简报](/path/to/Conv_AI/alignment/research_week_20261204/reach_timing_20261215/README.md) · [研究稿第 19–21 页](/path/to/Conv_AI/alignment/research_week_20261204/reach_timing_20261215/paper.pdf) · [复核](/path/to/Conv_AI/alignment/research_week_20261204/reach_timing_20261215/GUIDE.md)

## 2026-12-15　物体位置监督与手腕预测的方向差异，分阶段动作控制器

已完成。六个任务共 22,128 次计分闭环，1,188 个物理起点，5,984,787 条命令已重算。单项自建扰动下，物体组相对手腕组从 1,839/2,304 到 2,150/2,304，相对保留沿线分量的对照提升 6.73 个百分点。384 个新起点上，两份互斥训练集平均的方向收益为 +8.72 [5.99, 11.33]，扣除 clean 为 +3.26 [0.26, 6.25] 个百分点。事后逐个删去任务，后者仅 3/6 次区间下限仍为正。整体换标签扣除 clean 的区间跨零。两批已暴露 Plus 开发子集的光照与纹理均为 42/48，腕部为 34/48 和 37/48。无完整基准或 Cosmos 增益结论。未访问保留评测集。至复核阶段分配 71.52 CPU 核时与 0.0689 H100 小时，包含失败与恢复开销。

[报告](/path/to/Conv_AI/alignment/research_week_20261204/phase_policy_20261215/README.md) · [论文草稿](/path/to/Conv_AI/alignment/research_week_20261204/phase_policy_20261215/object_locations.pdf) · [逐例](/path/to/Conv_AI/alignment/research_week_20261204/phase_policy_20261215/cases.html) · [敏感性](/path/to/Conv_AI/alignment/research_week_20261204/phase_policy_20261215/sensitivity.md) · [复算包](/path/to/Conv_AI/alignment/research_week_20261204/phase_policy_20261215/results.zip) · [校验记录](/path/to/Conv_AI/alignment/research_week_20261204/phase_policy_20261215/receipt.json)

## 物体位置监督在原生动作流中的传递与闭环核验（2026-12-15）

冻结 v184 10k，在同一清单的 24 个物理起点、72 个画面输入上，新跑 288 条完整任务并用 CPU 重放核验，另复用 72 条原策略。只用已暴露开发集。48 条灯光或纹理扰动中，原策略 N 26、手腕 A 27、沿线 L 28、等长 C 27、物体 B 26。B 对 L 零胜两负，对 N 各胜一例。没有观察到额外净收益。固定 42 条验证示范，第三步插入 5 mm 修正，最终指令变化平均等效 0.066 mm。最后一步插入保留 5.001 mm，尚未运行该对照的完整任务。其他物理测量单独报告。共 2.615 H100 小时，含失败。保留集未使用，未修改旧权重或共享目录。

另核实解除暂停所指的 784-token 续训，5,000 个更新窗口两组逐条同序。旧 15k 对照和 V-JEPA 2 对齐 clean 均 20/20，旧 OOD 开发集分别 66/120、65/120。这是历史实验，未再次训练。

[中文结论](/path/to/Conv_AI/alignment/research_week_20261204/contact_flow_20261215/findings.md) · [论文](/path/to/Conv_AI/alignment/research_week_20261204/contact_flow_20261215/object_supervision.pdf) · [逐例页面](/path/to/Conv_AI/alignment/research_week_20261204/contact_flow_20261215/cases.html) · [复算](/path/to/Conv_AI/alignment/research_week_20261204/contact_flow_20261215/verification.md) · [回执](/path/to/Conv_AI/alignment/research_week_20261204/contact_flow_20261215/receipt.json)

## 同一物体位置修正移到最后一次速度更新（2026-12-15）

冻结 v184 10k，24 个物理起点，clean、灯光、纹理共 72 个输入，288 条新执行都完成并在模拟器逐条回放。原策略和第三步结果复用。扰动中，首次干预后 B 相对原策略的平均手腕位移从 0.077 增至 2.257 毫米。末步 B 27/48，投影 L 25/48，原策略 26/48。预设联合标准未通过。属于已看过的开发子集。导引修正针对抓取。没有新训练或保留集评测。pilot 的 4 条记录在保存后因数组比较异常退出，独立复核通过且未重跑，缺执行后模型指纹。另两份回执因文件配额失败，原动作文件完整，回执恢复后全部通过 CPU 回放。含该分配共 2.391 H100 小时。

[中文分析](/path/to/Conv_AI/alignment/research_week_20261204/terminal_guidance_20261215/findings.md) · [论文草稿](/path/to/Conv_AI/alignment/research_week_20261204/terminal_guidance_20261215/object_supervision.pdf) · [逐例](/path/to/Conv_AI/alignment/research_week_20261204/terminal_guidance_20261215/cases.html) · [回执](/path/to/Conv_AI/alignment/research_week_20261204/terminal_guidance_20261215/receipt.json)

## 同一组物体位置预测在抓取和放置中的作用（2026-12-15）

新抽的 48 个物理起点各配干净场景和已知纹理。视频策略 480 条均完成并经独立物理回放，阶段控制器另 384 条均完成并独立复算命令。纹理下原策略 8/48，闭合窗口物体 9/48，闭合窗口投影 10/48，宽窗口物体 8/48。CB 同时优于 CL 与 N 的预设双项标准未通过。阶段控制器按投影、只改抓取、只改放置、两者都改分别完成 40、41、40、42 次。六任务自定义开发实验。没有新训练。分配 3.996 H100 小时，含 4 个计分前渲染检查失败的作业。

[中文报告](/path/to/Conv_AI/alignment/research_week_20261204/contact_window_20261215/findings.md) · [论文](/path/to/Conv_AI/alignment/research_week_20261204/contact_window_20261215/contact_window.pdf) · [逐例](/path/to/Conv_AI/alignment/research_week_20261204/contact_window_20261215/paired.csv) · [回执](/path/to/Conv_AI/alignment/research_week_20261204/contact_window_20261215/receipt.json)

## 四个动作事件的物体监督分解与两点选择（2026-12-15）

六任务固定阶段控制器使用 186 条干净示范。[源码、论文、中文说明和全部证据](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip)。共新增 18,080 条闭环轨迹。组合扰动面板为已见的自定义模拟变化，同起点的 384 组 clean 和组合扰动分别保留。另一组 48 个物理起点使用已暴露的 LIBERO-Plus 纹理定义。视频策略没有新增训练或评测。

- 同一组预测里，投影 LL 完成 296/384，只恢复抓取 BL 为 315/384，只恢复放置 LB 为 307/384，完整 BB 为 320/384。抓取贡献 4.17、放置 2.08 个百分点。两者直接比较区间跨零。
- 四事件逐个从纯手腕换为物体目标，完整执行 16 种选择。手腕 247/384，完整物体 320/384。第二次放置贡献 10.42 个百分点。后验均值对照分为手腕到均值 +8.85，均值到图像目标 +1.56 个百分点。
- 训练数据内选两个事件为 303/384，比均匀选择期望高 4.51 个百分点，未胜过固定选两次放置 309/384。另一批纹理下为 37/48，比均匀期望低 3.13 个百分点。未证明跨面板通用收益。原始方法训练遵循不使用评测扰动的约束。
- 压缩包内直接查看 findings.md、paper.pdf、summary.png 和 tables/matched.csv。验证记录为 verification.json。VERIFIED 28 tables 28 identical 14592 paired custom trials 768 texture panel trials 5120 new mean controls 39936 edge checks。

## 放置点预测与场景配对的前瞻实验（2026-12-15）

已完成。个人项目的原压缩包按字节保留旧前缀，在独立的 trust/ 下仅追加新记录。[完整归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip)。只需提取 trust/reader.zip 即可阅读，英文稿 trust/paper.pdf，中文说明 trust/findings.md，汇总图 trust/summary.png，配对表 trust/tables/matched.csv 与 trust/tables/swaps.csv。清单 SHA-256 为 8fb3585e86b234a901512119174c1ec4361e7131bd03acfddb46e27ab3ad6d4b。

六任务 186 条干净示范和 768 个新物理起点。前三点都读物体位置，仅改变第二次放置。组合扰动下手腕、训练均值、直接目标、固定系数手腕、自适应手腕、自适应目标、前三点推断分别成功 569、622、641、617、623、624、618 次。直接目标与固定均值的 19 次净差都来自双杯。自适应手腕比原手腕在干净场景少成功 12 次，没有满足预设保留标准。保留直接预测作为参照。

交换场景诊断中同一任务和外观下的预测位移分布完全相同。正确匹配 1286/1536，互换 1249/1536。去掉双杯后为 1062/1280 与 1064/1280。去掉双杯时，误差从 9.62 降到 6.35 毫米，986 对手腕最大间距超过 1 毫米，正确匹配净减 2 次。未证明跨任务净收益。三个预设标准均未通过。仅为固定分阶段控制器和已知的自定义模拟分布。没有新 Cosmos 训练和正式评测。

核对 13824 个条件，其中 12065 次计分执行和 1759 个相同路径复用，另有 35 次逆序技术检查。11 张主表和 3 张后续运动表复算通过，共 3284686 条命令。到主分析含失败分配共 47.23 CPU 核小时、380 H100 秒。渲染分片 7769641_0 和 _1 内存不足的处置已记录。未写入课程共享区。

## 位置监督、容差与实际控制收益（2026-12-15）

完成。个人项目[完整证据](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip)内使用 margin/，读者包为 margin/reader.zip。英文稿 paper.pdf、中文说明 findings.md、交互页面 explorer.html 和逐例表 tables/traces.csv。主清单 SHA-256 为 7c94c87dd50c536d1a2ff77cb4d49acb6dca79f1e0c15d363614c9f3cfb6b2ef。旧归档前缀与两套旧清单均已复核。主表和补充表独立复算通过。

六任务 186 条干净示范，768 个新物理起点各配两种外观。组合扰动下，正确放置位移 638/768，同外观跨布局交换 617/768，均值 621/768，联合区域直接预测 631/768，相对位移加局部抓取 630/768。保留直接局部预测。双杯贡献 20 个净成功，其余五任务为 538/640 和 537/640。对五任务全部更严格水平容差取平均，正确配对提高 1.32 个百分点，四项同时区间 [0.60, 2.04]，比原规则差距大 1.16 点。松爪后保持十步的精度差异仍不确定。只支持特定阶段控制器曾更接近中心。没有证明 OOD 实用收益。

7,680 个条件，6,912 条计分轨迹，768 个完全相同计划复用。主分析 43 项 Slurm 分配共 30.92 CPU 核小时与 321 H100 秒。额外分析首次 7770775 浮点严格判等失败，7770779 按主分析重建距离后通过。没有更换路径。历史 Cosmos 的 480 条已见执行记录另记，原生 v184 纹理 8/48，两个水平范围均放大两倍仍 8/48。没有新增 Cosmos 训练、正式测试或课程共享区写入。

## 放置后重新抓取的物体位置监督实验（2026-12-15）

完成。原归档字节前缀与三份旧清单均已核验。[项目证据包](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip)中单独提取 handoff/reader.zip。内含 paper.pdf、findings.md、explorer.html、六个双视角 MP4、逐条记录和 check_reader.py。主清单 SHA-256 为 05e4db85d7f0840e5ffebb13fae30751839905a1697bcea391e34256434c30ce。

六任务的 768 个已见物理起点，配对两种视觉条件。预先固定的五任务组合扰动主表中，BB 和 YY 的原任务成功为 538 与 537，重新抓起后为 307 与 279。每组 640 个开局。净增 28 次中 27 次来自双方均已放稳的开局。与另一布局互换相比提高 4.38 点，同时 95% 区间 [1.25, 7.50]。对固定均值 MM 302 次仅多 5 次，区间跨零。前后匹配效应和手腕记忆也未通过标准。黄油任务 124 次原生 BB 已放稳且分离的开局中都碰到篮筐，未接触黄油。保留该任务。

另两个已见 LIBERO-Plus 开发子集换全部动作监督后，物体对手腕完整成功分别为 28/48 对 15/48 和 42/72 对 25/72。事后补齐三因素才观察到返回目标的作用依赖前面如何放。只用 36 个独立物理起点，追加动作属于自定义任务。没有新增正式测试或 Cosmos 训练。

18,432 个主条件，15,872 次实际执行，2,560 条计划复用。936 条开发延续、936 条事后新组合。61 个分配记录中包含 7771142 旧表相对目录错误与 7771143 未启动，补正后通过。数值实验和录像约 80.79 CPU 核小时，零新增 GPU。旧结果、失败日志及源文件全部保留。无课程共享区写入。

## 放手后再观察与旧抓取点监督（2026-12-15）

完成。个人项目[归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip)中的 refresh/reader.zip 包含 findings.md、八页英文稿 paper.pdf、explorer.html、逐例记录、校正器与离线验证。主清单 SHA-256 为 3713f331b3a0ae0255acca911f968e18d398a267dd86465ca1e15045a9d352e9。旧归档字节前缀已核对。

六任务 384 个新物理起点，32 个外观块。组合扰动回抓成功数为 V 旧抓取点 208、P 自身状态 222、W 手腕 227、C 校正后中心 201、B 原计划 204、Y 交换视觉修正 188。V−Y 提高 5.21 点，同时区间 [1.04, 9.11]。V−P 为 −3.65 点，同时区间 [−7.81, 0.00]。单独按干净验证集选参的 P 和 C 为 205 与 213。奶酪任务中 8 个始终失败的开局贡献了全部平均误差下降，同时有 12 个从成功变失败。事后外观交叉控制同一撤手状态，干净起步下腕部干净与扰动为 246 和 211，扰动起步为 223 和 208。单独导出后干净起步有一个摩卡壶案例的双指接触判定变化，主表 247 保留。

4,608 个主条件，1,536 个单独选参对照，1,536 个事后外观交叉重放。新增干净模拟 240 训练与 72 验证，黄油可达性诊断 32 个条件。数值工作共 43.88 分配核小时及 292 H100 秒，包含 7771601_1 和 _2 超时，7771689 同种子恢复。无 Cosmos 续训、正式留出评测或课程共享盘写入。

## 抓取修正幅度与成败监督（2026-12-15）

完成。私有[证据归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip)内的 choice/reader.zip 含 findings.md、12 页英文稿 paper.pdf、summary.png、explorer.html、六段同步录像、拟合和推理复核、逐条结果。主清单 SHA-256 为 a51741242e9446c0258d0c2c899b03ddb9455d11fddaf205c9c4f7f6164aae45。保留全部旧字节前缀和历史失败记录。

六任务 768 个新开局，64 个外观块。新方法 A 按成败选修正幅度，干净与组合扰动分别 527 和 436，按位置误差 E 为 503 和 416，手腕 W 为 501 和 446。扰动下 A−E +2.60 点，同时 95% 区间 [+0.13, +5.21]。A−W −1.30 点 [−4.17, +1.43]。半修正 443，完全修正 411，按任务固定和交换比例均为 431。未通过优于固定规则的标准。事后检查 103 个带标签且结果可变的扰动输入，31 个离旧抓取点最近的动作失败。两个历史开发子集的扰动下 A 和 W 为 28/48 对 28/48 以及 38/72 对 43/72，均要求新增回抓。

新增干净校准 3,456 条，主评测 4,608 条和开发延续 468 条。12 次单独在线执行完整一致。数值作业 43.96 核小时与 361 H100 秒。另计 1,067 核秒。7772297 的测试断言错误经 7772311 更正，无学习器修改。未续训 Cosmos，未使用保留集或课程共享盘。

## 抓取区域监督与物体坐标配准（2026-12-15）

完成。个人[研究归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip)内单独提取 region/reader.zip。中文 findings.md、14 页英文稿 paper.pdf、主图及示例、全部开局浏览器、实际控制录像、离线预测器和独立复算。主清单 SHA-256 为 109be250d071409a2df6ef9239dff8bce10694fb5ead7554ea992a6180213460。

主对照 R 用真实旧抓取点对齐训练动作，干净成功 817/1152，扰动 692/1152。保持手腕 664、半修正 651、全修正 613、上轮三选一 642。R−W +2.43 点，同时 95% 区间 [+0.43,+4.51]。但每任务固定偏移 694、手腕坐标建图 703、预测点对齐 702。没有新增真值标签收益。摩卡壶贡献 33 次净成功，事后去掉该任务剩余五个任务为 −5/960。扰动下只有 7/1152 个开局通过视觉估计的支持度筛选。955 个有标签开局里，只替换查询原点为真值，R 681 到 704，仅用于诊断。12 次在线重放逐条完全一致。

原始归档前缀已核对。17,280 条干净模拟校准，34,560 条新开局回抓。验证集三种方法分别 139、138、140 次成功，分母 192。数值作业 53.61 分配 CPU 核小时与 337 H100 秒。Slurm 两次提交被拒，未分配资源，拆分调整后全部完成。无新增 Cosmos 更新、官方保留测试或课程共享区写入。

## 回抓定位校准与可恢复范围（2026-12-15）

本轮完成 2,304 个新布局的干净与扰动画面配对测试。用 350 个干净有效标签估计视觉修正权重，另有 178 个有效标签做验证。冻结原区域图、匹配权重、15 个动作和控制器。只改查询原点。组合扰动下旧规则 1376/2304，局部校准 1391/2304，始终采用视觉 1390/2304，手腕图 1399/2304，预测点图加同一校准 1380/2304。相对旧规则净变化 +15 次，+0.65 [−0.30, +1.61] 个百分点。定位 RMSE 从 10.91 到 9.47 mm。没有同时通过两项预设检验。与始终采用视觉相比，未证实局部权重带来额外控制收益。与预测点建图并使用相同新权重相比，未证实真实位置配准有额外控制收益。

任意标量权重的事后可达数下界和上界均为 1,437。15 个动作中至少一个能成功的有 1488 个，至少 51 个可行布局无法只靠改权重恢复。69,120 次候选动作模拟只构成每个条件下的 2,304 个开局。自定义回抓实验，未使用官方保留评测，未续训 Cosmos。

主稿为 manuscript.pdf，中文入口 findings_final.md。局部校准改善 RMSE，但中位误差从 3.27 变为 5.16 mm。事后检查显示，仅 6 个扰动开局需要两个端点以外的权重。黄油 370 个合格扰动布局和 374 个合格干净布局都未检测到回抓指垫接触。

[长期研究归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip) 中的 `source_gate/reader.zip` 保存论文、中文摘要、交互浏览器、影像、复核器和原始表。主清单 SHA-256 为 `7ca430c47735e6fc5c082aed9e36929b335840e31212e9f68907495cc541c963`。

## 物体位置监督与篮筐接触限制（2026-12-15）

正常物理下，分任务抓取高度与共用高度在干净画面均为 203/384。自建组合扰动中分别为 150/384 和 151/384，配对增加 2 次、损失 3 次，差 −0.26 个百分点，97.5% 区间 [−1.56, +1.04]。未观察到分任务高度带来额外成功率收益。

119 个具备回抓条件的扰动黄油布局中，指垫最低点始终高于目标。只关闭手掌与篮筐侧壁的碰撞后，双指接触从 0 次升到 110 次，持续提起仍为 0 次。使用校准水平目标、提前下降并指定任务高度时，正常物理提起 0 次，关闭同一组碰撞后提起 108 次。改物理的结果只用于诊断。三任务自建回抓实验，无新增 Cosmos 训练或官方评测。

[长期研究归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip) 中的 `access/reader.zip` 保存英文研究简报、中文结论、示例录像、逐例表和复核器。主清单 SHA-256 为 `cc57e067d6c26e22cef484e7cc58e2064fbf9f6ef5aa4e3a887470e5f7239274`。

## 放置方向与物体上部位置监督（2026-12-15）

三项自建篮筐回抓任务，384 个新开局。组合扰动下，原控制器按时放好并持续回抓 143/384，黄油侧放加上部位置预测 191/384。相同放置下，预测物体中心 136/384，直接按指令回抓 170/384，平均修正 197/384，去掉撤手图像项 205/384。原任务按时放置从 299/384 降至 269/384。旧口径包含等待期才首次完成的布局，已用逐步标志按方案修正，见 place/corrected/。

独立黄油复验 128 个新开局，正 X、负 X 和原位的扰动按时放置分别为 118、81、124 次。正 X 对原位未通过容许损失 5 个百分点的预设检验。正 X 预测上部回抓 67 次，直接按指令回抓 79 次。支持在此任务中改变位置监督目标，未证实腕部视觉有额外鲁棒性收益。控制器独立于 Cosmos，无官方评测。

[长期研究归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip) 中的 `place/reader.zip` 保存英文稿、中文结论、浏览器、三组录像、配对结果与复算程序。主清单 SHA-256 为 `713f8438f859be4c29bea4dc7abd0e7fba7d9b518c1b46c5341a13f334a0df5c`。

## 留出物体的回抓决策与位置监督（2026-12-15）

三任务，回抓定位与选择同时排除目标物体。上游认识原任务。独立 864 个开局、两种视图，8,640 次物理动作分支全部复核。组合扰动下指令 B 成功 301 次，跨物体上部位置 H 为 197 次，几何监督选择 C 为 197 次，成败监督选择 G 为 297 次，状态选择 N 为 303 次。G 相对 C 增加 11.57 个百分点 [8.91,14.24]，相对 B 减少 0.46 个百分点 [−1.50,+0.46]。H 仅 10 次能独立救回 B 的失败。未发现超出固定指令和状态选择器的增益。

已用目标物体标定的预测 D 有 110 次救回机会。跨物体选择器 E 只救回 1 次，损失 1 次。该对照不属于留出物体的定位。自建组合扰动，未使用正式基准。

[长期研究归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip) 内的 `route/reader.zip` 包含中英文说明、影片、配对表、模型、输入和离线复算程序。主清单 SHA-256 为 `02e9ba39c02fa87423e7f4265064eac3a5da92f35a614728854a98e5301a043f`。

## 按真实成败校准回抓位置（2026-12-15）

两项实验均已完成，分别统计。跨目标物体训练的成败选择器在自建组合扰动下成功 297/864，低于原指令 301/864。另取 576 个新开局，在已有单物体标定基础上，每个任务用 8 个干净起点决定是否修正回抓位置。成败校准 K 在干净环境为 339/576，在组合扰动为 224/576。扰动下原指令 180/576，固定上部预测 201/576，固定选择去掉腕部图像项 221/576，校准中心点 227/576。相对指令净增的 44 次全部来自番茄酱。支持在熟悉任务上按成败选择候选点，尚不能归因于额外视觉信息或泛化。任务为放置后再抓取，独立于原 Cosmos 和官方评测。

[长期研究归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip) 内的 `calibration/reader.zip` 包含中英文说明、影片、配对表、模型、输入和离线复算程序。主清单 SHA-256 为 `f6d910dcbc289987467ad1a246024174f1d1d83a3d006af9b62e17e2095d26e7`。

## 位置监督与跨物体回抓选择（2026-12-15）

新交叉任务已完成。2 种首件 × 5 个目标 × 3 个放置指令。720 个干净训练起点、1,920 个独立测试起点，九点实测 23,760 条主要仿真分支。分别留出四类监督。改变照明与桌面后，按抓取成败监督的视觉模型 V 成功 261 次，交换同组腕部图像 S 为 208 次，位姿 P 为 295 次，距离监督 G 为 307 次。V 相对 S 增加 53 次，相对 P 减少 34 次。去掉纸盒，V 与 S 为 86 和 88 次。未通过视觉净收益检验。九点至少一处可行的 563 个状态里，真实中心至上部的整条线段按最近点选取仍漏掉 61 个。允许各轴多偏移 10 毫米后还漏 14 个。以上为自建受控回抓，独立于原始任务和官方 Plus。

[个人项目归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip) 中的 `cross/reader.zip` 包含英文论文、中文报告、全部逐例浏览器、配对影片、训练输入与复算程序。清单 SHA-256 为 `463573bf07c5cd5afcc709edecdfbd81cf146536c5ba2e485df341c209883653`。

## 位置监督与带方向的连续接触修正（2026-12-15）

在 1,920 个新模拟起点上，每个起点实际执行九个网格动作和十个连续动作，共 36,480 条分支。改变光照和材质后，按视觉中心回抓成功 209 次，加上学习的偏移为 192 次，30 胜 47 负，差 −0.89 个百分点，配对 98.75% 区间 [−2.08, +0.21]。同样的两个坐标若先取最近网格点，成功数从 266 到 276。连续与取整的效果相差 −1.41 个百分点，描述性 95% 区间 [−2.34, −0.52]。未通过预定方向和视觉收益标准。实际动作中首要差距在视觉中心相对仅用位姿的中心，少 172 次。这个自定义放置后再抓取任务与正式 LIBERO-Plus 表格分开记录。

[个人项目归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip) 中的 `offset/reader.zip` 包含英文论文、中文报告、全部逐例浏览器、配对影片、训练输入与复算程序。清单 SHA-256 为 `0b2fe8c54d485fb073027c5d34568607e29bf8b7f745cdf3731fc61340e075f6`。

## 按物体家族核验腕图位置修正（2026-12-15）

共识修正在 1,920 个新起点上完成 24,960 条连续动作分支，未通过全部主要标准。改变光照与桌面材质后，位姿基线 P 为 354，旧视觉中心 C 为 192，三组平均 E 为 377，校准缩放 K 为 376，等长平均方向 A 为 359，反方向 M 为 330，共识 H 为 358。H 比 P 多 4 次，+0.21 个百分点，配对 99.17% 区间 [−0.57, +0.99]。P 到 E 净增 23 次，缩短到 H 的移动距离损失 18 次，等长改方向再少 1 次。E 比 P 多 23 次属于次要发现，去掉两种纸盒后少 1 次。没有证据说明它相对位姿的额外收益专属于扰动环境。属于自建回抓任务，保留与正式 LIBERO-Plus 的区别。

[个人项目归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip) 中的 `anchor/reader.zip` 包含英文论文、中文报告、全部逐例浏览器、配对影片、训练输入与复算程序。清单 SHA-256 为 `da45f04e9187b817e87895a6c02e34ee9e7feec9a15de6b388adf8e1a1546423`。

## 纸盒碰撞形状事后核对（2026-12-15）

牛奶盒和橙汁盒 XML 中定义的四个局部接触盒相差绕局部 Y 轴 180 度的旋转。32 对顶点逐一核验，两个目标只能支持同一种碰撞几何。按形状族重加权和配对分析见 [个人项目归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip) 中 shape_check/supplement.zip 内的英文稿附录 D。该包包含主稿和单独的复算代码，SHA-256 为 669fa1f31f9c0cf71d405ecfc050f7eb350b42878eed00f0a231f8b5c60d8e65。未新增控制样本。

## 对六种新物体检验冻结的腕图位置修正（2026-12-15）

在六种新物体、1,728 个起点的自定义仿真回抓中，改变桌面与光照后，位姿预测成功 195 次，三组腕图残差的平均修正成功 197 次，等长反向成功 188 次。平均相对位姿新增 18 次成功、丢失 16 次，配对净差 0.12 个百分点，95% 区间 [-0.41, 0.64]。这组新物体上没有观察到可靠的净改善。

[个人项目归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip) 中的 `xfer/reader.zip` 包含英文论文、中文报告、全部逐例浏览器、配对影片、权重与复算程序。清单 SHA-256 为 `056f6de2902b1e61955bd6b6e320362c44274295c86b4e9f20fab6cc5f89d77c`。

## 目标移动时抓取点能否跟随，成对位置监督能否改善回抓（2026-12-15）

在自定义回抓仿真中，把目标横移 10 毫米后，预测抓点顺着目标移动的距离从冻结模型的 0.32 毫米增到 1.58 毫米。同图像、同标签的直接位置监督达到 1.86 毫米。位置差监督的综合分数更高，主要因为动作幅度减小。独立 864 个起点上，两种监督在光照和桌面同时变化时成功 127 与 126 次，4 胜 3 负，差值 +0.12 个百分点，95% 配对区间 [−0.46, +0.69]。干净画面下分别为 118 与 119。按原定规则，未证实位置差监督改善回抓。

看完主结果后，增加同状态真实水平中心诊断。额外 864 个特权命令成功 232 次，保留变外观 D 的 127 次成功，另多 105 次。前置合格 725 次中仍有 472 次未同时双指接触。补充作业含失败计 7.44 CPU 核小时，另列在 pulse/label/。不属于模型成绩。

[个人项目归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip) 中的 `pulse/reader.zip` 包含英文论文、中文报告、76 组位移例子、正反配对影片、权重和控制复算程序。另见 `pulse/sensitivity.zip` 复算图像与拟合。清单 SHA-256 为 `a7afcd27b609bbcd5567e588d74bb55b997e0e240c9517888db15646a41be819`。

## 实测抓取区域监督，按高度和水平偏移分开验证（2026-12-15）

用三种来源物体的 345 个干净仿真起点测量抓取区域。两个各 864 起点的独立实验均未通过预设综合标准。改变光照和桌面后，按区域选高度为 123/864，按中心选高度为 118/864，状态选高度为 124/864，固定 550 毫米为 127/864，恰好覆盖三个高度中所有可成功起点。第二组用区域预测水平偏移为 80/864，不偏移为 124/864，2 胜 46 负。把同样偏移加到真实位置，仍从 230 降到 168。固定 Y 负 18 毫米在这批已看结果中为 235/864，属于事后诊断。独立于原版 LIBERO、Plus 和 Cosmos 策略成绩。

[个人项目归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip) 的 `basin/reader.zip` 中有论文、报告、交互浏览器、录像、表格、模型和复算入口。清单 SHA-256 为 `026f1a79c4a0a54b9ffc5c633ae5f0f2a6c96e01317e431b119ece24bc650076`。

## 抓取物体时，监督篮筐位置能否帮助避开筐沿（2026-12-15）

在正常物理的自建回抓任务上，监督篮筐位置后，改变灯光和桌面时成功 490/1,728（28.36%），固定平均筐位为 458/1,728（26.50%），配对多 36 次、少 4 次，净增 1.85 个百分点，95% 区间为 +1.22 至 +2.49。原画面下为 506 对 459。保留物体 X、直接用筐位决定 Y 时，两种画面下逐例成败都与新规则相同。现有证据支持估计篮筐位置能改善这个任务，尚未发现物体 Y 分支的额外控制收益，也未证实对外观变化有专门的鲁棒性增益。独立于 Cosmos 和官方 LIBERO-Plus 评测。

[个人项目归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip) 内的 `bias/reader.zip` 提供论文、报告、互动浏览页、模型、配对影片和复核入口。清单 SHA-256 为 `ea23b86452f9b2242a79fa3e38472c9d77e72338e5eec653f07592bb51be4f15`。

## 监督篮筐位置和方向后，如何选择抓点（2026-12-15）

本轮把物体位置监督扩展到篮筐中心和方向。保留原物体坐标估计、抓取朝向和反馈。2,304 个自定义起点、16 个配对分组、48,384 条控制分支全部通过核验。光照和桌面同时改变时，直接瞄准物体 244 次成功，使用篮筐中心 Y 410 次，再按篮筐方向移动抓点 404 次。预定主比较为方向相对位置增 12 失 18，净差 −0.26 个百分点，95% 区间 [−0.74, +0.17]。反向角度 402 次，最短投影 404 次。方向没有通过两项预设门槛。事后比较位置与直接瞄准物体的差为 +7.20 个百分点 [5.56, 8.94]。这个差同时包含抓点规则的变化。数据含 910 个未通过前置步骤的起点。目标是已在历史诊断中出现、未用于新拟合的六个模拟物体。不能作为 Cosmos、原版 LIBERO 或 LIBERO-Plus 分数。

[个人项目归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip) 内的 `rim/reader.zip` 提供论文、报告、互动浏览页、模型、配对影片和复核入口。清单 SHA-256 为 `d5a165142c9d6406bdb45810bf1900a1771722641d73efaf76a90c5dd3a1d9e2`。

## 位置预测与当前场景的对应关系值多少（2026-12-15）

本轮完成两个配对实验。六任务的自建单项扰动中，物体和目的地监督完成 2,150/2,304，手腕监督完成 1,839/2,304。这里复用原成绩，新增 13,056 次执行来检查机制。两种监督对“把整组预测交给原来的场景”的依赖差为 +4.23 个百分点，按 64 组重采样的 95% 区间为 [2.82, 5.69]。把成对预测取均值后真的执行，两种监督仍差 +7.81 个百分点。额外配对收益在扰动与干净图上的差为 +1.30 [−0.15, 2.78]，不足以归结为特有的抗扰作用。

另一个实验在 864 对新布局上沿 Y 移动篮筐，执行 46,656 次回抓分支。历史视觉读出用本场预测抓起 445/1,728，对调预测为 351，执行中点为 402，固定训练中心为 406。组内差分监督 443，绝对坐标监督 452，未证实差分更好。同一固定抓取规则下，换成仿真真值反而只有 398 次成功。两项结果来自定制仿真，分别计分。早期等长存储、坐标精度和区间错误已单独记录，采用归档的 bind/corrected/ 和已通过复算的阅读包。

[个人项目归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip) 内的 `bind/reader.zip` 提供论文、报告、互动浏览页、模型、配对影片和复核入口。清单 SHA-256 为 `31a61c99aac49344693e138cc7bd87e78832fd8f158efd553f9d9012be58fdc1`。

## 按物体和篮筐相对位置选择抓点（2026-12-15）

本轮独立实验已完成。用三个训练物体的 864 个干净撤手状态实测 12,960 个回抓动作。另在六种见过但未用于本次拟合的物体上，交叉改变篮筐位置和投放指令。3,456 个撤手状态 × 两种画面 × 15 个抓点，共 103,680 次动作。联合光照与桌面改变下，相对位置规则 187/3,456，固定偏移 228/3,456，差 −1.19 个百分点，24 组配对 95% 区间 [−1.48, −0.87]。未通过升级条件。通心粉盒一类贡献了 −43 次，其余五类合计 +2 次。源数据校准后位置误差下降，但成功数降至 173。只有 325 个撤手状态在现有动作菜单内可成功。后两项诊断不能充当新的正式结果。保留旧策略。此项为自定义模拟，无正式基准新增分数。

[个人项目归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip) 中的 `gap/reader.zip` 提供文章、互动图、视频、训练和测试表格、模型及复核入口。清单 SHA-256 为 `8c956db206e65a25a284bdbfae3f768926f3e8d13265bed4219782a76fff9bcb`。

## 物体抓取位置监督与高度选择的独立验证（2026-12-15）

本轮对同一撤手状态实测 15 个水平偏移和两个闭爪高度，使用三个物体的干净图像学习完整成功位置或每个高度的中心。训练与独立验证各有 864 次撤手，合计 79,488 条计分回抓分支。新布局上，干净画面的双指持续抬升为完整标签 30/864、同偏移低位 30、中心标签 20、固定抓点 19。画面同时改变灯光和桌面时分别为 29、27、28、23。干净条件下可成功的 62 次中，选完水平偏移后只剩 32 次有解。事后对所有满足高度与首件保留的已选动作延长 20 步并取消指垫接触限制，完整和中心标签在干净条件下为 38 和 36，画面变化时都是 42。主判据保持不变。未通过方法升级或鲁棒性标准，保留原策略。这项研究使用同物体新布局和定制模拟，没有新增正式基准成绩。

[个人项目归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip) 中的 `arch_height/reader.zip` 保存论文、录像、交互图、权重和独立复算包。清单 SHA-256 为 `6d1e17799876e710194bd393918ef7bee1239d776949547e0752d4bb889ac107`。

## 物体位置监督能否改善搬运和放置（2026-12-15）

用同结构、同数据的三种位置标签比较抬起 H、双指接触 B 和完成搬运放置 T。源侧复用 12,960 个低位抓点，对 412 个通过必要条件的抓点执行闭爪与提前开爪两个分支。不同种子的新布局上实测 25,920 个抓点，完成 894 次后续搬运。干净画面 T 9/864 对 B 6/864，配对差 +0.35 个百分点 [−0.23, +1.04]。联合光照桌面变化下 T 12 对 B 7。主比较和鲁棒性标准未通过。35 个有解的干净起点中 12 个没有同时通过 B 和 T 的抓点。事后同耗时补测 232 条真实动作，平移前和到达后等待时 T 为 10 对 16，B 为 7 对 24。结果对到达时窗敏感。只属定制模拟，没有新增正式评测分数。

[个人归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip) 的 `carry/reader.zip` 保存中英文稿、录像、交互页面、模型与复算包。清单 SHA-256 为 `35f89b94ef7a4a867602860f00463a2dd614d2727eeb052d02249d8280490c68`。

## 物体位置监督中的稳定送达与到达时间（2026-12-15 启动）

从 12,960 个干净训练抓点恢复出 229 个稳定送达，其中 99 个满足严格到达时窗。独立 864 次撤手、两种画面共实测 25,920 个抓点和 780 次后续搬运。只学送达与加入条件时间预测在干净画面均为 20/864，灯光和桌面同时改变时分别为 17/864、16/864。对齐分数截断后，时间权重单独改变 49 次干净选择，其中 46 次没有任何可行抓点。只用抓点位置预测时间的条件 Brier 误差为 0.06660，加入场景信息后为 0.04011。未达到控制收益标准。全部候选中仅 40 个干净起点和 39 个外观改变起点可送达。仅为定制模拟，不计入 LIBERO-Plus 成绩。

[个人归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip) 的 `clock_split/reader.zip` 保存中英文稿、交互页面、模型与复算包。清单 SHA-256 为 `dc69011b3fb77f00111361a9f95bf7459909edb513a125d5cb05b3095de543e3`。

## 物体位置监督与二维抓点的覆盖率（2026-12-16）

两个模型都评估 15 个候选抓点。在独立的 864 个撤手起点，把单列换成三列，逐抓点预测稳定送达的成功数从 28 增至 118，光照和材质同时改变时从 25 增至 104。加入物体横向位置监督，改为用三列概率混合固定送达率后，仅成功 92 和 90 次。事后对全部可能的列概率求解发现，15 个抓点中只有 3 个能被该规则选中。即使每次在这 3 个里选对，最多也只能成功 108 和 109 次。这个限制只针对已经拟合的打分表。二维候选布局的收益明确，位置监督本身没有显示额外收益。结果来自使用 LIBERO 资产、脚本准备场景的受控抓取与送达实验，独立于正式策略评测。

[个人归档](/path/to/Conv_AI/alignment/research_week_20261204/endpoint_split_20261215.zip) 的 `plane/reader.zip` 保存中英文稿、交互页面、模型与复算包。清单 SHA-256 为 `07007c4aa9da453c050fa108faf079c788b2960fb4e879d9251ac15615fac577`。

## 最近列辅助监督的干净训练集分折筛查（2026-12-16）

保留 15 个直接动作分数，把最近列监督加入秩三共享表示。只对干净训练源做 12 折整组留出，显式位置监督成功 121/864，同结构无位置监督 120/864，直接预测 114/864，64 次组内重排均值 121.72/864。真实监督相对同结构对照改变 141 次选择，新增 4 次送达、损失 3 次。未通过事先固定的重排对照判据，停止此设置。折间训练集重叠，不与独立评测合并。

[附页核查](/path/to/reports/plane_aux_20261216/findings.md) · [英文稿和附页](/path/to/reports/plane_aux_20261216/paper_with_addendum.pdf)。个人归档 plane_aux/ 的清单 SHA-256 为 `bf58af17fbb5d47b5ca8d852d87944ccd81fe225fb5876265077223b28139a5a`。

## 物体位置监督与稀疏抓取结果（2026-12-16）

独立评测 1,728 次撤手、两种外观，共实测 51,840 个动作。每个训练起点仅显示一次尝试时，位置加残差修正 G 对组内重排 R 在干净画面和改变外观下均有小幅增益，但对直接训练 O 分别为 +0.41、−0.31 个百分点，未通过预定主判据。只蒸馏预估值的次要对照 Q 为 14.30%、14.28%，超过重排位置与直接训练。结果是固定训练源上 48 套随机采样记录的均值。另用独立抽样和物理偏移验证 Q。限于定制抓取和送达实验。

[中文报告](/path/to/reports/sparse_xy_20261216/findings.md) · [英文研究稿](/path/to/reports/sparse_xy_20261216/paper.pdf) · [逐例查看](/path/to/reports/sparse_xy_20261216/explore.html)。个人归档 sparse_xy/ 清单 SHA-256 为 `e4bc676b925611ec7a56935b32faaed0ccba4ff7faf90080ccf4b59410e38975`。

## 物体位置监督的独立布局验证（2026-12-16）

在每个训练起点只显示一次尝试时，物体位置监督改善了新布局的抓取和送达。只蒸馏位置预估的 Q 在标准和改变外观下分别达到 14.83% 和 14.11%，比组内重排位置高 1.90 和 1.56 个百分点，比直接学习已观察结果高 2.86 和 2.25 个百分点。对重排、视觉估计和直接训练的六个预定区间下限全部高于零。约四分之三的重排差异来自 ketchup，三项外观交互区间均含零。第一轮带修正的主检验仍然失败。两轮复用同一训练源，采用不同的抽样与测试起点。结果仅适用于使用 LIBERO 资产的受控模拟，不能当作原生策略或正式 LIBERO-Plus 分数。

[中文报告](/path/to/reports/confirm_xy_20261216/findings.md) · [英文研究稿](/path/to/reports/confirm_xy_20261216/paper.pdf) · [逐例查看](/path/to/reports/confirm_xy_20261216/explore.html)。个人归档 confirm_xy/ 清单 SHA-256 为 `5e5124518d31b0287cb6c21dd6a63a15ccf4dad439b258140ff629f57106ca49`。

## 每个训练起点只采一个抓点的跨物体实验（2026-12-16）

已完成 8 份独立训练日志，每份 864 个起点、每个起点只执行一次随机抓取。24 个新形状、1,728 个起点上，Q 稳定送达 14.41%，重排位置的 QR 为 13.58%。预设主差值 +0.8319 个百分点，95% 区间 [−0.0036, +1.7506]。主检验与实用标准均未通过。事后精确枚举下限 +0.0036，保留原判定。同一教师的组均值对照 C 为 13.37%，Q 相对 C 的 +1.038 个百分点中，腕部增量项 +1.027，位姿与指令 +0.011。属于辅助分析。共 86,400 条测试动作分支，含另两个描述性面板。自定义模拟任务，没有新增原生 Cosmos 或 LIBERO-Plus 正式评测。

[中文报告](/path/to/reports/one_grasp_20261216/findings.md) · [英文研究稿](/path/to/reports/one_grasp_20261216/paper.pdf) · [逐例查看](/path/to/reports/one_grasp_20261216/explore.html)。个人归档 one_grasp/ 清单 SHA-256 为 `344d6366a119a47ecd30610971970d0a10c5a49036cd7f706ef61122f547262b`。

## 位置监督同组对照与独立复验（2026-12-16）

16 份互不重叠的训练日志共 13,824 次单点试抓。24 个新物体，1,728 个起点，标准及光照与桌面同时改变两种外观，51,840 条测试动作分支。保留教师逐场景预测的 Q 为 13.773%，同教师组均值 C 为 12.909%。主比较 +0.864 个百分点，配对 95% 区间 [+0.074, +1.658]。打乱位置后重新拟合教师的 QR 为 13.775%，只比 Q 多一次成功。四项实用比较联合标准未通过。组内回归 W 为 13.386%，相对 Q 的区间包含零。当前证据支持保留固定教师逐场景预测，未证明测量精确坐标有额外收益。数值复算通过。只涉及一个脚本控制器中的抓点决策，不能外推为完整策略、正式基准或普遍 OOD 提升。

[中文报告](/path/to/reports/xy_rep_20261216/findings.md) · [英文研究稿](/path/to/reports/xy_rep_20261216/paper.pdf) · [逐例查看](/path/to/reports/xy_rep_20261216/explore.html)。个人归档 xy_rep/ 清单 SHA-256 为 `9391ea61f1ee3594d2bdf3020727ed1e554b0a8e203c87b6401697801efc67fa`。

## 教师拟合与监督目标中的位置配对（2026-12-16）

24 份独立训练日志共 20,736 次单点试抓。24 个新物体、1,728 个起点、两种外观共 51,840 条测试动作分支。全程保持位置配对的 TT 稳定送达率 16.869%，两阶段都打乱的 SS 为 16.881%。主比较 −0.011 个百分点，配对 95% 区间 [−1.211, +1.124]。固定教师后正确分配监督目标的平均贡献为 +0.578 个百分点，调整后区间 [+0.325, +0.896]。TT 相对既有视觉位置估计仅 +0.036 个百分点。没有证据支持为这条路线扩大精确坐标的采集。数值复算、正反向配对录像均通过。仅适用于脚本控制器中的一次抓点决策，未新增原生策略评测。

[中文报告](/path/to/reports/id_xy_20261216/findings.md) · [英文研究稿](/path/to/reports/id_xy_20261216/paper.pdf) · [逐例查看](/path/to/reports/id_xy_20261216/explore.html)。个人归档 id_xy/ 清单 SHA-256 为 `f25868beebe271fa6a8e6be5fba53d98ff71b2f63c1654680752c952e8401fe9`。

## 视觉监督、动作频率与逐场景选择（2026-12-16）

新的 24 份训练日志有 20,736 次单点试抓。24 个未见物体、1,728 个起点、两种外观和 15 个候选动作得到 51,840 条模拟分支。视觉位置蒸馏 V 稳定送达 17,209/82,944（20.75%），观察结果直接回归 O 为 15,506/82,944（18.69%）。差值 +2.053 个百分点，配对 95% 区间 [+0.797, +3.378]。V 超过四个预定对照，最小差异为相对组均值 M 的 +0.357 个百分点。直接执行教师 D 为 21.45%，未确认优于 V。事后按投放偏移拆分得到 +4.97 和 −0.86 个百分点。冻结权重后交换投放方向对应的位姿历史，V 降到 1.73%，只交换腕部图像为 20.16%，共用视觉网格始终保留。只支持在该模拟抓点任务中的条件性收益，不能推断精确位置标注意义或通用 OOD 提升。

[中文报告](/path/to/reports/vis_xy_20261216/findings.md) · [英文研究稿](/path/to/reports/vis_xy_20261216/paper.pdf) · [逐例查看](/path/to/reports/vis_xy_20261216/explore.html)。个人归档 vis_xy/ 清单 SHA-256 为 `5ff3a621b693f9ec45ce77ac4a07fa648088850bbaa64413cc2824adc112bb66`。

## 固定机器人历史后的物体平移与抓点响应（2026-12-16）

在两种 LIBERO 改编布局上固定撤手历史，完成 670 组物体平移配对、40,200 条物理分支和独立复算。移动 39 mm 后，视觉蒸馏策略 V 的抓点平均只移动 2.28 mm。它比已试动作对照 O 高 0.88 个百分点，但使用当前图片指令相对对侧图片指令为 −0.41 个百分点，95% 区间 [−1.62, +0.62]。现有腕部特征可跨形状读出左右位置，单图准确率 92.46%。原网格只有 225/1,340 个起点存在成功动作。未确认当前图片的响应带来交付净收益，结果限于固定控制器和受控平移。

[中文报告](/path/to/reports/unpair_20261216/findings.md) · [英文研究稿](/path/to/reports/unpair_20261216/paper.pdf) · [逐例查看](/path/to/reports/unpair_20261216/explore.html)。个人归档 unpair/ 清单 SHA-256 为 `4b13d748df0a3c83a77ad2116ca8259176a888f0692cba2607c567d571e89a1c`。

## 成对位置监督、候选覆盖率与抓点偏移（2026-12-16）

完成单图与配对位置监督的物理对照和全新正常投放复核，共 161,140 条有效物理分支。配对损失相对独立调参的单图监督没有额外交付收益。定位器更准时，旧横向偏移反而使指令偏离目标。在后续 48 个独立物体、838 个合格起点中，单图定位加横向居中交付率 29.04%，比旧策略高 4.64 个百分点 [2.54, 6.87]，比同结构姿态与任务横坐标对照高 2.23 个百分点 [0.56, 3.91]。该视觉增益集中于布局 7，限于改编的二次抓取场景。

[中文报告](/path/to/reports/pairfit_20261216/findings.md) · [英文研究稿](/path/to/reports/pairfit_20261216/paper.pdf) · [逐例查看](/path/to/reports/pairfit_20261216/explore.html)。个人归档 pairfit/ 清单 SHA-256 为 `6b386903333d159234369a501810887c2d2e449364b7124469ffd96a2a6d2e0f`。

## 物体位置监督和动作修正的跨任务验证（2026-12-16）

在六个已知的 LIBERO-10 双搬运任务上完成 8,064 条计分轨迹。四项预先选定任务的自建组合扰动中，直接物体和目的地监督成功 333/384，手腕监督 245/384，净提高 22.92 个百分点。主要假设未获支持，旧修正在两种预测器上的收益之差为 +0.78 个百分点，95% 区间 [−4.17, +5.47]。几何扣除和重新拟合都没有在四项主任务上超过直接物体监督。限于已知任务的分阶段控制器，与 Cosmos 及正式 Plus 成绩分开。

[中文报告](/path/to/reports/eventcal_20261216/findings.md) · [英文研究稿](/path/to/reports/eventcal_20261216/paper.pdf) · [逐例查看](/path/to/reports/eventcal_20261216/explore.html)。个人归档 eventcal/ 清单 SHA-256 为 `74211daae14b08c7ca12301b8ae36d560d59516f2c38d82921da0b6d39ffaa76`。

## 放置位置监督与等量偏移对照（2026-12-16） · destination_exchange_20261216

在六项已知的 LIBERO-10 双搬运任务上，冻结 DINOv2 和已有分阶段控制器，按 32 组、384 个新物理起点执行 3,584 条主实验。自建组合扰动下，使用本场景放置预测成功 327/384，训练均值 295/384，组内互换 283/384，手腕回归 263/384。对均值与互换的配对优势分别为 8.33 和 11.46 个百分点。相比互换多出的 44 个成功中有 41 个来自任务 0 和 1。四个共享接收区域的任务上，平均两个预测位移使几何误差变小，但没有改变任何扰动试验的成败，均为 214/256。事后在同一批起点执行 1,536 条首放置正负 15 毫米试验，任务 0 和 1 相对其余四项的平均成功率下降差为 +13.28 个百分点，95% 区间 [8.20, 18.17]。后者单列，不是独立复现。尚无跨任务未知场景、真实机器人或 Cosmos 原策略证据。无模型续训，未使用共享项目空间。

[简明报告](/path/to/reports/role_split_20261216/next/findings.md) · [等量偏移](/path/to/reports/role_split_20261216/next/extra/findings.md) · [英文稿](/path/to/reports/role_split_20261216/next/paper_with_probe.pdf) · [逐例浏览](/path/to/reports/role_split_20261216/next/explore.html) · [证据包](/path/to/reports/role_split_20261216/evidence.zip)

## 放置位置监督的标签分配 · destination_label_budget_20261216

六项已知 LIBERO-10 任务，独立分阶段控制器。完成 480 条干净校准和 3,072 条配对测试，另排除 126 条重放核验。完整放置标签相对手腕监督，干净从 175/192 提至 183/192，组合扰动从 135/192 提至 162/192。五个限定预算下，按敏感度分配比平均分配高 0.52 个百分点 [−1.04, 2.19]，比按失败分配低 0.10 个百分点 [−1.46, 1.25]。未通过预先指定的双重对照。保留完整标签读出，不采用此分配规则。自建扰动，与正式 Plus 和 Cosmos 配对实验分开。

[中文报告](/path/to/reports/sensitivity_20261216/next/findings.md) · [英文研究稿](/path/to/reports/sensitivity_20261216/next/study.pdf) · [逐例浏览器](/path/to/reports/sensitivity_20261216/next/explore.html) · [可复算证据](/path/to/reports/sensitivity_20261216/evidence.zip)
