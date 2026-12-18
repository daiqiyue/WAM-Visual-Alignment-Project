# 更大独立 Long 面板已锁定

CPU 7598828 已锁定 **320 个官方开局**。10 项任务分别覆盖 clean 和七种 Long 扰动，每项任务与类别各四例。共有 80 个不同的原始物理初态，40 个来自 clean 配对锚点，40 个来自独立布局变体。与前两批已评分面板及相机待评分面板的原始初态和案例 ID 均已核对无重合。54 个案例沿用历史资料里曾登记的官方环境名称，其中包括未进入过复位的旧布局备选。[冻结案例与共同权重](broad_confirmation_candidates.json) · [曝光依据](broad_confirmation_exposure.json)

首次 CPU 7598635 因保守扫描只留出两个任务 7 布局而停止，当时未写入案例清单。对照旧资格作业实际复位、部分回执和日志，找回四个仅在旧候选清单中出现的任务 7 布局。保留原四例设计、资产排序和旧日志。选样过程没有读取成功率决定案例，也没有生成策略评分。[协议](broad_confirmation_protocol.md) · [原失败日志](broad-reserve-7598635.log) · [实际恢复](broad_confirmation_reservation_recovery_job.tsv)

CPU 7598911 已按官方压缩包校验并归档缺失的 72 个资产，共 6,079,169 字节。归档后共享空间实占 399,245,657,088 字节。全部 **320 个开局均通过两次精确物理复位**，五个 CPU 分片正常完成。[正式复位验收](broad_headless_CPU_7598911/verified.json) · [共享归档核验](broad_headless_CPU_7598911/scene_assets/shared_receipt.json) · [复位验收作业](broad_headless_job.tsv)

GPU 7599032 已在 COE 获配 H100，实际启动于本地时间 18:38:09。每种类别一个开局的 16 条配对预跑轨迹纳入总计 640 条。预跑通过复位和动作完整性检查后，CPU 7599033 自动提交余下八个分片和结果汇总。闭环使用冻结的原生 v184 权重和原图像路由。当前整个新面板的成功率仍待实际闭环。[闭环协议](broad_closed_loop_protocol.md) · [GPU 预跑](broad_closed_loop_jobs.tsv) · [后续派发作业](broad_closed_loop_dispatch_job.tsv)

预跑 7599032 已正常完成，8 个开局、16 条轨迹均有回执，基础设施错误为零。实际执行锁的 SHA-256 为 `2f916921913a146c2425b88302e85aa60bce8e7dca353565e96c8dbb74a216f7`，独立核对了所有 320 个开局在九片中各出现一次。派发 CPU 7599033 已提交 7599915–7599922，每片 39 个开局。完整汇总 7599923 依赖八片全部通过。继续沿用锁定配置和成功定义。[预跑完成回执](broad_closed_loop_runs/GPU_7599032/completed.json) · [正式分片列表](broad_closed_loop_jobs.tsv) · [汇总作业](broad_closed_loop_report_job.tsv)

八个正式分片已全部在 H100 上运行。19:11 核见 227/640 份有效回执，尚未发现基础设施错误文件。成功率将在锁定的完整 640 条轨迹到齐后计算。

全部正式分片均正常完成。独立复算核验了完整 640 份回执、320 个配对开局、checkpoint 和物理复位。七类 OOD 从 170/280（60.7%）升至 209/280（74.6%），转胜 61 个、转败 22 个，净增 13.9 个百分点，十任务聚类的描述性区间为 +6.4 至 +21.1。Clean 两组均为 38/40（95.0%）。六类视觉和物理扰动从 131/240 升至 170/240，提升 16.25 个百分点。路由距 clean 的差距为七类 20.4 个百分点、六类 24.2 个百分点。在保持 95% clean 时，七类距 clean 不超过十个百分点的目标尚未达成。[640 条独立复算](../paper_evidence/broad_independent_receipts.json)

事后上界只用于定位下一步。按每案成败选两条已执行路径中的最佳路径，最多为 231/280。即使把三个原来走原生失败且有已知任务指令的未执行检索路径全部算成功，也只有 234/280（83.6%），距离 85% 仍缺四条。两条已执行路径都失败的 49 个 OOD 开局中，视角占 17 个，背景占 12 个，机器人初态占 10 个。这个计算假定保留现有动作路径和 95% clean，支持优先改善控制路径，而非继续只改选择阈值。[逐案上界](../paper_evidence/broad_route_headroom.json)

正式汇总 7599923 和论文图 7600570 均已正常完成。原始回执独立复算、正式统计和图表表格一致。共享归档按 SHA-256 校验，归档后实占 399,259,435,520 字节。[分类表](../paper_evidence/broad_panel_evidence/findings.md) · [英文图 PDF](../paper_evidence/broad_panel_evidence/official_long_320.pdf) · [共享归档校验](broad_closed_loop_results/shared_receipt.json)
