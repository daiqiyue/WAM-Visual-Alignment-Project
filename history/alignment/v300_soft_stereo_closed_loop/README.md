# 完整双视角热图和错位伙伴闭环对照

在相同的原始 clean 拟合和原生 10k 权重上，完整热图在 142/142 个独立 clean 动作窗口区分正确与错位的伙伴，单峰只在 11/142 区分。完整热图全段和前四步 MAE 相对原生增加 0.46% 和 0.39%，两个配对区间跨零。该变化证明动作读取路径对伙伴有响应，闭环用于测量任务收益。

已经实际提交两臂，区别只在外部相机视觉证据是否错位。两者都使用完整热图、同样的有界腕部注意力、同一原生模型、同批评测与随机数。CPU `7229995` 调度正确 `7230014` 和错位 `7230015` 两个 clean 分片。正确组达到 19/20 后，两组均执行同一 120 条公开开发 Plus，最终配对报告正确与错位及原生参照。正式留出未启用。没有新增策略优化或 Plus 拟合。新闭环先写个人目录，未追加共享空间。[动作验收](../v296_soft_stereo_action/verified.json) · [实际锁](development/registry.json) · [当前作业](development/dispatch.json)

两组独立 clean 验收均得到 20/20。12 个 Plus 分片 `7230310`–`7230321` 已实际提交，在已通过渲染检查的资源节点按 Slurm 余量执行。[正确 clean](development/soft_joint/verified_shard0.json) · [错位 clean](development/soft_misplaced/verified_shard0.json) · [实际调度](development/dispatch.json)

正确组第一个 20 案 Plus 分片已独立验收，成功 15 条。同案单峰成功 16 条，同案原生成功 18 条。错位组尚无同批有效结果，完整对照仍待其余分片。[同案首分片](development/soft_joint_verified_first_plus.json)

首个完全同案例 Plus 分片已逐案配对。正确完整热图 15/20，错位热图 17/20，同 checkpoint 原生 18/20。正确相对错位 0 个败转胜、2 个胜转败。光照为 7／8／8 个，背景为 6／7／8 个，传感器为 2／2／2 个。三臂 clean 同为 20/20。其余分片待终态，当前非全量结论。[同案例子集](development/verified_same_cases_040.json)

已独立验收同一批 100 个 Plus 的三组结果为正确 53、错位 56、原生 60。正确相对错位 0 个改善、3 个退化。最后一个正确组分片已分配，保留固定 20 案。[100 案子集](development/verified_same_cases_120.json)

固定两臂共 280 个开发试验已全部通过独立验收，控制器 `7229995` 正常完成。三组 clean 均为 20/20。Plus 正确配对 65/120、错位 67/120、同权重原生 72/120。正确对错位为 1 改善、3 退化，差 −1.67 pp，按任务配对区间 [−5.0,+1.67] pp。正确对原生 −5.83 pp，3 改善、10 退化。对齐画面中的匹配位置没有在这个固定开发集产生可验证净收益。[完整两条件与原生配对](development/paired_correct_vs_misplaced.json)
