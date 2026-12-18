# Scaling the matched wrist-action correspondence run

The fixed 10k endpoint improved the matched development subset from 62/120 to 69/120 while holding clean at 20/20. Its largest net difference was on sensor noise. The background-texture results remained 12/40 in both arms. The descriptive task interval for all Plus cases reaches zero. These are observed development outcomes and support further testing of the existing objective. [Completed pair check](../v129_motion_correspondence/development/verified_paired_10k_clean20_plus120.json)

The next comparison is a fixed cumulative 20k endpoint. It continues the verified v129 10k weights and AdamW state using the same unmodified clean training corpus, sampler, pairing rule and action/video objectives. The pure native 20k comparator has already been evaluated on the same fixed development cases. The CPU 7197508 prepares the 10,000 subsequent training windows with the original correspondence miner, retrieves neighbours within the episode split and checks the 141 original validation triplets for exact agreement. No new Plus pixels or actions enter training. No 20k policy updates have been submitted at this point. [Actual CPU submission](submission.json)

CPU 7197508 completed successfully in 22 seconds. It found 9,744 supervised windows across all 308 training episodes and ten tasks, preserved 256 unmatched windows for the original objectives, and reproduced all 141 validation triplets exactly. The actual historical native comparator has deployed metadata documenting checkpoint step 20,000. [Clean training and validation manifest](continued_correspondences.json)

The training and rollout paths are now wired. CPU 7197587 independently accepted all existing native 20k controls against the fixed manifest, including their executed actions, original checkpoint identity, renderer inputs and seed reset. Counts are 20/20 clean and 68/120 Plus. CPU 7197588 performs live shared-capacity admission, retaining the active v143 budget and counting all existing asset bytes. It can retire the original v129's fixed supplemental reservation only after the 10k training, controller and all 14 evaluation shards are confirmed terminal. The new training job continues exactly the old optimizer, seeds and loss from cumulative 10k, replays the frozen 141-window validation before updates, then saves independent 15k and 20k recovery points. CPU 7197612 runs the fixed candidate development cases after the accepted 20k endpoint and compares it against both the matched original 20k policy and its own earlier 10k endpoint. [Control evidence](native_control_verified.json) · [Training entry](start_chain.json) · [Evaluation entry](development_submission.json)

Admission 7197588 completed successfully in 112 seconds at 399,352,887,040 bytes including committed project space. The 1,100,000,000-byte supplemental reservation from the terminal v129 experiment was retired in the budget calculation. Its existing files stay included in disk usage. H100 7197621 is running model staging. Evaluation CPU 7197612 is live and waits for actual verified completion. [Slurm training receipt](training/submission.json) · [Approved storage calculation](training/capacity.json)

The new evaluation controller passed a read-only integration check against actual archived rollouts. The scoped runner restored its original settings after use and verified all 140 exact-start joins between the native 20k and earlier aligned 10k policies, reproducing 68/120 and 69/120. No new outcome is included in that check.

H100 7197621 restored the 10k optimizer and RNG and exactly reproduced the whole original 141-window validation record. The first retained continuation update is present. Its auxiliary gradient reached current and future wrist tokens and video LoRA, with zero direct external-token gradient and detached partner features. [Restoration proof](training/GPU_7197621/initial_restore.json)

## 20k 保存中断与精确恢复

H100 `7197621` 已执行至累计 20,000 并保存全部 10,000 次本段更新及终点 141 窗验证，但旧存储核算在保存前为 400,022,481,152 B，断言退出。真实 20k checkpoint 未产生，既有控制器正常停止，无新增计分。已用 CPU 解包并严格核对原 15k 文件的原始计划、步数、完整非零 AdamW 和覆盖，文件为 90,907,620 B。旧 20k 路径没有 checkpoint 可用。

恢复准入 CPU `7203205` 已提交。新流程只撤销已结束 v119 两个分支未用的 567,867,136 B 评测预留，实际文件和占用均保留。若完整复扫通过，则仅从已有 15k 重播最后 5,000 次更新，逐条匹配旧日志的采样、动作／视频／对齐损失，141 窗 20k 验证也必须精确复现。使用旧 20k 协议且须通过实际保存恢复后才启动直接 140 案。没有从 10k 重做原 5,000 个已保存的更新。[恢复入口](recovery_20261120/scheduler_submission.json) · [保留的失败日志](train-7197621.log)

CPU `7203205` 完成锁内实测，含在途预留共 399,506,352,448 B，低于 400 GB。H100 重播 `7203284` 已运行，直接闭环 `7203285` 等其正常完成。中断前 141 窗动作 MAE 从 15k 的 0.02570 降到 20k 的 0.02420，仍高于起点 10k 的 0.01495。20k 真实闭环仍待测试。[实际容量](recovery_20261120/capacity_at_recovery.json) · [训练回执](recovery_20261120/submission.json) · [评测依赖](recovery_20261120/eval_submission.json)

H100 `7203284` 正常完成，独立核对 20k 权重与完整 optimizer/RNG 恢复。原首片 `7206363` 在执行首个策略动作前被只接受字母和下划线的租约校验拦截。恢复仅将内部占用注册名改成全字母形式，保留模型名、权重、固定案例、运行种子和协议。CPU `7206580` 校验原失败未生成计分结果，归档旧调度并提交 `7206616`。后者已进入原 clean 案例计分，尚无完整分片成绩。[端点核验](training/GPU_7203284/endpoint_independent_readback.json) · [原错误及调度恢复](development/claim_key_recovery.json)

`7206616` 已正常结束并独立验收。对齐 20k、原生 20k 和对齐 10k 在相同物理状态及种子配对的 clean 上均为 **20/20**。20k 的第一个 Plus 分片 `7206779` 已运行。本轮新增 20 条已验收 clean，Plus 尚待验收。[双对照结果](development/verified_scaling_prefix_clean20_plus0.json)

`7206779` 正常结束，首 20 个固定 Plus 三向复算分别为对齐 20k **16/20**、同预算原生 **16/20**、该方法 10k **17/20**。两组原生预算匹配的差异都出现在背景纹理，一胜一退。相对同方法 10k，20k 在一个背景案例退化。下一分片 `7207047` 已提交。[首 20 个 Plus](development/verified_scaling_prefix_clean20_plus20.json)
# 20k 实际恢复验收

H100 `7203284` 从保留的 15k 端点真实重放后 5,000 步并恢复 20k。独立逐条验证两份 10,000 行更新总记录除耗时均相同，原 15k 权重保留，20k 文件哈希与完整恢复均通过。141 个持出窗的 20k 动作 MAE 为 0.02420。固定真实评测从 CPU `7203285` 接续，尚无 20k 策略分数。[真实读取](training/GPU_7203284/endpoint_independent_readback.json)

恢复 CPU 已审定 20k 终点并提交直接 clean `7206363`。旧失败评测及恢复前回执保留。[直接评测计划](development/plan.json)

