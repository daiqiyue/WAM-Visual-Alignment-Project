# 双指触点对齐的 15k 配对闭环试验

采用同一 v184 10k 权重和优化器，继续各 5,000 次真实更新。对照和候选的动作样本、视频损失、学习率、原生动作头和随机种子相同。候选每四次更新追加一次固定双指热图监督。普通训练覆盖 308 条原始 clean LIBERO-10 示范。监督来自原始动作重放，数据划分和读取位置沿用 v215。先独立核实 v215 的两臂，再实际复现 768 步和起点全部记录。两臂的最低资格都包含固定的 142 个独立动作窗、27 条独立触点示范和完整状态恢复。

只发布两份预定 15k 的完整权重与优化器，固定计分 20 个 clean 和 120 个暴露 Plus 开发案例。两个 15k 策略均运行实际控制进程，第三个审计任务对相同物理初态做配对，并复用其共同起点 v184 的真实历史 rollout 作第三个对照。模型推理保留原生 784 token 以及原重规划和动作采样。触点教师和掩码仅用于训练。

原生对照提前调度 `7216414` 等原生训练数组元素 `7213078_0` 完成，即可使用原评测入口及结果目录。它核对该 Slurm 元素、完整训练回执、权重和计划。原调度 `7213102` 的现有依赖保留，并排在提前调度退出之后。同一目录用评测锁和分片验收记录避免重复执行。原候选、配对任务、评测模型、固定清单和科学合同保留。[实际依赖回执](production/early_native_dispatch.json)

原生 15k 与 optimizer 恢复完成。提前 GPU `7216665` 在首个动作之前因内部 `claim` 名称正则拒绝含数字的策略标签退出。恢复流程只在调用内部评测锁时映射两个安全名称，保存的实际策略标签不变。原错误日志与调度状态独立归档，冻结评测计划原样复用。原生恢复 `7216783` 已运行；双指 `7216784` 等本臂训练完成后用同一修正。原控制器待对应恢复退出再验证已完成分片。[恢复调度](production/claim_recovery_submission.json) · [原错误与零动作凭证](development/matched_native/claim_pre_action_recovery.json)

旧预算投影继续包含部分历史预留。新准入以全团队目录去重已分配磁盘块、两条已知继续写入的旧分支剩余上限以及本两臂的储存上限为准，检查本项目队列中的所有活跃作业。两个旧分支的空间仍全额保留。测算快照只供预检，训练准入、权重保存及评测前都会重新测量。[预算预检](live_writer_reconciliation_preview.json)

第一次正式准入尝试因 Slurm 每用户 50 个提交条目上限被拒，名额释放后已成功提交 CPU 依赖 `7211332`，等待 v215 独立审核 `7210886`。正式 GPU、checkpoint 和计分尚未产生。[实际准入调度](planned_admission_job.txt)

第一次 v215 审核因数组节点字段误读退出，挂在它上的准入被取消。CPU `7211705` 已用 Slurm 的实际数组元素和 batch 记录恢复同一证据。v216 准入 `7211714` 使用恢复结果通过源和容量核验，实占 397.341 GB、含全部已登记写入的预计量 398.070 GB，小于 400 GB。完整计划已锁，控制器仍在等账户提交名额。长训 GPU 在自身启动后按明确的数组元素查询节点并校验本地节点字段。[恢复验收](../v215_contact_policy/array_node_recovery_7211705.json) · [正式容量结果](production/capacity_at_admission.json) · [当前提交等候](production/scheduler_wait.json)

2026-11-21 00:20 ET，确认 `7211714` 一直没有提交任何子作业后停止这一个空等的调度程序。冻结计划和原准入记录均保留。后续从个人工作区运行 `queue_after_admission`，先重新核对源文件哈希及实际容量，再依次保存原两元素训练数组、两个评测控制器和最终配对审核的 Slurm 编号。重新实测 397.346 GB，含全部预留 398.070 GB。等候只受 Slurm 提交条目额度约束。[交接结果](production/queue_handoff.json) · [容量复核](production/capacity_after_queue_handoff.json)

00:29 ET，现有 `coc-ice` CPU 作业 `7212403` 已实际运行同一交接入口。它只是调度桥，训练数组仍用冻结的 COE H100 作业脚本、数据、步数和评测清单。[CPU 作业记录](coc_queue_job.txt)

```bash
PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts" \
  CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  phase1/envs/models/bin/python -B -u -m v216_contact_direct.queue_after_admission
```
