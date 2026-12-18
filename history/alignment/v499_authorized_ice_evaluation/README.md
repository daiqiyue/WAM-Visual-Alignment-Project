# 兼容通用 ICE 分区的冻结评测入口

原 `7254268` 获得 `ece / ice-gpu / coc-ice` 的一张同型号 H100，完成 C0 模型资料暂存后，于原通用 `allocation()` 的固定分区断言退出。没有进入策略、创建分片状态目录或产生可评分回合。已保存原日志与原来六个分片的作业回执。其余使用同一备用分区的本轮 GPU 作业为避免重现已知错误，均在尚未运行时暂挂。无关作业和旧训练挂起状态保持原样。

新入口在本进程内按实际 Slurm 分配来检查账户、分区和 QOS 的组合、运行状态与实际一节点一张 H100。接受账户正式许可的 `coe-gpu / coe-ice` 和 `ice-gpu / coc-ice`。原检查源码、实验计划哈希、checkpoint、初始化、渲染、种子、阈值及案例均保持原样。基础的资源单元测试、四条运行路由检查，以及部分提交后的幂等恢复测试均在 CPU 完成。GPU 证据以实际分片为准。

| 作业 | 状态与用途 |
| --- | --- |
| `7254268` | 旧分区断言退出，无有效计分 |
| `7254770` | 原 Plus 分片 1 的 20 例全部完成，18 例成功，与原生逐案一致 |
| `7254808` | 独立审核通过，预先登记的替代分片已解除上游依赖 |
| `7254921`–`7254934` | 10 个 GPU 分片与 4 项验收均已接受，依赖试跑、恢复审核或各自分片 |

恢复分片已提前登记。逐一读取真实 Slurm 记录核对了 15 个新旧映射，其中 10 个下游 H100 作业必须等待 `7254808` 完成。恢复审核核对试跑的终态、20 条有效案例和原计划身份后，才关闭对应的未执行旧作业。已有有效例子不会重跑。两个切换方法仍先各自完成独立 clean 审核再派发 Plus。暂挂作业仅是本轮 v490、v494、v495、v497 的 GPU 分片。当前没有新增策略训练、计分成功率或正式留出访问。[原错误日志](../v490_closed_stall_noise/gpu-7254268.log) · [新作业](recovery_submission.tsv) · [逐笔恢复回执](replacement_jobs.tsv)

## H100 allocation update

Slurm opened one `coe-ice` submission slot on Nov 23. The pending pilot was moved to the already qualified node `compute-node` and kept job ID `7254770` and its evaluation lock. It started on `coe-gpu/coe-ice` at 12:27:13 EST and printed the authenticated H100 preflight receipt. An independent prefix check verified the first seven completed Plus cases against their locked starting states, checkpoint, seeds and executed action arrays. All seven succeeded and had no intervention, matching the native archive exactly. `7254808` still depends on that same job's successful completion and audits all 20 cases before the downstream chain proceeds. [Reassignment](pilot_reassignment.tsv) · [Running job log](../v490_closed_stall_noise/gpu-7254770.log) · [Shard status](../v490_closed_stall_noise/GPU_7254770/status.json)

The recovery check now reads the status and exceptions from each completed trial's metadata. The top-level GPU summary keeps only the case ID, step count and Boolean outcome. The corrected check requires the exact locked case order, matches the per-case metadata and checkpoint, verifies the start artifacts, and checks for expected termination and actual output files. The existing 20-case clean shard passed the check. The live incomplete Plus shard and a temporary copy padded with repeated completed cases were rejected. The pending recovery job reads this code at execution time. [Recovery validation](recover.py)

Both jobs completed with exit code `0:0`. The independent full-pilot readback matched all 20 executed action arrays with the native hashes. No intervention triggered in this shard. All ten downstream H100 jobs are now eligible, subject to scheduler priority. [Full pilot pairing](pilot_paired_readback.json) · [Actual recovery receipt](recovery-7254808.log)

The 47-case prefix was independently checked across the three shards with output. Outcomes matched the native archive in all 47 trials. One intervention changed commanded actions and preserved a failure. The checkpoint, canonical starts, exact trigger decisions, planning seeds and executed arrays passed the prefix audit. Readback on a different CPU environment found two last-bit differences in the displacement calculation, at most `3.47e-18 m`. The original stored distances and triggers are preserved. The all-shard audit now uses the same locked evaluator and permits at most four representable steps of roundoff in the recomputed displacement only, with all discrete criteria and action evidence still checked exactly. Job `7255891` supersedes the unstarted audit `7254926`. [Verified prefix](stall_progress_20261123T180722Z.json) · [Portable audit receipt of submission](stall_audit_replacement.tsv)

