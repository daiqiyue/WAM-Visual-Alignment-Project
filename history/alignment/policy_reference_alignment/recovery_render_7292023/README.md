# 零策略基础设施恢复记录

本文件记录基础设施故障与恢复，不是新方法或策略收益。训练、checkpoint、案例、随机数规则、渲染标准和动作协议不变。最新评测进度见 [当前结果](../current_result.md)；这里的作业状态是历史快照。

## 两种不同问题

1. 原对照GPU7291500：563秒，canonical reset的RGB哈希不相同；物理状态、proprio和指令一致。尚未加载策略或执行动作，不能算策略失败。
2. 原对齐GPU7291543：231秒，旧 `v34/evaluation_claim.py` 只接受小写锁名称，拒绝模型标签 `reference_and_KV`。CPU最小复现见 [CPU_test.json](../recovery_eval_7291543/CPU_test.json)。恢复wrapper仅将锁命名空间映射为 `reference_and_kv`，模型、checkpoint、评测标签保持原样。原atomic owner/concurrent拒绝/释放行为保留；已完成分片拒绝重跑。旧模块不改写。
3. 对齐恢复GPU7292023：508秒。锁问题已通过，但仍在canonical RGB reset失败，0策略动作、0评分。原失败状态、图像和日志保留在原路径，并另有来源副本。

上述失败分配合计1302 GPU秒，不能从成本中删去，也不能加入成功率分母。

## 渲染诊断的实际边界

同一01218节点的两次失败对应Slurm物理GPU5；通过的对照7292022/7292193对应GPU2。独立诊断GPU7292204获配GPU6，129秒，两个全新进程各4/4 canonical精确，合计8/8；0模型、0动作、0评分。完整记录见 [诊断摘要](../renderer_diag_gpu5/GPU_7292204/summary.json)。与既有通过诊断的可比较场景数组/GL字段没有差异。

这只是分配与现象的关联。失败GPU上的完整诊断没有复现，尚不能断言GPU硬件故障、hashseed或某个场景参数是根因。受隔离命名空间影响，`nvidia-smi --id=6` 的只读查询未得到设备信息；实际CUDA和渲染已正常完成，不能把这条查询失败当作设备损坏证据。

## 已执行的有限恢复

对照调度7291936继续原固定7分片：7292022完成20条clean且全部成功；7292193完成首20条OOD、16条成功。它们均经过原严格reset/IPC、动作计量不改RNG/计数器检查及独立逐案例审核。真实520-step失败保留，不重跑。

对齐调度7292440已提交GPU7292531，仅将资源改至先前通过同协议、当时有CPU/GPU资源的01010节点：account ece、coe-gpu/coe-ice、1 H100、8CPU、96GB、40分钟。选择资源未使用策略成功结果。仍须在每次新allocation通过全部原canonical RGB检查，不能放宽阈值或重建reference。

恢复约束、原失败快照及来源哈希：[contract.json](contract.json)。所有后续对齐分片仍调用原scorer与已验收的锁wrapper；没有新增case或新增策略训练。原主报告7287569只修正为依赖存活调度7291936/7292440，其源码不变；上下文报告7290312仍依赖原主报告。见 [依赖修复回执](report_dependency_repaired.json)。

## 下一条只读检查命令

```bash
python -B alignment/policy_reference_alignment/progress_readback/development_snapshot.py
```

脚本核对两组各103个训练来源、评测/报告/计量锁和已完成案例元数据，保存独立带时间戳的进度、逐案例CSV及原始Slurm费用。它不提交作业、不训练、不重跑评测、不改Shared资产，也不将未完成分片计入分母。需要正常Slurm访问权限。
