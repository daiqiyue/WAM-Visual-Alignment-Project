# 已完成：原生输入恢复clean20/20（UTC 2026-11-18T04:57:14.033225+00:00）

completed：四个GPU7152670–7152673及CPU7152674均COMPLETED0:0；20条预锁新开发rollout全部成功。相同none20k权重、相同起点和随机数规则，仅恢复原生H17全784视觉memory，clean由原5/20(25%)到20/20(100%)；15新增成功、0新增失败。0新增训练，0本分支OOD评测。

该配对干预支持32-token接口导致这批clean退化；不单独分离token数、时间槽、压缩/归一化等因素，也不是visual alignment鲁棒性收益。不会继续给失败32-token模型加步数。全局OOD接近clean目标仍active且未达到。

[结果及所有录像](findings.md) · [逐例配对](paired_clean_results.csv) · [完成凭据](completion.json) · [实际成本](gpu_accounting.json)。以下保留旧状态。

---

# 原生接口clean闭环回归（UTC 2026-11-18T04:25:03.339432+00:00）

running：四个H100作业7152670/7152671/7152672/7152673已由Slurm确认RUNNING；各5例，共预锁20个原clean开发案例。CPU7152674依赖四个作业成功后汇总。当前未把加载/排队当作已完成rollout。

只读取同一个v67 none20k checkpoint，完整恢复391个已保存张量后，仅把动作读取的学习32 memory改为原生H17 current/future全部784。真实未来不进入推理；video/actionLoRA权重、动作位置、精度、归一化和8步重规划保留。0训练更新，0新增OOD评测。每trial重置counter/缓存/RNG并与旧canonical精确核对；真实失败不重跑。

本轮用于确认v68离线恢复能否改善闭环，不称为视觉alignment收益，也不替代LIBERO-Plus目标。旧结果、模型、协议保留；Shared新增预留500MB，最近完整实测382.499GB/400GB。

上一目标轮次分类：progress，v68真实GPU/CPU排错改变了下一步行动依据。当前已有具体运行句柄，不按状态文件猜测完成。

[预锁协议](evaluation_plan.json) · [实际作业](jobs.json)。
