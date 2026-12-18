# 自动衔接进程恢复

旧登录节点控制进程实际消失，对应工具句柄返回 143，具体退出来源尚未确定。原日志、身份和源码已保存。六个 GPU 训练作业持续运行。

新的 CPU 作业 6998732 已在 ice-cpu 分区实际运行，使用 ece / coe-ice、2 CPU、8 GB 内存，分配 GPU 数为零，时限 18 小时。完整首轮容量检查、进度整理、绘图和记账已完成。计算节点内的后续 GPU 作业提交 dry run 通过。

CPU 子程序共享同一个 Slurm job ID。执行证据改为按每次 CPU 调用单独保存，避免多个子程序争用同一个记录目录。GPU 执行的重复目录保护保持有效。三项 CPU 检查通过，全部已冻结的训练与评测源码哈希一致。

[原退出与快照](/path/to/Conv_AI/alignment/v34/controller_recovery_20261113/recovery.json) · [实际恢复验证](/path/to/Conv_AI/alignment/v34/controller_recovery_20261113/restoration_verified.json) · [CPU 检查](/path/to/Conv_AI/alignment/v34/controller_recovery_20261113/cpu_checks.json)

后续实际提交也已验证。CPU 控制器提交的关系蒸馏作业 7000089 和跨视角作业 7000090 均已继续训练；恢复后的 142 窗验证与第 10,001 次实际更新精确复现。
