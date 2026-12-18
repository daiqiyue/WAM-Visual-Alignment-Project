# IPC 自检入口错误与恢复

七个原基线分片 7003764–7003770 均在首条评测 rollout 之前失败。错误发生在配对 Policy.action 读取尚未设置的 self.dest，触发 NoneType 路径 TypeError。IPC 自检本来使用训练观察验证传输前后动作一致性，此时没有任务目录和 case ID。

失败影响为零条有效 rollout，未记录策略失败成绩。原日志、运行目录、控制器状态、作业清单和原源码均保留在本目录及原 logs。已完成的七个 20,000 步训练模型继续使用原锁定 checkpoint。

恢复使用独立 evaluate_repair.py 适配层。只有显式 IPC 自检作用域调用已有原生策略动作；正常 rollout 仍进入原配对包装器，检查任务、初始状态、图像、proprio 与 instruction。自检作用域在成功和异常两种情况下都会关闭。CPU 回归验证了匹配输入通过、不匹配输入在动作前被拒绝。

GPU 修复验证作业 7019524 已通过真实 IPC 位级动作等价检查，首条实际案例 clean_t00_i07 已完成并通过原配对守卫。批量释放检查读取 IPC 和有效案例执行状态。其判断不读取 success 值。

原主控制器 6998732 因 needs_recovery 正常退出，现由 7019662 接管。候选控制器 7002147 的执行源码和状态已保存，为加载评测适配层由 7019572 替换。两个新控制器均使用独立 CPU 分配。

训练配置、已发布固定协议、原模型与原评测脚本文件的哈希核验通过。适配层源码另行保留于 GPU 运行快照和 IPC 修复记录。这项恢复修正基础设施入口，其结果单独记录。

证据包括 diagnosis.json、cpu_regression.json、gpu_admission.json、registry_recovery.json、failed_runtime_directories，以及当前 baseline/shard0 的 IPC_action_equivalence.json 和 ipc_preflight_repair.json。
