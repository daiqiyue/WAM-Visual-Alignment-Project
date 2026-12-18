# 真实部署与IPC检查完成

GPU7092314完成313分配秒，恢复锁定motion16全部340张量后，教师和loss-only projector已移除。没有优化器更新或任务rollout。

两个对照分别实际执行：

- clean validation current0：原生predict_action与Policy.action逐元素一致，形状8×7。
- 原有IPC helper的clean training current0：直接Policy.action与IPC回传路径逐元素一致，形状8×7。

它们不是同一张held-out图上的三调用联合比较；原deployment_plan中“one held-out observation”只描述第一项。来源澄清另存，原proof/配置哈希不改写。counter/action_chunk归零、reference cache清空、RNGseed7、原动作head权重未变都已实测。这是部署契约验证，不是成功率或OOD收益。

[原始证明](deployment_verified.json) · [来源范围澄清](deployment_scope_clarification.json) · [全数据协议](main_protocol.md)。
