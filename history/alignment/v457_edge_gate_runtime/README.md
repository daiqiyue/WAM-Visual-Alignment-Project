# 首帧边缘分数的策略接口检查

复用 v456 从原始 clean 示范固定的参考图与阈值。接口按策略实际看到的指令匹配训练参考，只消费首个双相机观察，整条回合使用同一判断。CPU 已在 140 个归档起点逐条复现两相机分数、参考任务与触发结果，并核对每例重置以及 NumPy RNG 无变化。

| 开发起点 | 触发数 |
| --- | ---: |
| Clean | 0/20 |
| Light Conditions | 4/40 |
| Background Textures | 19/40 |
| Sensor Noise | 24/40 |

这些数字是首帧检测的触发情况。当前还未把该接口接入闭环策略，新增 rollout 与优化器更新均为零。背景动作修正仍由锁定的固定状态诊断单独验证。[逐案对照](verified.json) · [背景诊断](../v452_envelope_ood_transfer/README.md)
