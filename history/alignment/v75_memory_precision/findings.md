# 多层残差的实际BF16加法与动作使用

L40S完整C0/native parity、三个2500状态strict恢复、GPU及独立CPU核验完成。4个固定clean训练窗，0训练更新、0闭环rollout。

| 状态 | BF16发生变化元素 | FP32加法参考 | 非零残差被加法吞掉 | native与base_only动作RMS中位数 |
|---|---|---|---|---|
| C0future | 0.00% | 0.00% | — | 0 |
| none2500 | 10.29% | 99.98% | 89.71% | 0.000701223 |
| current2500 | 10.27% | 99.98% | 89.73% | 0.000574905 |
| future2500 | 10.28% | 99.98% | 89.72% | 0.000668309 |

元素比例不是独立样本成功率。base_only去掉全部额外多层残差，仍含H17的当前与future-noise位置，不叫去掉future。

固定观察动作有变化，不等于闭环有净收益；部分舍入也不足以确定BF16是loss平坦/OOD失败的根因。FP32参考不进入actor，未改gain、归一化或推理precision。

全部reader/时间/相机正负结果见[原始加法](results/arithmetic.csv)、[动作观察](results/observations.csv)。
