# 20,000 步无对齐基线：完整闭环结果

核验时间：2026-11-13T20:09:30.360952+00:00。七个评测作业均实际 COMPLETED、退出码 0:0；140 个案例逐项核验通过。

| 条件 | 成功数 | 成功率 |
|---|---|---|
| Clean | 20/20 | 100.0% |
| Light Conditions | 36/40 | 90.0% |
| Background Textures | 11/40 | 27.5% |
| Sensor Noise | 21/40 | 52.5% |
| OOD | 68/120 | 56.7% |

该结果来自预先固定的 20,000 步无对齐继续训练端点，后训练只用 clean LIBERO-10，发布 C0 见过 libero_all。它是一个 seed、已暴露的 LIBERO-10/Long 对应视觉开发子集；不能称为完整 LIBERO-Plus 或未见测试。

保留所有真实策略失败；当前没有根据本结果修改其他分支的配置或 checkpoint。其余方法的完整配对比较仍待完成，不能用部分案例给出最终收益结论。

[逐案例结果](baseline_20000_rollouts.csv) · [分项成功率](baseline_20000_rates.csv) · [终态与来源](baseline_20000_completed.json)
