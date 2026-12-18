# 原生接口无对齐基线：完整开发参考

UTC 2026-11-18T17:35:03.413540+00:00。仅对独立验证完成的none全部140案例做CPU整理，新增训练/rollout均0。尚非三方法完整对比。

| 类别 | 成功数 | 成功率 |
|---|---:|---:|
| Clean | 20/20 | 100.0% |
| Light Conditions | 34/40 | 85.0% |
| Background Textures | 10/40 | 25.0% |
| Sensor Noise | 20/40 | 50.0% |
| OOD | 64/120 | 53.3% |

clean与OOD相差46.7个百分点。因此原生接口恢复clean本身尚未实现接近clean的OOD目标；不能当作alignment成功。当前/未来对齐模型仍有缺失结果，不能与该完整分母直接比较或据此选择checkpoint。

这是固定7500端点、一个训练seed、已暴露Long/LIBERO10开发子集，不是完整LIBERO-Plus或未见final。所有真实策略失败保留。任务/类别全部分子分母见task_category_results.csv，完整逐案例及视频见原独立快照。
