# 当前语义读取的真实学习进展

更新时间：2026-11-15T08:08:27.468332+00:00。

原始训练点保留，100步均值仅辅助阅读。验证点来自固定71个保留episodes、142个窗口；未测点保持缺失。

| 设置 | 实际更新 | 训练episodes | 不同训练窗口 | 最近动作验证loss |
|---|---|---|---|---|
| online_current | 5000 | 308 | 4877 | 0.004300 |
| distilled_current | 5000 | 308 | 4877 | 0.004292 |

此处是拟合和数据覆盖，不是闭环成功率。新LIBERO-Plus控制收益尚未评测。

[曲线](learning_progress/curves.png) · [原始来源](learning_progress/summary.json)
