# 动作可见语义通道：同结构5k验证

无对齐FM=0.228832，Theia=0.222127，相对差-2.93%。Theia较低46/71、较高25/71。

同一随机actor/P/bridge初始化、clean数据与学习率，两组只有Theia监督区别。此结果衡量拟合，不是闭环收益。原始训练点保留，100步平滑线只辅助阅读；20窗口资格验证与142窗口主验证分开。

主训练独立从C0开始，未继承资格checkpoint。是否继续向预计划20k端点推进须审阅实际曲线和目标，不用Plus开发成绩选择checkpoint。

[曲线](review5000_results/curves.png) · [逐episode](review5000_results/paired_validation_episodes.csv) · [完整核验](review5000.json)
