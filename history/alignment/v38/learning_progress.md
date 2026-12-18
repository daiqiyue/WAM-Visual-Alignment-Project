# 同架构Theia的5k验证审阅

相同142窗口/71独立episodes：无对齐FM=0.134579，Theia=0.137947，相对差+2.50%。

逐episode平均：Theia较低27/71、较高44/71。两个噪声/窗口不能当成独立示范，表中每episode合并两个固定时间点。

Theia辅助cosine loss=0.423291；无对齐没有这个预测头，不把它画成零loss或作跨教师排名。

这里只是动作/表示拟合证据，没有新增闭环rollout。不得据此宣布OOD鲁棒性改善，或从暴露测试中挑checkpoint。下一段训练需要代理结合完整原始曲线与真实梯度审阅，不需要用户重复批准已授权范围。

[原始曲线](review5000_results/curves.png) · [逐episode配对](review5000_results/paired_validation_episodes.csv) · [梯度实测](gradient_findings.md)
