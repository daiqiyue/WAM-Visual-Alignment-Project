# 动作实际读取对齐坐标：15,000步实测

同一初始head/P、308 clean训练episodes、同142验证窗口。无对齐动作FM 0.133517787，Theia 0.126550676（相对 -5.22%）；45/71 episodes较低、26较高。辅助cosine loss 0.577631675。

已查看实际曲线，两个动作验证曲线有波动，不能称每个点都受益；Theia辅助loss下降较慢。15k参数/optimizer/RNG/无标签教师原生采样均独立核验通过；原计划20k继续，不改配置。新的闭环成功率尚未测得，loss不能作为OOD收益。

[曲线](learning_at15000/curves.png) · [原始配对统计](matched15000_review.json)
