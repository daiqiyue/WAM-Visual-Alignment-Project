# 两组30k完成后的匹配验证

同142窗/71独立episodes：无对齐FM0.087287404，Theia0.081961520（相对-6.102%）；较低49个episodes，较高22个，10任务中9个均值较低。

Theia20k→30k自身下降约12.815%，中间25k→27.5k反弹保留；不能称全程单调或已收敛。完整训练/视频/辅助及验证曲线已实际AI查看。此阶段没有新闭环，不把拟合优势当OOD收益；保留20k负结果，继续先前固定50k。

[完整原始曲线](learning_at30000/curves.png) · [全部71episode配对/来源](matched30000_review.json) · [独立完成证据](full_head_theia_30000_verified.json)
