# 完整随机多层动作头：50k匹配验证

双方GPU与独立CPU恢复检查均已COMPLETED0:0；308个clean训练episodes、37440不同窗口，71个独立验证episodes/142固定窗。无对齐动作FM 0.071195046，Theia 0.071942951，相对+1.051%；逐episode较低34、较高37。

Theia辅助cosine loss为0.269693；教师拟合不等于动作或OOD收益。30k验证优势没有维持到40k/50k，不据此再加步数。

双方锁定50k闭环尚待完成，既有执行器将按相同40开发案例/模型推进，首组只按基础设施资格准入剩余案例。20k已有负结果保留，不重复、覆盖或从结果反选checkpoint。旧三视觉类别Long开发子集，不是完整Plus或未见final。

[全部71episode配对和来源](matched50000_review.json) · [全原始曲线（执行器生成后可用）](learning_at50000/curves.png)。
