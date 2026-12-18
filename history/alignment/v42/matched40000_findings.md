# 两组40k匹配验证：Theia没有保持30k优势

两组GPU及独立CPU完成，308 clean训练episodes/31648不同窗口，71独立验证episodes/142固定窗。无对齐FM 0.07327462157，Theia 0.07387259592，相对高0.816%。逐episode中Theia较低34、较高37；全部配对保留，未筛选有利任务。

Theia辅助cosine loss从30k0.287351降至40k0.276750；动作验证优势却未保持，不可由对齐loss下降宣称控制收益。40k图已实际AI查看，所有原始训练点和真实验证反弹保留；无视频验证loss，不插补。

原先锁定50k继续运行，预算没有因上述结果改动。双方50k完成和独立恢复后才执行固定闭环；本分析没有新训练或rollout。

[逐episode原始配对](matched40000_review.json) · [实际训练与验证图](learning_at40000/curves.png)。
