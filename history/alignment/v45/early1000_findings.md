# 运动权重全数据训练：1000步真实验证

全71episodes/142窗action FM初始0.004338924→1000步0.004367375；均匀teacher loss 0.646473，加权训练目标0.649484。

旧均匀Theia在1000步只计算20窗口/10episodes，不能将其均值与新142窗均值直接比较。对相同20个sample严格取交集：motion actionFM0.001890943 vs control0.001863570（相对+1.469%）；共同20窗teacher均匀metric motion0.641432 vs control0.626078。

这是早期拟合诊断，不是完整验证范围对照或控制收益。不根据它改参数/选终点；继续已锁定20k，主训练/新闭环未完成。

[原始点/来源及范围](early1000_paired_review.json)。
