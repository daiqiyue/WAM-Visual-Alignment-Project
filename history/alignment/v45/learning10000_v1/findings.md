# 首10k真实学习曲线

CPU7099381 COMPLETED0:0/241秒；图已实际AI查看。全部30,000个训练原始点保留，100步均值只辅助显示；全部同142窗验证点保留。旧baseline和普通Theia在0/1k等只有20窗口的验证不混进142窗口曲线，也不插值。

motion自身5k→10k动作验证FM变化+0.302%，共同均匀教师读出loss变化-16.978%。训练动作均值有小幅下降，动作验证仍波动，教师拟合继续进展。不能据训练loss下降断言验证改善或鲁棒性提升；训练和验证的噪声/样本协议不同，二者绝对值不用于直接判过拟合。

相同10k普通Theia对照中，motion动作验证低0.3725%，均匀教师读出反而高4.147%。差异小，没有本轮新OOD成绩。固定20k和140条开发评测继续，未据曲线改选中间checkpoint。

[PNG曲线](results/curves.png) · [PDF](results/curves.pdf) · [全部原始点](results/raw_points.csv) · [精确分段均值与数据来源](results/summary.json) · [实际图像查看](visual_review.json)
