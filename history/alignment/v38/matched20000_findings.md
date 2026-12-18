# 匹配完整随机动作头：20k实际训练已核验

142窗FM Theia 0.094008470，无对齐 0.087657268（Theia高7.245%）；27/71 episodes更低、44更高。

自身15k→20k低8.118%，45/71 episodes降低、26升高。辅助cosine loss 0.306420。

参数/optimizer/RNG/原生采样实际核验通过，独立C0初始化保持，posttraining仅308 clean LIBERO10 episodes，71episode-level validation；发布C0见过libero_all。

这份报告只读clean验证，没有新Plus成绩。训练充分性仍未证明；是否原配置延长50k需独立审阅，不用不等训练预算说alignment收益。

[完整实际20k学习曲线](learning_at20000/curves.png) · [配对数字与来源](matched20000_review.json)。
