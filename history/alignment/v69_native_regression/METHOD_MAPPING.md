# 原生视觉memory恢复诊断

v67 none20k是本轮唯一策略权重。将StateActionExpert.memory替换为直接读取features[17]全部784token，不运行学习32预测器；原预测器权重仍保留，监督头删除，teacher不构建。替换只影响cross-attention memory，action tokens不prepend，位置索引不移。原32接口observer替换为原生784 shape和8层×4采样步实际路由guard。

上下游视频仍是当前RGB+未来噪声latent的原生单次前向。不是访问真实未来，也不是重新训练。20个同起点/随机数规则的clean开发案例仅诊断接口；旧warm dense20/20作为不同权重参考，不混为同权重对照。配对因果比较为原v67 none5/20与本次同权重输入干预。
