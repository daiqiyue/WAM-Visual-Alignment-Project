# 同结构完整随机动作头：15k已核验

相同142窗口FM：无对齐0.102877，Theia0.102314（相对-0.55%）。按episode聚合34/71较低、37/71较高；辅助cosine loss0.322604。这是离线拟合比较，不是OOD成功率。

Theia15k GPU7083232 COMPLETED0:0，8981分配秒；独立CPU7083233 COMPLETED0:0，142秒。覆盖308episodes/13749不同窗口，原初始化、optimizer/RNG/下一更新及原生推理恢复通过。20k7083234已RUNNING，固定40开发评测仍待实际20k。原source/weights/results保留。

[15k核验](endpoint_15000_verified.json) · [配对统计](matched15000.json) · [实际学习曲线](learning_progress.md)
