# DINOv3 dense-patch诊断已完成

CPU7099971完成317秒，GPU7100106完成200秒，CPU7100107完成50秒；350张去重图像/351次含首图重复前向，全部300行和600配对检索点完成。首图重复差0，CPU/CUDA RNG不变。光照/传感器有部分正向稳定性信号，背景和动态未一致改善，不能当控制收益。实际图已AI查看。只准入v50独立C0小样本正确性/拟合检查，长训练未准入。

[完整比较](comparison_findings.md) · [原始点](probe_results/measurements.csv) · [资格决定](qualification_decision.json)。
