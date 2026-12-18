# v20：真实500步验证进展（完整训练继续）

同一GPU6911229仍RUNNING。原定20验证窗口/10独立episode逐项配对，0步共同指标精确一致；500次样本与增强顺序一致。该点只读已有结果，不新增训练/验证/rollout，不据此改5000终点。

| Metric | Moving target | Fixed C0 target | Relative difference | Lower task-episode means |
|---|---:|---:|---:|---:|
| Clean action FM | 0.03396119 | 0.03418922 | +0.67% | 4/10 |
| Photometric action FM | 0.10448941 | 0.10464368 | +0.15% | 4/10 |
| Official optical action FM | 0.09965667 | 0.09845860 | -1.20% | 7/10 |
| Background action FM | 0.55672035 | 0.55257215 | -0.75% | 5/10 |
| Video FM | 0.21032541 | 0.21041875 | +0.04% | 4/10 |
| OWN-clean memory relative MSE | 0.09579825 | 0.09578764 | -0.01% | 6/10 |

上表OWN-clean误差使用各自当下的clean memory参考，语义相同可比较，但不等于固定C0目标误差。训练用memory loss的目标不同，不能直接横向排名。

| Fixed C0 metric | New initial | New500 | Old baseline500 |
|---|---:|---:|---|
| mean_fixed_C0_clean_memory_error | 0.00000000 | 0.00007759 | unavailable |
| mean_fixed_C0_photometric_memory_error | 0.12088850 | 0.11806337 | unavailable |
| mean_fixed_C0_official_optical_memory_error | 0.09706458 | 0.09578737 | unavailable |
| mean_fixed_C0_background_memory_error | 0.36804141 | 0.35910285 | unavailable |

旧基线的固定C0目标只在已保存的0/1000/5000只读诊断实际测过；500保持unavailable，不连线或插值补成观测。新clean初值为0时不计算相对下降。

两组各500次访问、308训练episode/500唯一窗口；新/旧global norm>1为44/45次，不能当作AdamW有效步长或控制收益因果解释。

500 checkpoint SHA256: 82f9526156ad11cf204fac4027a826f4903248ad47a8fed7329290f8b8dc2801。仅已保存并计算哈希；没有冒称500 checkpoint独立恢复已测。500验证的RNG/模块模式恢复及固定C0两锚点稳定性实际通过。完整5000恢复与40新开发评测仍待完成。

Two early points and20 windows/10 episodes cannot establish plateau, convergence or OOD benefit. Common own-clean memory and fixed-C0 memory are distinct; old C0 metric at500 unavailable. Repeated windows/readers are not independent demonstrations.

结论：仅恢复了一个早期真实学习点；不能据两个点宣称平台化或收敛。闭环成功率仍为空，目标未达到。
