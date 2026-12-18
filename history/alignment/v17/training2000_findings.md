# v17：三seed真实2000步验证

CPU6898034完成28秒；读取真实锁定2000 checkpoint和原始0/500/1000/2000验证点。seed0只读复用；四个seed1/2训练继续固定5000，新增闭环评测未运行。

| Seed | Clean动作FM | 官方光学动作FM | 光度动作FM | 背景动作FM | 光学memory误差 | 视频FM |
|---|---:|---:|---:|---:|---:|---:|
| 0 | +0.537% | +0.487% | -3.949% | -6.700% | -13.801% | -0.083% |
| 1 | +1.438% | +1.217% | -3.258% | -6.129% | -12.912% | +0.015% |
| 2 | -0.015% | +0.356% | -3.169% | -4.895% | -13.171% | -0.104% |

表中是memory相对同seed增强对照的离线百分比变化，负值只表示该误差较低。辅助memory误差继续降低，背景/光度动作loss更低；1000步时clean/官方光学的额外优势没有稳定保持。两组绝对验证loss仍在改善，不能把相对差值转差直接叫过拟合、退化或平台期。也不能把背景FM改善当背景控制成功率提升。

各2000动作更新、1940次有效视频FM、1987真实不同窗口、308训练episodes；六组顺序/缓存增强像素逐项相同。仍是独立10episode的20固定验证窗口，原71验证episode不混入训练。

六个2000 checkpoint的336张量有限、初始化/计划绑定、原定额外验证的RNG/模式恢复通过。原始CSV和checkpoint/验证哈希保留；没有挑选有利点或更换5000终点。四张H100继续原作业，140预留不运行。

## 另一个已完成的只读诊断

GPU6897892完成290分配GPU秒，CPU前置2秒/分析6秒，只读旧v16两组seed0的0/1000/5000与同20验证窗口。240个原指标精确重现，新训练0/rollout0。自身clean参照与固定C0参照下的改善幅度不同；clean漂移更大、多层残差小而非零，但没有定位控制失败因果或可复现代码错误。完整报告diagnostics/feature_drift/report.md，成本290秒需在最终新cohort费用之外单列。

决定：继续固定5000和既定160开发rollout，先完成跨seed控制复核，不根据诊断自动改教师/权重/融合或扩训练。

动作图：/path/to/shared/assets/cosmos_visual_alignment/figures/v17_seed_replication/actual_02000/validation_action_loss.png
对齐/视频图：/path/to/shared/assets/cosmos_visual_alignment/figures/v17_seed_replication/actual_02000/validation_alignment_loss.png

所有图已由AI实际查看，human review=0。当前2k曲线与旧seed0的5k诊断分开，不把诊断当成新训练完成。
