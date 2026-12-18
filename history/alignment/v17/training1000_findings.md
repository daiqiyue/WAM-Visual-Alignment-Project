# v17：三seed实际1000步验证与学习曲线

CPU6897554已完成79秒，读取六个真实锁定1000 checkpoint及0/500/1000原始验证点。seed0原记录只读复用；四个新模型继续固定5000。没有新增闭环成功率。

| Seed | Clean动作FM | 官方光学动作FM | 光度动作FM | 背景动作FM | 光学memory误差 | 视频FM |
|---|---:|---:|---:|---:|---:|---:|
| 0 | -0.809% | -1.237% | -2.340% | -3.179% | -5.173% | +0.138% |
| 1 | -0.408% | -1.866% | -2.954% | -2.625% | -4.841% | +0.123% |
| 2 | -0.375% | -2.492% | -2.574% | -2.124% | -4.549% | +0.094% |

表中为memory相对同seed增强对照的离线百分比变化，负值表示误差低。三seed的clean/光学/背景动作FM均略低，memory相对移动clean目标误差低约4.5%–5.2%，视频FM略高。相较500步的混合差异，当前离线信号更一致；额外差距依然较小，双方共同继续训练也在明显改善。不能把它转换成成功率、鲁棒性或未来表示因果收益。

各组实际1000动作更新、964次有效视频FM、999不同窗口、308训练episodes；六组样本顺序与缓存增强像素逐项相同。原71验证episodes没有混入训练，当前验证为独立10episode的20窗口。

已核对锁定1000的336张量有限、初始化/训练计划绑定和验证RNG/模块模式恢复；CPU报告保存checkpoint与验证输入哈希。只画三个真实验证点，连线不代表额外测量，不推断充分收敛或平台期。没有改checkpoint选择规则。

决定：继续固定5000，等待四组完整恢复审核后自动160条旧开发评测，再结合既有seed0判断控制收益能否重复。140预留未提交，v3正式结果不重跑。

动作图：/path/to/shared/assets/cosmos_visual_alignment/figures/v17_seed_replication/actual_01000/validation_action_loss.png
对齐/视频图：/path/to/shared/assets/cosmos_visual_alignment/figures/v17_seed_replication/actual_01000/validation_alignment_loss.png

图表由AI实际查看，human review=0。原始CSV、逐窗口值和本表计算在monitoring/actual_01000/。旧500记录与截图均保留。
