# v16：真实1000步进展（闭环尚未运行）

两组独立C0固定5000步训练仍继续；当前是20个固定离线验证窗口/10个验证episode的0、500、1000三个实测点，不是控制成功率。

| 指标（越低越好） | 增强基线 | 增强＋memory alignment | 相对基线变化 | 更低的任务数 |
|---|---:|---:|---:|---:|
| Clean动作FM | 0.03020555 | 0.02996111 | -0.81% | 7/10 |
| 官方光学动作FM | 0.06596359 | 0.06514730 | -1.24% | 5/10 |
| 光度动作FM | 0.08226748 | 0.08034238 | -2.34% | 7/10 |
| 背景动作FM | 0.44261711 | 0.42854640 | -3.18% | 6/10 |
| 官方光学memory误差 | 0.09594487 | 0.09098210 | -5.17% | 10/10 |
| 光度memory误差 | 0.11693939 | 0.10890327 | -6.87% | 10/10 |
| 背景memory误差 | 0.35635615 | 0.32855875 | -7.80% | 10/10 |
| Clean视频FM | 0.16385867 | 0.16408464 | +0.14% | 2/10 |

相比500步，离线动作差距小幅扩大：光学动作约低1.24%、背景动作约低3.18%，同时视频FM约高0.14%。这是单seed/10验证episode的有限离线信号，不能直接推出闭环收益或普遍显著性。

两组从500到1000仍有验证进展，当前没有平台期或训练充分性的充分证据；按原锁定预算继续至5000，不因此自动延长或调权重。memory误差针对每个模型自身移动clean目标，不是统一冻结教师或真实未来重建指标。

CPU6893854完成50秒：1000checkpoint/optimizer有限、336张量、额外验证RNG和module flags恢复通过；两组336个张量有差异，只证明优化改变。原500checkpoint哈希重新核对不变。

CPU6893855完成26秒：每模型1000实际优化器更新、999真实窗口、308训练episode；原71验证episode均未加入训练。两组逐访问的窗口和augmentation metadata相同。

示范位置四等分实际次数249/256/252/243；这只是按示范长度分段，不是抓取/放置等语义阶段标注。原光度增强517次、官方外部光学483次，实际已覆盖全部50个family×severity组合。clean videoFM实际964次，其余36次因未来有效性条件跳过，两组条件相同；动作更新仍各1000次。

训练数据编号与官方LIBERO任务编号不同，覆盖报告已按exact instruction映射到官方任务名，不能只按同一个整数join。见monitoring/coverage/actual_01000/per_task.csv及all_actual_visits.csv。

Sensor开发10例中Gaussian1、Zoom3、Fog5、Glass1；这些算子/强度已在实际训练访问中出现。这仍是已知家族/强度、旧暴露开发案例的诊断，不能当作未见家族测试或完整LIBERO-Plus。开发物理起点与训练是否重合仍未核实。

动作曲线：/path/to/shared/assets/cosmos_visual_alignment/figures/v16_official_memory/actual_01000/validation_action_loss.png
对齐/视频曲线：/path/to/shared/assets/cosmos_visual_alignment/figures/v16_official_memory/actual_01000/validation_alignment_loss.png

下一步只完成已锁定的5000训练与80开发rollout。新clean/OOD成功率为空，目标仍未达到；不重跑旧正式表，不从中间checkpoint挑成绩。
