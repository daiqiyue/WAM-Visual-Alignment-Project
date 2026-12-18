# 5,000步续训、clean rollout 与分支决定：最新核对

本次只做CPU读取、逐案例核验和汇总，没有启动训练或重跑评测。旧报告是历史快照；本入口同时纳入已完成v9及尚未运行GPU的v10状态。当前squeue返回 Unable to contact slurm controller；不据此推断作业仍运行。历史完成由保存的会计、训练status、连续更新日志、评测status和逐例metadata交叉支持。

|路线|实际更新|Clean|OOD|
|---|---:|---:|---:|
|v6随机初始化多层动作头，无对齐|500→总5000（新增4500）|0% (0/4)|该checkpoint未测|
|v7保留C0动作初始化，同结构无对齐|2000|100% (10/10)|50% (15/30)|
|v7 Theia-H8，对齐教师为Theia|2000|90% (9/10)|53.3% (16/30)|
|v6新S-VAM随机头兼容分支|64 smoke|未开展成熟策略评测|未测|
|历史v5 S-VAM native|蒸馏8000 + 动作训练5000|100% (10/10)|50% (5/10)|
|历史v5 S-VAM同结构对照 native|动作训练5000|100% (10/10)|60% (6/10)|

不同路线/案例不能合并。以上新开发子集不等于完整LIBERO-Plus，也不替代v3三seed正式表。发布C0见过libero_all；本项目后训练仅LIBERO-10。

## 5,000步是否完成

训练6843048 COMPLETED/0:0，实际6778分配GPU秒；日志1–5000连续唯一，恢复/推理检查通过。后续clean 6845044 COMPLETED/0:0，617 GPU秒，四条metadata均completed、success=false、520_step_limit，无基础设施错误。四任务诊断不能称完整LIBERO-10成功率。

## 最新实际loss

- v6随机头验证动作FM：0步1.174689，500步0.334874，1000步0.403170，2000步0.250083，2500步0.295299，3500步0.177600，5000步0.134047。验证20窗口/10episode；后期仍改善但有波动，不能宣布收敛。最后100训练更新均值action 0.154672、video 0.075556。
- Theia warm-start：0/1000/2000步验证alignment (1−cosine) 0.993182/0.649084/0.544714；action FM 0.00189449/0.00190199/0.00195108。目标拟合改善，动作验证未改善。
- 历史S-VAM seed0：6000→8000步future语义MSE 0.26216→0.241483；几何0.46414→0.439794。三seed后期分别仍改善5.18–9.12%和5.25–6.80%，无充分平台证据。这不是新随机头分支训练曲线。

原始验证点均保留，连线不代表中间新增测量；训练原始点及辅助均值见各图，不拼接不同初始化的曲线。

- [adequacy_validation_loss.png](/path/to/Conv_AI/alignment/v6/figures/adequacy_validation_loss.png)
- [adequacy_training_loss.png](/path/to/Conv_AI/alignment/v6/figures/adequacy_training_loss.png)
- [warm_validation_loss.png](/path/to/Conv_AI/alignment/v7/figures/warm_validation_loss.png)
- [warm_training_loss.png](/path/to/Conv_AI/alignment/v7/figures/warm_training_loss.png)
- [svam_learning_raw.png](/path/to/Conv_AI/alignment/v5/figures/svam_learning_raw.png)

## 是否继续

**暂不直接延长当前Theia配方。** 匹配基线10/10 clean、15/30 OOD；Theia 9/10、16/30。只获得一个传感器成功、同时失去一个clean，背景和光照计数无改善。辅助loss仍在下降既不证明已收敛，也不构成加步数的控制依据。已规划v10只改变监督层H8→直接作为原生动作memory基础的H17；CPU检查通过，GPU smoke、2000训练和新rollout尚未运行。它是待检验的层选择假设，不是已修复错误或已有收益，本次不新提交。

**暂不扩大S-VAM训练。** 蒸馏确实未显示平台，但v5 native OOD 5/10，repeat-predicted-current 6/10，reverse-future-time 7/10；同结构native为6/10。有限闭环未显示原生未来分支的净帮助，不等于未来表示完全无用。新随机头还只有64步，不能借用旧S-VAM的成功率；无依据自动启动50k蒸馏或长动作续训。

## 其他最新结果，避免误用历史运行快照

v8原5000计划按实测预算统一改为4000，两臂4000及80评测已完成：clean各10/10，OOD15/30与16/30；不应写成5000已完成。v9另一个增强覆盖实验两臂各2000及80评测也已全部完成：clean各9/10，OOD15/30与16/30；方法仍远低于自身clean。这两轮不是Theia或S-VAM续训，不能将其loss归到这两个分支。

结论：保留“表示目标能学习，但额外控制转化有限”。不按原配方盲目加步数；若继续Theia，只先完成既定单因素H17烟测与成本门控。当前没有新GPU实验证据或新的正式成功率。
