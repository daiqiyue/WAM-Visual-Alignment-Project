# 最新核对：5,000步续训、clean rollout 与分支决定

核对日期：2026-11-07。这是状态和已有结果整理，没有新增训练或rollout。
CPU曲线汇总6860625已完成14秒；新的3500点来自正在运行的既有作业6859750。

## 已完成的5,000步路线

v6随机初始化多层动作头、无对齐基线，从500继续到总5000（新增4500步）。
Slurm6843048 COMPLETED/0:0，6778 GPU秒；精确下一步恢复与实际采样检查通过。
后续6845044 COMPLETED/0:0，617 GPU秒，四任务固定clean子集0/4，均真实520步失败。
不是完整10任务clean结果；没有对应5000步OOD测量。
验证动作FM从500时0.334874下降到5000时0.134047；末100更新训练动作/视频FM
均值0.154672/0.075556。验证仍有进展，不能称训练已充分；loss改善也未转为控制。
Theia未完成5000步；新S-VAM兼容头也未完成5000步。

## 已完成的最新匹配开发成功率

|路线|更新数|Clean|OOD|
|---|---:|---:|---:|
|v7 C0 warm-start无对齐|2000|100% (10/10)|50% (15/30)|
|v7 DINOv2对齐|2000|90% (9/10)|53.3% (16/30)|
|v7 Theia对齐|2000|90% (9/10)|53.3% (16/30)|
|v8 同增强对照|2000|90% (9/10)|56.7% (17/30)|
|v8 memory一致性|2000|90% (9/10)|63.3% (19/30)|

v7/v8是同一已暴露、单seed的10任务开发子集，不是完整LIBERO-Plus。
各v7教师相对匹配基线多成功同一个sensor案例，同时失去同一个clean案例；背景仍4/10。
v8方法相对其同增强对照有3收益1退化，总计净增2/30；尚未达到OOD接近clean目标。
各阶段实际checkpoint和实验协议不同，不拼接为同一训练曲线。

## 最新loss和未完成部分

Theia warm-start验证1-cosine：0.993182→0.649084→0.544714（0/1000/2000步）；
动作FM：0.00189449→0.00190199→0.00195108。没有平台证据，也没有可信额外控制收益。

历史S-VAM seed0在8000蒸馏步的未来语义/几何验证MSE为0.241483/0.439794。
6000→8000下降7.89%/5.25%；三个seed均仍有验证改善，不能称已充分。
历史动作适配5000步，不是新多层随机头的5000步。新S-VAM兼容分支和结构对照仅64步smoke。
v5独立20案例消融中S-VAM native为clean10/10、OOD5/10；结构对照10/10、6/10；
repeat-current与reverse-future下S-VAM OOD分别6/10、7/10。
这些与v7案例不同，不合并。有限测试未确认native未来分支净帮助，不证明特征无用。

另一个v8原5k续训计划根据实测吞吐，在新rollout前统一改为各臂总4000。
实际6859750仍RUNNING；CPU曲线快照记录第一臂3551条提交更新，第二臂尚未启动续训。
第一臂最新实测3500验证cleanFM0.00311083、augFM0.02508459、memoryMSE0.10553204；
相对3000分别+6.05%、-7.01%、-1.11%。clean损失有反弹，不能只报告改善。
此对照memory系数0；不能把其下降归于额外一致性loss。另一臂未达匹配3500，不作不等预算排名。
4000步新rollout尚未运行；后续CPU完成门控6860016和汇总6860017等待既有训练终态。
80案例保持固定，140预留案例没有运行，v3/v4/v5历史结果没有改写。

## 本次决定

暂不延长未改配方的Theia：已学会教师目标，但现有闭环证据没有提供继续投入的净控制理由。
暂不扩展S-VAM：承认蒸馏尚未平台化；目前更缺的是预测未来转为闭环净收益的证据。
这不是用随机头0/4否定Theia/S-VAM，而是分别基于各自匹配对照和未来分支消融判断。
先完成已经运行的v8匹配4000步与预定开发评测，再决定下一项改动；本次不新启任何分支训练。

来源：../../v6/adequacy_report.md、../../v6/evidence/adequacy_loss_snapshot.json、
../../v7/training_validation_points.csv、../../v7/completed_findings.md、
../../v5/learning_progress.md、../../v5/v5_findings.md、../completed_findings.md。
所有相对路径均以本文件目录为基准。

曲线入口：../../v6/figures/adequacy_validation_loss.png、
../../v7/figures/warm_validation_loss.png、../../v5/figures/svam_learning_raw.png、
figures/validation_loss_controlval3500_methodval2000.png。
训练原始点图：../../v6/figures/adequacy_training_loss.png、../../v7/figures/warm_training_loss.png、
figures/training_loss_controlval3500_methodval2000.png。
