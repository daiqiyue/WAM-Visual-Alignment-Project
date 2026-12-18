# 5,000-step continuation, clean control, and branch decision

核对日期：2026-11-07（America/New_York）。本次仅读取已有训练、验证和 rollout 产物；没有提交新 GPU 作业、续训或重复评测。v3 正式结果保持不变。

## 已完成与未完成

|路线|实际训练|后续 clean|OOD|状态与解释|
|---|---|---|---|---|
|v6 随机初始化多层动作头，无对齐|500→总5000，即新增4500更新|0/4，四个真实520-step-limit失败|该5000 checkpoint未测|训练6843048、评测6845044均COMPLETED/0:0；恢复和采样检查通过|
|v6 Theia 随机头|500更新|不能使用5000基线成绩代替该模型|无5000结果|没有5000续训|
|v7 C0 warm-start同结构基线|2000更新|10/10|15/30|已完成开发评测|
|v7 C0 warm-start Theia|2000更新|9/10|16/30|已完成开发评测；并非5000随机头路线|
|v6 新S-VAM兼容随机头|64更新smoke|无成熟策略评测|未测|不是训练完成的5000步S-VAM|
|历史v3/v5 S-VAM|每seed蒸馏8000 + 动作适配5000|v5 native 10/10|v5 native 5/10|旧开发消融；与v7案例清单不同，不混合比较|
|v8 同增强对照 / memory一致性|各总4000|各10/10|15/30 / 16/30|80条开发rollout完成；原5000计划因实测成本统一改为4000，未运行5000|

上述新开发结果均为单seed、小型已暴露子集，不能称为完整LIBERO-Plus或新正式评测。发布C0见过libero_all，我们的后训练仅LIBERO-10。

## 最新可用loss曲线

随机头基线固定20验证窗口、10个独立验证episodes：动作FM为
0步1.174689、250步0.512465、500步0.334874、1000步0.403170、2000步0.250083、2500步0.295299、3500步0.177600、5000步0.134047。
最后100次训练均值为action FM 0.154672、video FM 0.075556。验证后期改善，不代表已收敛或闭环可用。

![Random action head validation](v6/figures/adequacy_validation_loss.png)
训练原始点和辅助均值：[training curve](v6/figures/adequacy_training_loss.png)。

Theia warm-start在0/1000/2000步：验证对齐1-cosine 0.993182→0.649084→0.544714；验证动作FM 0.00189449→0.00190199→0.00195108。教师目标拟合改善，动作验证未改善；不直接横比不同教师loss数值。

![Warm-start validation](v7/figures/warm_validation_loss.png)
训练原始点：[training curve](v7/figures/warm_training_loss.png)。

历史S-VAM seed0在8000步的未来语义/几何验证MSE为0.241483/0.439794。6000→8000三个seed分别仍改善5.18–9.12% / 5.25–6.80%，无充分平台证据。未启动新的续蒸馏。

![S-VAM measured learning progress](v5/figures/svam_learning_raw.png)

v8最新完整4000步：同增强对照/一致性的验证clean动作FM为0.00303322/0.00303522，aug动作FM 0.02378035/0.02302176，memory MSE 0.10376687/0.08712496。辅助目标相对降低16.04%，但不能替代控制证据。
[完整验证图](v8/continuation/figures/validation_loss_matched4000.png)，[完整训练图](v8/continuation/figures/training_loss_matched4000.png)，[成功率图](v8/continuation/figures/success_rate_stage_comparison.png)。

## 是否继续Theia和S-VAM

**Theia：暂不延长当前配方。** 相比匹配无对齐基线，仅多成功同一个传感器OOD案例，同时丢失一个clean案例；背景无改善。验证对齐尚在学习，但现有闭环证据不足以支持直接增加步数。不能声称Theia已收敛或无效。

**S-VAM：暂不扩大蒸馏或动作训练。** 8000步尚未平台化，但v5固定消融的native OOD 5/10，repeat-predicted-current 6/10、reverse-future-time 7/10；相应结构对照native 6/10。此有限测试没有观察到原生未来分支的净帮助，不证明未来表示完全无用。新随机头64步smoke不能借用旧策略表现。现阶段没有控制依据自动启动50k蒸馏或新的长动作训练。

v8延长训练也没有扩大OOD收益：同增强对照17/30→15/30，一致性19/30→16/30，clean均9/10→10/10。保留“目标学习成功、额外控制转化有限”的结论。

**下一步只完成已在运行的v9增强覆盖配对实验及其预锁开发评测，再决定是否有理由重开其他分支。** 不新增并行Theia/S-VAM训练，不以loss下降代替OOD收益，不运行预留测试或重复v3 final。

## 当前运行与证据范围

v9 smoke6863420完成699 GPU秒，独立CPU admission通过；全训练6863653在单H100计算节点RUNNING，目标两组各2000、各自从C0开始。当前第一组日志已超过650次更新，第二组尚未开始；尚无新增v9 clean/OOD成功率。CPU门控6863824及曲线汇总6863842等待其终态。该路线改变训练扰动覆盖，不是Theia或S-VAM续训。

本次普通sacct查询遇到Slurm数据库连接错误；5k完成事实由既有会计记录、训练/评测epilog、5000步状态和四条逐案例metadata交叉支持。当前队列通过实际squeue再次核实；排队/运行不写成完成。证据快照见training_status_review_20261107.json。
