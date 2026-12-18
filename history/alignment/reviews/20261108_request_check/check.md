# 5000步续训与分支决定：重新核对

核对UTC：2026-11-08T10:31:07.240813+00:00。本次没有提交训练或重跑rollout。

Slurm实查6843048（500→总5000，续4500次）及6845044（clean）均COMPLETED/0:0。原始status完成5000，参数/全部loss恢复误差0，重复推理一致。4条clean metadata均completed、520_step_limit、无异常，成功0/4；只覆盖4任务各1次，未测该checkpoint的OOD。

|路线|已完成训练|Clean|OOD开发子集|
|---|---|---|---|
|v6随机动作头无对齐|5000|0% (0/4)|not run|
|v11 Theia增强对齐|2000|90% (9/10)|60% (18/30)|
|v8匹配增强无对齐|2000|90% (9/10)|56.7% (17/30)|
|v8匹配自一致性|2000|90% (9/10)|63.3% (19/30)|
|历史v5 S-VAM native|蒸馏8000、动作5000|100% (10/10)|50% (5/10)|
|历史v5 S-VAM同结构native对照|动作5000|100% (10/10)|60% (6/10)|

表中历史S-VAM与Theia架构/案例不同，不能直接横向排名；均非完整LIBERO-Plus。新v6随机头Theia仅500步，新S-VAM兼容分支仅64步smoke，不能冒充已完成5000。

验证loss：v6动作FM 1.174689→0.134047，后期3500→5000为0.177600→0.134047，仍有改善，不足以称收敛；末100训练action/video均值0.154672/0.075556（video仅97条实测）。Theia v11在0/1000/2000的alignment(1−cos)为0.993198/0.631079/0.541103；clean动作FM 0.00189449/0.00348304/0.00329536，aug动作FM 0.07706744/0.03811608/0.02931073。终点clean/aug动作loss比匹配无对齐高2.16%/0.61%。历史S-VAM seed0的6000→8000未来语义MSE 0.262155→0.241483，几何0.464142→0.439794，仍有7.89%/5.25%改善，尚无充分平台期证据。

曲线入口：[5000验证](../../v6/figures/adequacy_validation_loss.png)、[Theia与S-VAM验证](../20261108_completed/alignment_loss_curves.png)、[5000原始训练](../../v6/figures/adequacy_training_loss.png)、[Theia原始训练](../../v11/evaluation/figures/training_completed2000.png)。连线仅连接实测点；固定train probes不等于每步训练loss；不同教师的loss不直接排名。

决定：不自动延长当前Theia配方。18/30仅比匹配无对齐多1例光照，该例自一致性也成功，未超过19/30对照。暂缓扩大S-VAM/随机头分支：没有宣布蒸馏收敛，但旧S-VAM native5/10、重复预测当前6/10、未来倒序7/10，没有观察到native未来分支净控制收益。保留“表示拟合有进展，控制转化未确认”，不因loss下降直接启动大规模续训。

另一个已授权v12动作读出一致性实验当前快照：{"memory_consistency": {"status": "completed", "committed_trials": 30}, "action_readout_consistency": {"status": "running", "committed_trials": 13}}。6870164仍运行、6870165等待；不将未齐的60条结果算为完成或拿局部成功率选配置。原2000步训练6869745为预算CANCELLED，固定1000步匹配比较独立于本表。旧latest报告中的“无排队作业”是当时快照，本段为更新。
