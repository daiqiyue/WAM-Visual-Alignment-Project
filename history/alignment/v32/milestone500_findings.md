# v32 实测500步：目标误差下降，尚无额外控制收益证据

CPU6961732实际完成17秒，三张图已实际AI查看（人类审阅0）。原GPU6961324继续RUNNING；本次仅读取已经保存的500步验证／checkpoint和原始日志，0新增GPU测量／rollout。

前500次访问覆盖308个训练episode与500个不同窗口：背景254、官方外部光学246。与增强、Uniform Memory、v30三个对照的全部前缀sample／task／episode／augmentation和video-valid pattern完全相同；原20验证窗口身份相同。全5000计划仍为原308训练episode／1987合格窗口，独立验证71episode不动。

| 公共验证损失 | 新目标v32 | 相对增强 | 相对Memory | 相对v30 |
|---|---:|---:|---:|---:|
| clean动作FM | 0.034976 | +0.047% | +1.000% | +0.222% |
| 背景动作FM | 0.474846 | −0.143% | +0.977% | +0.304% |
| 光学动作FM | 0.071134 | −0.584% | +1.391% | +0.679% |
| 视频FM | 0.211900 | +0.145% | −0.002% | +0.002% |

值越低误差越小。相对增强差异很小，相对Memory的动作损失仍更高；没有一致离线优势，不能将这些差异称为OOD成功率改善。全部12项比较保留在原始JSON。

| 示范动作终点验证MSE | C0 | 500步 | 变化 |
|---|---:|---:|---:|
| clean | 0.007357 | 0.006693 | −9.03% |
| photometric | 0.024809 | 0.022948 | −7.50% |
| background | 0.129837 | 0.116221 | −10.49% |
| official optical | 0.024215 | 0.015317 | −36.75% |

这是整个训练系统在固定20验证窗口／10个episode上的进展，不能从中分离主FM和新增辅助目标的贡献。旧基线没有对应expert endpoint MSE，明确为unavailable，不从旧self-consistency或FM推算。每条曲线目前只有0／500两个实测点，连接线只辅助阅读，中间未测；无法判断平台或收敛。训练raw图保留全部500点和大spikes；损失与梯度范数均有限，健康记录单独保存。

日志同时保留旧的moving-clean诊断；真实优化的目标是示范动作标签MSE，参见`LOSS_FIELDS.md`。验证`mean_alignment_loss`不是此优化目标。真实未来动作标签只进训练loss，不进原生四步采样或部署策略输入；推理协议不变。

继续同一独立C0的固定5000，不改λ／head／LR，不据中期曲线选checkpoint、重启或扩大seed。500步观察器自然完成，1000步只读观察器已启动，仍待实际保存后才提交CPU图。40新开发闭环、142窗口验证和全部40案例的四模型固定录像审阅都等待实际5000终审；没有新成功率，旧v30为10/10 clean、22/30 OOD，匹配增强为9/10、24/30。旧正式3278与140预留不动，目标尚未达到。

图：`monitoring1/evidence/milestone00500/validation_common.png`、`expert_target_validation.png`、`training_prefix_raw.png`。证据：同目录`admission.json`、`actual_AI_figure_review.json`、`actual_prefix500_health.json`与`recorded_points.json`。
