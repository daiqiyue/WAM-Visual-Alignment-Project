# 已有梯度审计复用：不新增 GPU 诊断

CPU整理时间：20261111T142951Z。读取已有原始CSV、两端点终审与无更新证明，未运行模型前向、训练或rollout；来源哈希保存在 `alignment/v30/evidence/existing_gradient_evidence_20261111T142951Z.json`。

原v23五模型、三公式的300行汇总仍全部保留。下表只复述已经训练的三个Memory设置及各自实际训练公式；每个分支10个固定训练窗口。主参照为半clean/半aug动作FM加可用视频FM，参数组为video LoRA与readers合并的共享表示。

| 已训练设置 | 输入分支 | cosine中位数 | 负dot窗口 | 辅助/主梯度范数中位数 |
|---|---|---:|---:|---:|
| v21_uniform / uniform | native_support_surface_background | +0.000862 | 5/10 | 15.5295% |
| v21_uniform / uniform | official_external_optical | -0.044901 | 7/10 | 3.6082% |
| v22_global / global | native_support_surface_background | -0.001187 | 5/10 | 14.0797% |
| v22_global / global | official_external_optical | -0.050451 | 7/10 | 4.3766% |
| v23_balanced / time_balanced | native_support_surface_background | -0.000036 | 5/10 | 10.5522% |
| v23_balanced / time_balanced | official_external_optical | -0.047034 | 7/10 | 3.5637% |

背景方向近正交，光学轻度负相关；这些实测不支持把普遍严重梯度冲突当作已确定的控制瓶颈，也不据此启动PCGrad。原始所有窗口、反事实公式和零范数定义仍由旧协议保存。

v25 DANN的500与5,000步也已测完，并非README历史快照中的“终点未运行”。以下是同20个独立验证窗口/10个episode、两个固定扰动探针；每端点40对不是40个独立示范。

| Probe | Video辅助/(动作+视频)范数：500步 | 5,000步 | 5,000步cosine |
|---|---:|---:|---:|
| background | 4.284% | 22.920% | -0.042541 |
| official_optical | 11.359% | 45.068% | -0.052790 |

已有DANN结果说明辅助/主梯度比例会随训练变化，不能因早期小就无限增大权重。cosine为clip和AdamW之前的局部统计；两端点参数不同，既不是优化器实际步的归因，也不是控制退化的因果证明。

这些是Memory或域判别目标，不能用其数字替代v29/v30采样动作目标的方向测量。当前不新增通用诊断，不修改v30的教师、动作头、层、学习率、λ、精度或数据；先完成既定5,000步及40个开发闭环案例，再根据真实控制结果判断是否存在值得补测的具体缺口。

旧证据入口：`alignment/v23/diagnostics/gradient_contract/combined_findings.md`；`alignment/v25/gradient_audit1/evidence/checkpoint_pair00500_05000/report.md`。本次不重复计费旧GPU耗时，不产生新成功率。v3历史3278条正式评测已完成，本次没有重跑或改写；预留140仍未运行。目标仍未达到。
