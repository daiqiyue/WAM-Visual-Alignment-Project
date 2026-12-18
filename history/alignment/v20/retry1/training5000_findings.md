# v20：5,000步训练和恢复已实际完成，闭环评测运行中

时间：2026-11-10T03:36:38.190810+00:00。GPU6911229实际COMPLETED/10,120秒，CPU6911230实际COMPLETED/90秒并通过；曲线CPU6911393实际COMPLETED/22秒，2张图已由AI实际查看、人类审阅0。

这是将moving-clean目标换成固定C0目标的Memory对照，不是S-VAM蒸馏或新Theia训练。保留原动作DiT、视频/动作LoRA与八个深度reader；336可训练张量独立从同一C0开始。训练仍为clean/增广动作FM、原未来视频FM和0.1记忆对齐，当前RGB/指令加未来高斯slot进入策略；真实未来仅作原视频loss标签。C0参考仅用于训练，不额外增加推理教师或projector。发布C0见过libero_all，后训练仅LIBERO-10。

两组均有5,000次动作优化更新，覆盖308训练episode、1,987个独立窗口；4878次视频更新，其余按原mask协议跳过无效未来的视频loss。梯度范数超过1：基线813次、新方法809次，不能将两者差异解释为裁剪导致性能变化。绘图CSV共10,000行是旧5,000行复用＋新5,000行，并非新模型训练10,000步。

336张量、完整optimizer/RNG恢复、所有loss与增广复现、原生动作精确重复均通过；所有固定C0 RAM锚点稳定，推理关闭训练参考flag后动作仍精确一致。

## 原20窗口/10episode的共同验证

| 指标 | Moving-clean Memory | Fixed-C0 Memory | 相对差异 |
|---|---:|---:|---:|
| Clean action FM | 0.02452222 | 0.02457837 | +0.229% |
| Photometric action FM | 0.05397689 | 0.05462340 | +1.198% |
| Official optical action FM | 0.04359698 | 0.04448582 | +2.039% |
| Background action FM | 0.26009913 | 0.26729430 | +2.766% |
| Video FM | 0.12197309 | 0.12193906 | -0.028% |
| OWN-clean memory relative MSE | 0.05714532 | 0.06800931 | +19.011% |

所有指标越低越好。共同动作与视频曲线几乎重叠，新模型的光学/背景动作loss略高。OWN-clean指标衡量相对学生自身clean记忆的一致性；它与固定C0目标不是同一目标，不能把两种训练loss直接当作质量排名。

固定C0光学目标：新模型 **0.07981609**，比自身初始化低 **17.77%**，比3,500步低 **2.03%**。旧模型相同冻结参考的实际5,000步诊断为 **0.08216644**，新模型低 **2.86%**。旧冻结参考只有0/1,000/5,000实际点，其他点未测；图中连接线不代表额外测量。

后期验证仍缓慢改善，不能确认已进入平台期；但也没有依据只因loss下降就自动延长训练。下一步决定等待实际闭环控制证据。原20曲线与全部71episode/142窗口端点补测分开，不混不同数据集合的均值。

## Checkpoint、费用与后续

锁定checkpoint：`/path/to/Conv_AI/alignment/v20/retry1/outputs/fixed_C0_5000_attempt0/native_official_memory/seed0/step_05000_locked.pt`；实际共享位置：`/path/to/shared/checkpoints/cosmos_visual_alignment/alignment/v20/retry1/outputs/fixed_C0_5000_attempt0/native_official_memory/seed0/step_05000_locked.pt`。SHA256：`0c4e8730341ef08290d425744fe6c7dfba316561eba5e17236d61e90098354bb`。模型/配置/协议不再按当前新结果选择或修改。

原生闭环GPU6914966/67/68/69已启动，分别执行10案例；CPU6914970最终核验40新＋40旧配对。新模型142只读验证GPU6914975/CPU6914976已启动；配对CPU汇总6915020等待其通过。CPU调度6914481曾因旧作业号超出MinJobAge300秒而提交失败，原记录保留，修复仅调整CPU依赖，所有方法/指标/案例源不变。

已完成GPU费用：模型smoke/首故障1,266＋本完整训练10,120＋原生验证缓存1,001＋旧端点142补测541＝**12,928秒**。五个运行GPU的最终费用尚未填写。v3final不重跑，140预留不运行，旧结果不覆盖。

当前未终审任何新增闭环rollout，成功率保持空；固定C0目标学得稍好并不证明OOD控制改善。

验证曲线：

![原20窗口实际验证曲线](/path/to/shared/assets/cosmos_visual_alignment/figures/v20_fixed_C0_target/learning5000_CPU_6911393/validation_losses.png)

训练曲线保留所有原始点和100更新均值：

![训练曲线](/path/to/shared/assets/cosmos_visual_alignment/figures/v20_fixed_C0_target/learning5000_CPU_6911393/training_losses.png)
