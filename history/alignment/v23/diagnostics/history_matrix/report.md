# 九个已完成5,000步模型的共同失败：只读CPU诊断

Nine adaptively developed seed0 models are neither independent seeds nor a prespecified method leaderboard. Intersection is a historical diagnostic, not an achievable oracle policy, proof of impossibility, or future-test result. Different augmentation/teachers/modules prevent single-loss causal ranking. Prior strict action/RNG audits reused; this CPU step checks source hashes, metadata and canonical starts, not new policy execution.

实际360条原记录／40案例；起点RGB、proprio、指令和物理状态全部匹配v21 canonical：True。
没有新增训练或rollout；旧严格报告的动作／RNG审计只读复用。

| Setting | Clean | OOD | Light | Background | Sensor |
|---|---:|---:|---:|---:|---:|
| v16 Aug | 10/10 | 18/30 | 8/10 | 6/10 | 4/10 |
| v16 Memory | 9/10 | 21/30 | 9/10 | 6/10 | 6/10 |
| v18 Theia | 10/10 | 18/30 | 8/10 | 5/10 | 5/10 |
| v18 Mem+Theia | 10/10 | 20/30 | 8/10 | 6/10 | 6/10 |
| v19 Low Theia | 10/10 | 17/30 | 7/10 | 5/10 | 5/10 |
| v20 Fixed C0 | 10/10 | 18/30 | 9/10 | 4/10 | 5/10 |
| v21 BG Aug | 9/10 | 24/30 | 9/10 | 6/10 | 9/10 |
| v21 BG Memory | 10/10 | 23/30 | 9/10 | 7/10 | 7/10 |
| v22 Weighted | 10/10 | 20/30 | 8/10 | 6/10 | 6/10 |

全部9模型共同OOD失败：['plus_case019', 'plus_case022', 'plus_case027', 'plus_case028']。
全部9模型共同OOD成功：['plus_case000', 'plus_case003', 'plus_case004', 'plus_case005', 'plus_case006', 'plus_case008', 'plus_case010', 'plus_case011', 'plus_case012', 'plus_case015', 'plus_case016', 'plus_case017', 'plus_case021', 'plus_case024']。
共同失败只能说明这9个已有模型尚未解决，不能称任务不可解。跨方法不同训练增强、辅助教师／模块和多轮开发差异必须保留，不能把最高分当成经新测试确认的泛化成绩。
v23新的时间均衡模型仍在训练，未进入此表；以后不得改写这次固定9模型快照。
图表：/path/to/shared/assets/cosmos_visual_alignment/figures/v23_time_balanced_weighting/history_matrix_CPU_6928862。

补充实际解释：共同失败为task6背景table_18（019）、task7背景table_28（022）、task9光照light_10（027）和背景tb_9（028）。这些案例都涉及多物体或多阶段任务，但其他多物体任务也常成功，不能据此认定长时序是主要原因。

不能把task9所有OOD说成“所有历史模型都失败”：glass_blur10的029在v18 Theia及Memory+Theia都成功；其总体OOD却只有18/30和20/30，没有因此优于匹配均匀Memory21/30。这里是已有结果的局部差异，尚不支持恢复大规模Theia训练。

以上全40×9图已实际AI查看，入口AI_image_review.json；无人类／完整视频审阅。原summary的pending是生成时快照，后续审阅见独立sidecar，不改写原始数值。v23继续按已锁定协议训练，不据此改教师、head或lambda。
