# v18：固定5000步的四设置开发比较

| 设置 | Clean | OOD | Light | Background | Sensor |
|---|---:|---:|---:|---:|---:|
| Augmentation only | 10/10 (100.0%) | 18/30 (60.0%) | 8/10 (80.0%) | 6/10 (60.0%) | 4/10 (40.0%) |
| + Memory | 9/10 (90.0%) | 21/30 (70.0%) | 9/10 (90.0%) | 6/10 (60.0%) | 6/10 (60.0%) |
| + Theia | 10/10 (100.0%) | 18/30 (60.0%) | 8/10 (80.0%) | 5/10 (50.0%) | 5/10 (50.0%) |
| + Memory + Theia | 10/10 (100.0%) | 20/30 (66.7%) | 8/10 (80.0%) | 6/10 (60.0%) | 6/10 (60.0%) |

Single seed, exposed40 cases/10 task-init groups, known augmentation families; not full LIBERO-Plus or unseen state/family proof. Extra projector participates in shared gradient clip. No single-loss causal or significance claim. Scheduling changed only; all original cases/RNG rules unchanged.

发布C0见过libero_all；本轮后训练只用LIBERO-10。原action DiT和8个残差深度reader、LoRA结构保留。Theia目标仅为当前两相机patch，监督动作实际读取的H17当前位置；这是当前语义监督改编，不称完整AGRA或S-VAM复现。训练用预测头恢复后移除，执行不运行Theia。

80新执行分8个10-case作业，另80旧参考未重跑；不是增加到八个seed。相同起点和随机规则配对，轨迹在执行后自然分歧。每任务／类别只有一个case，不能把1/1当稳定成功率。类别各10例，因此此处OOD micro与三类macro相同。

| 对比 | 分组 | 差值pp | gains | losses |
|---|---|---:|---|---|
| Theia_without_memory | Clean | +0.00 | none | none |
| Theia_without_memory | OOD | +0.00 | plus_case029 | plus_case007 |
| Theia_without_memory | Light | +0.00 | none | none |
| Theia_without_memory | Background | -10.00 | none | plus_case007 |
| Theia_without_memory | Sensor | +10.00 | plus_case029 | none |
| Theia_with_memory | Clean | +10.00 | clean_case009 | none |
| Theia_with_memory | OOD | -3.33 | plus_case013, plus_case029 | plus_case007, plus_case018, plus_case020 |
| Theia_with_memory | Light | -10.00 | none | plus_case018 |
| Theia_with_memory | Background | +0.00 | plus_case013 | plus_case007 |
| Theia_with_memory | Sensor | +0.00 | plus_case029 | plus_case020 |
| Memory_without_Theia | Clean | -10.00 | none | clean_case009 |
| Memory_without_Theia | OOD | +10.00 | plus_case018, plus_case020, plus_case026 | none |
| Memory_without_Theia | Light | +10.00 | plus_case018 | none |
| Memory_without_Theia | Background | +0.00 | none | none |
| Memory_without_Theia | Sensor | +20.00 | plus_case020, plus_case026 | none |
| Memory_with_Theia | Clean | +0.00 | none | none |
| Memory_with_Theia | OOD | +6.67 | plus_case013, plus_case026 | none |
| Memory_with_Theia | Light | +0.00 | none | none |
| Memory_with_Theia | Background | +10.00 | plus_case013 | none |
| Memory_with_Theia | Sensor | +10.00 | plus_case026 | none |

共同OOD失败：plus_case002, plus_case014, plus_case019, plus_case022, plus_case023, plus_case027, plus_case028。全部case／任务／Plus编号／扰动suffix／视频路径见by_case.csv；全部配对方向均保留。表内44次策略失败均真实520步上限。

原生策略未新增计时包装，所以只报告各实际分片的延迟中位数，不以中位数平均冒充整体中位数。推理成本／显存见inference_per_shard.csv。

本轮v18已完成GPU时间合计22883秒；17个实际GPU作业各计一次，其中包含分组顺序初始化探针（无策略动作）。旧v16的19050秒单列。CPU分析不计GPU时间。

固定5000，不根据新开发成绩挑checkpoint。v3 final保持原状、140预留未执行，不根据此脚本自动续训或宣称目标达成。

![Success rates](/path/to/shared/assets/cosmos_visual_alignment/figures/v18_current_theia/completed_seed0_sharded/CPU_6906371/success_rates.png)

![All cases](/path/to/shared/assets/cosmos_visual_alignment/figures/v18_current_theia/completed_seed0_sharded/CPU_6906371/all_case_outcomes.png)
