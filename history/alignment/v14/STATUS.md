# v14 当前状态 · 已退出研究主线

2026-11-11 按用户要求撤下针对评测扰动设计的训练路线。本版本相关策略权重已删除。v14 的光度增强对照权重作为历史参考保留。v28 和 v31 原为只读诊断，无新增策略权重。历史结果、日志、录像和冻结源码快照保留用于审计。

[清理范围与实际执行记录](/path/to/Conv_AI/alignment/cleanup_20261111/README.md) · [当前视觉编码器对齐入口](/path/to/Conv_AI/alignment/VISUAL_ENCODER_ALIGNMENT.md)

以下保留旧状态快照。

---

# v14已完成：三模型、120有效开发rollout，未获可信OOD收益

核实UTC：2026-11-09T07:17:48.781187+00:00。全部三模型独立共同C0/seed0、固定2000步训练和CPU终审完成。原C0见过libero_all；本轮后训练只使用LIBERO-10。

| 设置 | Clean | OOD | 光照 | 背景 | 传感器 |
|---|---:|---:|---:|---:|---:|
| 光度增强无对齐 | 10/10 | 19/30 | 9/10 | 6/10 | 4/10 |
| 背景增强无对齐 | 9/10 | 18/30 | 9/10 | 5/10 | 4/10 |
| 背景增强＋读取对齐 | 9/10 | 17/30 | 9/10 | 5/10 | 3/10 |

背景增强相对光度基线OOD净−1，描述性任务区间[−13.33,+6.67]pp；额外对齐相对同背景基线净−1，区间[−16.67,+10]pp；对齐相对最强光度基线没有任何新增OOD成功，失去011/025。不能将辅助/动作loss下降说成控制收益，也不能靠降低clean缩小差距宣称接近clean。

全部120有效case与120组比较/40共同起点的物理、输入、counter/cache/RNG/action契约通过；0基础设施错误、无重跑有效失败，38个真实520步失败。这是单seed已暴露开发子集，不是完整LIBERO-Plus或新正式测试。

三组实际训练各308示范/1987唯一窗口；独立验证20窗口/10示范，原308/71划分保留。全部336张量/优化器有限、全部参数与loss恢复、native重复推理及各自评测权重精确加载通过。六个500/1000中间checkpoint哈希在2k后保持不变。

训练/缓存/评测实际GPU秒：12325（含唯一smoke1033）/4704/4513，共21542秒=5.9839GPU小时。此前独立资格/渲染诊断及旧cohort费用另保留；这不是整个项目总成本。用户GPU小时上限为空，实际PACE和硬容量约束保留。

原CPU6888965在任何GPU提交前取消，196源调度修订使模型就绪后评测与剩余冻结训练重叠；训练、40案例/模型与RNG没有改变。GPU6889756/6889471/6889472全部COMPLETED；CPU全组终审6889758完成6秒，中文报告/图CPU6889779完成33秒。

入口：[completed_findings.md](completed_findings.md)、evaluation_overlap/summary.json、by_case.csv、paired_cases.csv、success_rates.csv。曲线：monitoring/training_terminal_20261109/；成功率图：共享assets/figures/v14_completed_development/results120_20261109/。固定录像与有限AI观察：video_source_findings.md、evaluation_overlap/video_review_index.md；没有编造人类审阅。

下一步只补齐native光度＋同一读取对齐的缺失控制（../v15/factorial_plan.json），仍从独立C0、λ0.1、LR1e-5、2000步与40旧开发案例；新训练尚未运行，不续训v14、不启动三seed正式实验。全局目标未达，保持active。v3/v4旧正式结果与协议未改，v3final和保留测试没有用于本轮调参。
