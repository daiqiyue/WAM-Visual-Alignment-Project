# v18 当前状态 · 已退出研究主线

2026-11-11 按用户要求撤下针对评测扰动设计的训练路线。本版本相关策略权重已删除。v14 的光度增强对照权重作为历史参考保留。v28 和 v31 原为只读诊断，无新增策略权重。历史结果、日志、录像和冻结源码快照保留用于审计。

[清理范围与实际执行记录](/path/to/Conv_AI/alignment/cleanup_20261111/README.md) · [当前视觉编码器对齐入口](/path/to/Conv_AI/alignment/VISUAL_ENCODER_ALIGNMENT.md)

以下保留旧状态快照。

---

v18补充诊断也已完成：GPU6907160/550秒、CPU6907161/15秒通过，160原指标精确重现。费用含失败271秒合计23704GPU秒，原cohort表22883不改。见diagnostic_completed_findings.md。下一v19仅Theia权重/10，独立C0，旧结果不改；入口../v19/README.md。以下早先running条目为历史快照。

# v18 当前入口：两完整训练和80条新评测已完成

更新：2026-11-09T20:40:07.038754+00:00。本轮完成，整个目标尚未达成。

| 设置 | Clean | OOD |
|---|---:|---:|
| 增强对照（旧v16 seed0复用） | 10/10 | 18/30 |
| Memory（旧v16 seed0复用） | 9/10 | 21/30 |
| Theia当前语义（新） | 10/10 | 18/30 |
| Memory＋Theia（新） | 10/10 | 20/30 |

80新＋80旧逐case审计实际通过，八组GPU和CPU6906371都成功退出。Theia-only净OOD变化0；组合相对Memory净−1/30，但修复一个clean。无额外OOD净收益证据，不能从语义loss下降或背景action loss下降约20%推断成功率提升；也不外推为语义／未来表示完全无用。一个training seed、40暴露开发case／10个task-init组，不称完整LIBERO-Plus或未见家族／状态证明。原v17三seedMemory有限正信号仍保留，不冒充新Theia三seed。

完整入口：completed_findings.md、evaluation_sharded/summary.json、by_case.csv、paired_cases.csv、success_rates.csv。真实最终训练曲线与20000原始记录（10000新＋10000旧）见training5000_findings.md及monitoring/actual_05000/。四个PNG已由AI实际查看，human reviews为0。

所有新模型独立C0、固定5000动作更新，全部340参数／optimizer／RNG／下一步loss恢复及native重复推理通过；最终5000实际移除loss head并推理8组均通过。发布C0见过libero_all，后训练只用LIBERO-10；Theia是当前两相机patch监督，只进入loss，执行没有外部teacher。future Gaussian位置、原video/action FM、原action DiT及8残差reader／LoRA保留，不称完整AGRA或S-VAM复现。

主cohort17GPU作业实际合计22883秒（6.3564GPU小时），旧v16参考19050秒另列。全部有效表44次策略失败中22为新、22为旧，均真实520步上限；有效表基础设施错误0，不重跑策略失败。八组仅并行调度，不增加trial；分组前40初始RGB／物理状态实际精确通过，原策略／RNG逻辑未改。

当前只读机制诊断revision2：CPU6907159实读20个原稀疏索引及增强缓存，成功后才运行GPU6907160；CPU6907161待终审。两个新模型C0及5000、同20验证窗口／10episode，不训练、不新增rollout、不重跑旧控制、不落盘hidden states。首诊断GPU6906839因本诊断局部／全局索引误配失败271秒；revision1 CPU6907021因系统Python缺torch失败15CPU秒，后续GPU未运行并取消。两次错误只影响新诊断，原训练／验证／80新rollout不受影响。revision2只修CPU环境入口，沿用原索引、随机种子和完全相同指标。成本独立supplement，旧17作业主表22883GPU秒不改。

下一步先读动作实际memory的尺度／漂移诊断，再只选一项有依据的变化。当前设置不自动扩三个seed，不加50k蒸馏或10k/20k动作续训。v3 final原样保留、不重跑；140预留不运行。用户GPU小时软上限已取消，实际Slurm和文件系统限制保留。

新权威状态：continuation_cohort_completed_diagnostic_running.json。上轮完整文档保留在documentation_history/before_completed80_20261109T202414Z。
