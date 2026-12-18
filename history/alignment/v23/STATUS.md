# v23 当前状态 · 已退出研究主线

2026-11-11 按用户要求撤下针对评测扰动设计的训练路线。本版本相关策略权重已删除。v14 的光度增强对照权重作为历史参考保留。v28 和 v31 原为只读诊断，无新增策略权重。历史结果、日志、录像和冻结源码快照保留用于审计。

[清理范围与实际执行记录](/path/to/Conv_AI/alignment/cleanup_20261111/README.md) · [当前视觉编码器对齐入口](/path/to/Conv_AI/alignment/VISUAL_ENCODER_ALIGNMENT.md)

以下保留旧状态快照。

---

v23已全部完成并终审，结果负向：clean9/10、OOD18/30（光照8/10、背景5/10、传感器5/10）；均匀Memory10/10、23/30，无对齐增强9/10、24/30。相对均匀无OOD新增成功、5新增失败，clean另少1成功；两项预先扩seed门槛均未通过。当前加权／时间再均衡配置不续训或扩seed，整体目标仍active，尚未接近clean。

[完整负结果及账本](/path/to/Conv_AI/alignment/v23/completed_findings.md)；[实时证据状态](/path/to/Conv_AI/alignment/v23/current_state.json)；[逐案例表](/path/to/Conv_AI/alignment/v23/evaluation/by_case.csv)。全部40新增rollout＋80参考终审有效，基础设施错误0，13失败全部真实520步。

5,000独立C0训练及336参数／optimizer／RNG／原生动作恢复通过；308训练episode／1987窗口全覆盖、71验证episode无交叉。142窗口的原20窗口313项scalar全部精确复现。完整学习曲线、最终只读梯度、控制图与修正版142图均AI查看；全部40三模型固定抽帧已实际分8批AI审阅，445可用帧格／600请求格。人类0，完整视频播放0；原图、原源码与失败记录均保留。

本轮新增GPU总11803秒（3.2786小时），smoke407＋train7930＋40闭环2244＋142验证354＋只读诊断868；旧参考不重计。GPU软小时上限已取消，仍遵守真实Slurm与文件系统限制。

下一项先检查同噪声／同时间的clean-aug动作输出一致性接口，保留native head、C0和数据，下一策略训练尚未启动。不重开已失败的权重配置，不使用v3final或140预留调参。
