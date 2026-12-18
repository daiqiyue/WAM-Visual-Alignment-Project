# 当前进度

更新UTC：2026-11-18T17:05:38.260458+00:00。目标尚未达到；不新增训练。

- 固定7500模型完整clean已完成：none/current/future各20/20（100%），GPU/CPU独立核验。
- 独立有效结果280/420，其中OOD220/360；尚未全量比较，不以不平衡的部分数据判断收益。
- 原13项OOD作业继续；3项首帧guard失败均0策略动作，物理状态逐位一致，具体图像/proprio/指令差异原日志未保存，不能虚构根因。原记录已归档，精确guard不放宽。
- CPU7159894真实观察/随机数/原断言测试通过；3项受控恢复7160049/7160050/7160051及原节点零动作诊断7160048已提交，当前排队，不计运行/完成。
- 新仅评测控制器7160052运行，最终配对CPU7160053仅afterok全420成功；旧afterany分析提前失败的日志保留，未产生假结果。原10000训练段保存/恢复已核验，训练继续暂停。

[恢复证据与状态](alignment/v80_recovery_7159498/findings.md) · [完整clean结果](alignment/v80_native7500_evaluation/clean_completed_findings.md) · [最新独立进度](alignment/v80_native7500_evaluation/progress_audit/latest.json)。

一个训练seed、已暴露Long/LIBERO10开发子集，非完整Plus/未见final。C0见过libero_all，后训练只用cleanLIBERO10；旧正式结果/权重不改写，Shared≤400GB。
