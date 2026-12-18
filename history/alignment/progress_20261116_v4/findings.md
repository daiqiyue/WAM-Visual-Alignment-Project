# 最新执行状态（UTC 2026-11-16T15:16:17.012375+00:00）

三种原定clean-only新方法已完成独立20k训练、各140开发评测及相机补测，没有稳定OOD净收益：[完整三方法结果](../THREE_CLEAN_ALIGNMENT_RESULTS.md) · [相机补充](../three_methods_camera_review_20261116_v1/findings.md)。不重复原训练/正式评测。

动作必经P的两组50k均GPU/CPU完成；142窗动作验证无对齐0.07561760、Theia0.07590611（Theia略高0.382%），Theia辅助loss0.515838。全80开发闭环已提交，首20完成，后60尚在运行，不报告部分成功率。[真实50k曲线](../v46/learning_at50000/curves.png)。DINOv3已完成20k/308episodes/17788windows，动作FM0.004293803、辅助loss0.129393；首批评测锁不接受名称数字而在任何策略动作前FAILED190GPU秒，保留错误后只修复独立执行层，7114921/7114922已提交。[恢复入口](../v51/recovery_claim_digit_v1/README.md)。v56两组10k完整核验、15k运行，20k/新闭环尚未完成。

任务相关CLIP空间教师已完成三个固定40图CPU对照，保存全部正负案例；CSA核心端口精确匹配官方算子，但不是完整SCLIP复现。[真实CPU诊断](../v62/findings.md)。只读GPU原尝试因KL目标缺batch维失败489GPU秒（40CPU/GPU标签比较已通过）；CPU40真实标签回归完成，独立修复GPU7114895运行、核验7114896待执行。新方法尚无优化器更新/控制结果，不将热图或梯度当作OOD收益。[执行入口](../v63/README.md)。

整个Shared目录本次成功实测373,446,642,688B（373.447GB）/400GB；包含固定在途、已获取CLIP权重和新小型检查/CPU整理的条件预测393.662GB，不是实测峰值保证。所有资产/权重/图表/视频在Shared，代码/小报告在personal；保存前继续核对硬上限，不删除旧结果。仅clean LIBERO10后训练308train/71episode-levelval；C0发布前见过libero_all，Plus只用于对应Long的已暴露开发子集。项目改善目标仍未达到。以下保留历史快照。

---

[状态证据](progress.json)
