# 实际CLIP对照：同40张clean图已完成

UTC 2026-11-16T14:08:07.082123+00:00：CPU7112945 COMPLETED241秒，303,179,776个冻结视觉参数严格载入；旧格式position_ids与当前常量buffer逐值一致。40图/5图板已AI查看、人类0。

| 视角 | 实际CLIP原生CLS | 实际CLIP直接patch | Theia预测patch |
|---|---|---|---|
| 外部 | 6/20 | 4/20 | 2/20 |
| 腕部 | 6/20 | 4/20 | 3/20 |

这里只衡量10条完整指令的相似度排名，不是policy成功率、语义准确率或定位准确率。单图不能唯一决定部分任务，40个图像相互相关；不能当40个独立示范计算显著性。CLS与patch是不同读出，也不能据此宣称基础模型排名。

实际CLIP的CLS合计12/40次正确指令第一，patch8/40，Theia预测patch5/40。实际CLIP的raw TV外部0.2073、腕部0.1600，虽然比Theia更尖锐，却仍多处杯子/盘子/书本或caddy低分、桌面或无关杯子高分。不能把尖锐/非uniform当作正确目标区域。部分局部较高值也保留，未标GT物体mask。

实际CLIP也出现错误空间高分，因此不能把问题唯一归因于Theia translator。对照同时包括各自encoder和固定processor差异，不是纯translator参数消融；没有证明Theia或CLIP整体无用。

**决定：不把当前patch→文字启发式直接用于策略训练。** 后继只检查SCLIP的CSA空间读出修正：同一CLIP权重、同40 clean图、同文字向量/processor/温度，保留native重建与官方operator数值检查；不修改Cosmos、动作头、数据、学习率或policy loss。

图像级语义与dense空间定位的差别已有原论文讨论，现象相似不能代替本项目根因证明：[SCLIP](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03178.pdf)、[CLIP Surgery](https://arxiv.org/abs/2304.05653)。

实际图像encoder40次前向共39.006CPU秒；241秒作业包含导入、模型/数据校验、Shared扫描和作图，不冒充推理延迟。新增GPU/策略更新/rollout/旧cache写入均0。模型文件复用，仅新增316B固定processor配置。CPU FP32不冒充GPU BF16等价。Shared扫描373,134,154,752B/400GB。

[全部40行](results/measurements.csv) · [数值与来源](results/summary.json) · [完整图板查看记录](visual_review.json) · [CSA后继](../../v62/plan.json)
