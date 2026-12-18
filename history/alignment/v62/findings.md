# 冻结CLIP教师的CSA空间读出：真实CPU结果

UTC 2026-11-16T14:15:45.282770+00:00：CPU7113404 COMPLETED245秒；同40张clean训练图、10 episodes/10任务、20窗口、相同原任务文字向量和processor/温度。全部5图板已AI查看，人类0。无策略训练或新rollout。

实现复用相同CLIP-L14权重，只修改教师最后一层attention为官方CSA算子：softmax(QQᵀ/√d)+softmax(KKᵀ/√d)，保留residual和MLP。严格遵循发布代码的两项相加，row mass为2，不擅自取平均。没有新增训练参数、下载新模型或修改Cosmos。

| CPU正确性，全部40图 | 实际最大误差 |
|---|---:|
| 手写原native最后block相对RMS | 1.49529498e-07 |
| 原CLIP空间图与既有control最大绝对差 | 0 |
| CSA算子与固定官方function相对RMS | 0 |
| CSA row mass与2最大差 | 5.96046448e-07 |

这些是CPU FP32、batch1固定40图的教师算子/读出检查；GPU精度、实际策略梯度、保存恢复及闭环控制尚待运行，不能扩大成那些检查已经通过。

| 视角 | 原生CLS正确指令第一 | 原直接patch第一 | CSA平均patch第一 | CSA raw TV距uniform |
|---|---|---|---|---|
| 外部 | 6/20 | 4/20 | 2/20 | 0.1307 |
| 腕部 | 6/20 | 4/20 | 3/20 | 0.0935 |

CSA并没有提高完整任务的平均patch指令排名：合计5/40，原直接patch为8/40。此读出平均掉空间，单图也不能决定某些完整动作指令，因而不能把它当作物体定位或policy准确率；同样不能隐去其下降。

定性空间图有具体改善：e249/f58,f173外部的杯子/盘子从低分变成较高分；e168/f151外部杯子及腕部巧克力包装更明显；e20/f89,f270的moka pots、e171/f65,f195的basket/container更突出。全部固定颜色范围0..3/196，没有按图拉伸或选择更好看的案例。

反例完整保留：部分腕部近夹爪物体仍弱；e372/f66,f193的book/caddy仍没有可靠高分；多物体任务可能只强调容器或相似包装，尚无GT物体mask/人类标注来量化正确性。这些图只支持部分空间信号更合理，不证明鲁棒性提升或教师已经全面可靠。

**下一步决定：只准入该候选的GPU接口/梯度正确性检查，主训练尚未启动。** 候选采用原始任务cosine形成的CSA空间目标作为预定主读出；减去其他任务的contrast只作诊断，不一起改prompt、温度、头、层或学习率。若GPU检查通过，按原native action与videoLoRA结构、同C0/clean数据/预算及匹配uniform对照开展全数据试验，不挑选这40图中的成功任务训练，也不以已暴露OOD调参。

这是官方CSA核心在当前HuggingFace CLIP-L14上的适配：保留原完整任务文本、224 single crop，没有官方分类词表/多prompt ensemble、sliding crops或PAMR。不能称SCLIP完整benchmark复现。官方算子参考逐图与本实现相同；没有将教师修改说成原策略代码错误。

43.658秒是native前向、CSA重算及独立参考检查的合计CPU时间；整个作业245秒含载入/哈希/Shared扫描/视频/作图，不作为在线策略延迟。新增GPU/策略更新/rollout/原cache写入0。当前Shared完整扫描373,140,470,784B/400GB；本CPU阶段20MB输出包含于v61共1.8GB资产/诊断预留，原条件在途预测393.602GB，不是未来实测峰值。

[全部40行与误差](results/measurements.csv) · [完整终审](results/summary.json) · [5图和查看记录](visual_review.json) · [固定协议](plan.json) · [官方SCLIP源码](https://github.com/wangf3014/SCLIP/blob/3608360267b6130c1ef18090d7289f17c771cb90/clip/model.py) · [原论文](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03178.pdf)
