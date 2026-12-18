# 任务文字相关性教师：40张clean图已实际完成

UTC 2026-11-16T13:46:54.989603+00:00：CPU7112792 COMPLETED329秒，10个训练episodes/10任务、20窗口、双视角40图，全部原始点及5图板已AI查看，人类审阅0。无Plus/验证输入、渲染、策略更新或rollout。

| 视角 | 正确指令排第一 | 平均名次/10 | Raw目标TV距uniform | Contrast目标TV距uniform |
|---|---|---|---|---|
| 外部相机 | 2/20 | 5.50 | 0.1269 | 0.0926 |
| 腕部相机 | 3/20 | 5.25 | 0.0910 | 0.0617 |

合计5/40次正确任务排第一，样本相互相关，不能当40个独立示范做显著性检验。单图无法唯一确定某些动作/指令，指令rank不是任务成功率或完整语义准确率；同样没有真实物体mask，不能报告定位accuracy。

两种目标不是完全uniform或常量：外部raw top20 patch质量0.1552、腕部0.1403，uniform为20/196≈0.1020。熵较高不等于没有任何信息。但实际图中经常没有聚焦目标物体，当前接口缺少足够依据供策略学习。

AI定性查看的反例：episode249的58/173帧，任务是操作多个杯子，杯子/盘子区域常低于周围桌面；episode372的66/193帧，任务是书本和caddy，contrast目标反而提高了无关杯子。正例也保留：episode239/f243腕部的contrast图对moka pot/stove附近有较高值，不能说所有图完全错误。上述不是人工标注或量化定位评测。

**决定：本接口不直接准入策略训练。** 先对完全相同40图和同一文字embedding运行实际CLIP图像编码器对照，区分Theia预测特征路径与patch→文字读法的问题。该对照复用同一公开模型文件，不新增大模型下载、策略训练或OOD案例；不得据本次负证据声称Theia/CLIP整体无用。

官方Theia提供CLIP translator，但原机器人下游主要使用encoder；本候选对预测patch额外应用视觉post-LN/投影，是探索性改编，不是官方空间定位接口。已按固定官方源码使用prediction×var_file+mean_file，并显式沿用训练端BF16统计。官方展示解码读取原文件精度，不能宣称逐位复现原展示/历史训练。原checkpoint未记录完整历史统计来源，该边界保留。

文字塔123,650,304个冻结参数严格载入；旧格式position_ids与当前非持久buffer逐值一致，legacy EOS=2的argmax/EOT池化与模型输出完全一致。CPU FP32读取已有BF16 Theia特征，未来GPU BF16一致性未测；没有改变旧模型或动作接口。

实际文字前向1.266秒，40图translator/相关性计算4.997秒。作业总329秒含导入/哈希/Shared扫描/视频读取/出图，不把两者混为推理延迟；新增图像编码0、GPU0、策略更新0、rollout0。Shared最新完整扫描373,129,008,128B，连同本候选1.8GB资产/诊断预留的在途条件预测393.602GB/400GB，不是未来峰值实测。

[40行测量](results/measurements.csv) · [数值与成本](results/summary.json) · [全部5图/查看记录](visual_review.json) · [真实CLIP对照入口](actual_clip_control_v1/)

官方依据：[Theia](https://github.com/rai-opensource/theia)、[固定CLIP特征提取源码](https://github.com/rai-opensource/theia/blob/a63701cdb17d6e1533d623ab72db6cdc788e5eaa/src/theia/foundation_models/vision_language_models/clip.py)、[固定解码源码](https://github.com/rai-opensource/theia/blob/a63701cdb17d6e1533d623ab72db6cdc788e5eaa/src/theia/decoding/decode.py)。
