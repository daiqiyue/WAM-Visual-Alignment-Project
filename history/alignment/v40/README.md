# v40：任务物体定位教师的clean-only可行性检查

已有多种方法在背景纹理OOD上共同失败。这个新方向拟用任务语言所指物体区域选择Theia监督，减少全图背景目标的占比；尚未实现或训练新策略，不能称已有效。

本阶段仅固定40张clean训练图：每个数据任务最小episode ID的中间帧与+2、两个相机。冻结GroundingDINO Tiny给出候选框；阈值0.25/0.25与清单先锁定。全部输出保留，非空检测率不等于正确率，AI图像审阅不冒充人类审阅。只有定位质量有依据后才考虑对象表征对齐和匹配无对齐控制。

GroundingDINO只作为候选区域教师，Theia视觉教师仍可复用；本阶段未替换视频模型或动作头，没有策略训练/rollout，也没有Plus图片或增强算子。发布视频C0见过libero_all。

固定官方模型版本a2bb814dd30d776dcf7e30523b00659f4f141c71，8文件约0.69GB，LFS/Git内容哈希逐项核对。资产/图像输出在课程共享目录，代码/小日志personal，整体上限400GB。

[官方代码](https://github.com/IDEA-Research/GroundingDINO) · [官方模型](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71) · [固定图片与指标](grounding_probe_plan.json)
