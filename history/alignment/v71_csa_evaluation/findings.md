# 已训练CSA空间注意力对齐：开发评测完成

140条固定开发rollout，未重新训练或改变20k端点。仅clean LIBERO10后训练，无增强；C0发布前见过libero_all。

| 条件 | CSA | 匹配uniform | 新增成功/失败 |
|---|---|---|---|
| Clean | 19/20 (95.0%) | 20/20 (100.0%) | 0/1 |
| Light Conditions | 34/40 (85.0%) | 34/40 (85.0%) | 2/2 |
| Background Textures | 10/40 (25.0%) | 11/40 (27.5%) | 1/2 |
| Sensor Noise | 19/40 (47.5%) | 20/40 (50.0%) | 1/2 |
| OOD | 63/120 (52.5%) | 65/120 (54.2%) | 4/6 |

主要对照是同架构/初始化/数据/20k预算/冻结范围/学习率/点监督与原视频动作目标的uniform-attention。CSA额外使用冻结CLIP+CSA核心的当前RGB/任务文本空间目标，训练教师成本不同；推理不保留教师或loss projector。不是完整SCLIP复现。

一个seed、已暴露的LIBERO10/Long三视觉类开发子集，不是完整LIBERO-Plus或未见final。全部配对成功/失败与录像见[逐条结果](results/rollouts.csv)。不依据本结果换checkpoint或筛选案例。

LIBERO-Plus OOD接近clean的总目标仍未被这些单seed子集成绩单独证明。
