# 三个条件16步训练与完整恢复：全部完成

point_control、uniform_attention、motion_attention均从独立相同C0开始；三组GPU及各自独立CPU全部COMPLETED。340参数、optimizer/RNG/下一更新、原生4Euler/8×7采样与移除教师/projector后推理通过；point前16条精确复现原点对齐控制。16个clean窗口的4次原生动作扩散噪声抽样不是64个独立示范。

| 条件 | GPU分配秒 | 20窗验证动作FM | 教师变化位置KL | 均匀位置KL |
|---|---:|---:|---:|---:|
| point_control | 319 | 0.001879644 | 1.497112 | 1.404530 |
| uniform_attention | 601 | 0.001888901 | 1.497975 | 1.405013 |
| motion_attention | 664 | 0.001888084 | 1.498210 | 1.405280 |

16步未显示heldout拟合优势，不能称新目标已学会；没有据此调系数或选checkpoint。固定512拟合继续，主训练仍未准入。

独立CPU7107229完成15秒，实际加载并核对全部checkpoint SHA，比较相同16窗口后的340参数，而非只看梯度：

| 额外目标，相对point控制 | 动作/reader参数差L2 | video LoRA差L2 | 变化张量 |
|---|---:|---:|---|
| uniform_attention_versus_point_control | 0.00702552 | 0.00615670 | action112/112、video224/224 |
| motion_attention_versus_point_control | 0.00686781 | 0.00593572 | action112/112、video224/224 |

两种新loss都实际改变了动作和视频参数，不是仅更新被丢弃projector。这不是闭环收益证明；保留全部不利16步验证点。三组16资格合计1584分配GPU秒（0.44GPU小时），另只读接口探针540秒；不是完整后续训练成本。

[实际参数、梯度与验证值](diagnostics16/result.json) · [冻结资格](plan.json) · [实时512作业](jobs.json)。
