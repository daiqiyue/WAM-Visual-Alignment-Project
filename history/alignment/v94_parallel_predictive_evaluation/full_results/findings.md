# 固定5000模型：完整开发评测

One training seed; previously exposed LIBERO10/Long development subset. Not full LIBERO-Plus or unseen final.

| 模型 | Clean | 光照 | 背景 | 传感器 | OOD |
|---|---:|---:|---:|---:|---:|
| none | 19/20 (95.0%) | 34/40 (85.0%) | 11/40 (27.5%) | 18/40 (45.0%) | 63/120 (52.5%) |
| current | 19/20 (95.0%) | 33/40 (82.5%) | 11/40 (27.5%) | 18/40 (45.0%) | 62/120 (51.7%) |
| future | 20/20 (100.0%) | 33/40 (82.5%) | 13/40 (32.5%) | 20/40 (50.0%) | 66/120 (55.0%) |

全部计分案例通过实际动作数组、起点RGB/物理状态、counter/RNG、权重与协议来源核查。真实失败保留，0动作基础设施失败另记。
- current vs none: 5胜/6负，净-0.83pp，任务bootstrap描述区间[-4.17,+2.50]。
- future vs none: 7胜/4负，净+2.50pp，任务bootstrap描述区间[-2.50,+7.50]。
- future vs current: 9胜/5负，净+3.33pp，任务bootstrap描述区间[-0.83,+9.17]。

Clean与OOD不是同一套场景，差值描述控制退化，不是同状态因果对照。只有10任务/单训练seed的暴露开发子集；不宣称普遍显著性，不据此自动选择新checkpoint或追加训练。
