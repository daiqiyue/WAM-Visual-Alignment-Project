# 32-token动作读取诊断：真实只读结果

UTC 2026-11-19T14:51:47.893924+00:00。GPU 7171990 完成；本CPU仅复核来源、覆盖和汇总标量，没有重新执行GPU张量计算。

同一个none20k checkpoint，预先固定20个clean验证窗口/10episodes，3条输入路径、8个读取层、4步动作采样，共1920行。每条路径观测前后动作及RNG精确一致；60项动作FM重现历史点，模型参数指纹未改变。0训练更新、0新闭环、0新checkpoint。

| 输入路径 | 归一化attention entropy | 有效token数/总数 | 与均匀注意力的TV距离 | token间V变化/整体V RMS | 加权输出偏离均匀均值/整体V RMS |
|---|---:|---:|---:|---:|---:|
| native_dense784 | 0.564566 | 0.152181 | 0.755446 | 0.974450 | 0.369156 |
| native_pooled32 | 0.692562 | 0.394682 | 0.558703 | 0.846782 | 0.420796 |
| learned32 | 0.995111 | 0.983870 | 0.062027 | 0.390414 | 0.082611 |

以上对8个action query求统计，排除proprio query0；先逐head/query算entropy，FP32重建概率仅作诊断，实际仍由未修改的BF16 SDPA产生动作。各层原始点与全部20窗保留，不按结果选择层或窗口；1920行不是1920个独立示范。

## 解释边界

- 均匀attention仍可以传递随观察变化的value均值；高entropy不等于没有视觉信息，也不证明没有动作作用。
- token间value变化与注意力选择性帮助区分只看memory RMS的解释，但不能据相关性证明唯一根因。
- 直接池化32改变空间精度；它与学习32也不是仅改变scale的控制。
- CPU真实vendor缩小宽度测试显示memory permutation与均匀复制保持采样输出至预锁容差；这是cross-attention性质，不能外推为空间pooling无损。
- 当前仍不增加训练，不改变精度、教师、归一化、action head或融合。旧32失败及20k历史结果保留；该诊断不能计作OOD改善。

逐层统计：reader_summary.csv；逐窗口统计：window_summary.csv；全部真实GPU标量：/path/to/shared/assets/cosmos_visual_alignment/v108_attention_diagnosis/GPU_7171990/attention.jsonl
