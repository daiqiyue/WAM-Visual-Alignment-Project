# 已完成：三组512步拟合、独立核验与曲线

[实际结果与下一项决定](decision_after512.md)。三组checkpoint/optimizer均保留；无新的成功率，20条clean开发评测正在运行。

# 固定输入后的完整动作头学习能力：三组512次更新对照

UTC 2026-11-18T21:25:05.000463+00:00。CPU7162209已COMPLETED0:0；GPU7162248/7162249/7162250已实际RUNNING，独立CPU7162251 afterok等待。尚无完整512训练结果。

该对照由v85真实结果触发：输入侧换入16步参数对应更大的固定验证FM上升，但动作头单独也变差。因此只改变是否冻结非动作模块，并单独比较随机头初始化，不改教师、head架构、LR、loss或采样精度来追求正结果。

| 条件 | 头初始化 | 可更新范围 | GPU作业 |
|---|---|---|---:|
| joint_reference | 发布参考 | 完整头+原video LoRA+state/prediction | 7162248 |
| fixed_nonhead_reference | 同一发布参考 | 仅完整native头 | 7162249 |
| fixed_nonhead_random | 原生同结构随机seed82200 | 仅完整native头 | 7162250 |

全部完整native头163,548,680参数，FP32优化器主参数、原BF16/FP32计算保留。三组独立C0，非动作初始参数相同；两个参考头也相同。非动作冻结是受控学习诊断，不是显存不足策略，也不冒称alignment实验。此阶段不使用教师/辅助对齐，不新增Plus训练数据、增强、创新量加权或rollout。

数据复用v84盲选固定20clean窗口/20episodes（各任务2个），验证20窗口/10独立episodes。原第0步参考头结果必须逐窗口复现；512次更新预先固定，0/16/64/128/256/512全量记录，不根据早期loss筛选条件。冻结时video FM仍计算、但导数为0而不反传，日志标记清楚。

所有末端checkpoint保留完整非零optimizer/RNG，只有每组最终一个，不覆盖旧权重。保存时writer锁串行核验400GB。CPU实际测量388,216,866,816 bytes，加7GB增长预留仍通过400,000,000,000上限。旧结果保留，无GPU-hour人为预算；2h Slurm壁钟是资源申请，512是本轮诊断步数而不是训练已充分的承诺。

[锁定方案](plan.json) · [CPU实测](CPU_preflight.json) · [实际作业](execution.json)。逐步status在outputs/<condition>_<job>/status.json，完成由各条件GPU_completed与completed.json记录。排队不算完成，小样本loss也不直接当作clean/OOD控制收益。
