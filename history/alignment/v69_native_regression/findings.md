# 原生视觉输入恢复的clean闭环回归

实际完成20条新开发rollout；0训练更新，0 OOD评测。固定同一个none20k checkpoint（SHA 908b2c731b1b68abd603928c18a9304c05d3736213ab5580c557f7b47ae89184），仅把学习32-token memory改为原生H17全部784token，动作头、视频LoRA、精度、动作归一化、位置和重规划保持。

| 设置 | clean成功 |
|---|---|
| 原学习32-token（已有结果） | 5/20 (25.0%) |
| 恢复原生784-token（本轮新回归） | 20/20 (100.0%) |
| 旧warm dense训练基线（已有参考，权重不同） | 20/20 (100.0%) |

相对原学习32：15例由失败变成功，0例由成功变失败。全部20起点的物理状态/RGB/proprio与原记录精确配对，每trial重置缓存/counter/RNG；执行后轨迹自然分歧。真实520步失败保留，不为改善成绩重跑。逐条结果和全部录像： [配对表](paired_clean_results.csv)。

此实验只证明该checkpoint在原生memory接口下的clean控制表现，不是新的视觉对齐收益，不支持LIBERO-Plus鲁棒性结论。不能将旧warm参考与本轮输入干预混为同一权重对照。原v67及v3/v4结果、checkpoint与协议未覆盖。

下一步：根据clean恢复程度决定native-interface-preserving视觉对齐的准入；不向失败的32-token模型继续加步数。LIBERO-Plus接近clean的总目标尚未达到。

## 为什么clean低：实现与适配范围的具体问题

新路径不是给原生表示加一个小残差，而是完全用新预测器输出的32-token替代了原动作头熟悉的784-token视觉memory。与此同时，原动作DiT主体保持冻结，只更新Q/V LoRA；这轮没有从头训练完整新action head。新接口与旧动作头同时适配的难度被低估，不能把它描述成“已完整重训action head但仍失败”。旧clean好的warm baseline也用LoRA，但它用零初始化残差保留native视觉输入，起点的已学控制能力能保住。

同一个20k checkpoint恢复原生memory就由5/20到20/20，强烈支持这条接口替换是本次clean退化的关键因素。离线动作FM也从0.057978降到0.003233。32-token memory RMS约2.48，原生约127.91，跨token差异也较低；但压缩数量、通道坐标/尺度、时间路由和适配范围尚未逐项隔离。不能断言所有32-token设计必然无效，也不按RMS比例随意放大表示。

训练/推理方面，核对到实际optimizer计数20k、应训练张量确有变化、完整checkpoint恢复、固定输入动作head train/eval与移除教师部署一致、40段旧首段物理动作重放误差0。归一化、动作位置、重规划、cache/counter/RNG检查均通过。完整视频主干train/eval逐张量一致性没有新做；没有把这些局部检查扩大成“所有实现绝无问题”。

当前决定是保留原生784-token动作输入作为可靠参考，不继续增加失败32-token模型步数。本轮新策略更新数0。20个案例来自已暴露开发集，一个seed；这证明clean接口回归，不证明OOD已恢复或对齐有益。
