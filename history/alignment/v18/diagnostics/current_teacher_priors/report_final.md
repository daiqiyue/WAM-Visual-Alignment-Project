# 当前 Theia 对齐：与恒定预测参照比较

这项CPU分析没有训练策略或再次编码教师。只用1987个train目标的单位方向平均构建参照，再在原20个validation目标上实测同一1−cos指标。每位置模板保留相机／patch位置；task模板还知道任务ID，不能称完全无输入预测。所有预测先转BF16再按FP32计算cos，与学生输出精度对应。

| 参照 | 验证1−cos | External | Wrist |
|---|---:|---:|---:|
| zero_prediction | 1.000000 | 1.000000 | 1.000000 |
| global_constant | 0.615394 | 0.621319 | 0.609469 |
| camera_constant | 0.580634 | 0.591202 | 0.570067 |
| spatial_template | 0.420401 | 0.415330 | 0.425472 |
| task_spatial_template | 0.283369 | 0.204064 | 0.362674 |

| 模型 | 步数 | Clean | Optical | Photo | Background |
|---|---:|---:|---:|---:|---:|
| native_theia_current | 0 | 0.995599 | 0.998077 | 0.993919 | 0.996690 |
| native_theia_current | 500 | 0.721739 | 0.724326 | 0.701517 | 0.762319 |
| native_theia_current | 1000 | 0.597355 | 0.601863 | 0.605107 | 0.681212 |
| native_theia_current | 2000 | 0.498069 | 0.506425 | 0.521529 | 0.628578 |
| native_theia_current | 2500 | 0.465017 | 0.475365 | 0.490853 | 0.618103 |
| native_theia_current | 3500 | 0.411249 | 0.424555 | 0.434997 | 0.594706 |
| native_theia_current | 5000 | 0.357047 | 0.371782 | 0.374986 | 0.548969 |
| native_memory_theia_current | 0 | 0.995599 | 0.998077 | 0.993919 | 0.996690 |
| native_memory_theia_current | 500 | 0.721700 | 0.724269 | 0.701498 | 0.761532 |
| native_memory_theia_current | 1000 | 0.596412 | 0.600850 | 0.603666 | 0.676539 |
| native_memory_theia_current | 2000 | 0.497324 | 0.505783 | 0.520429 | 0.625204 |
| native_memory_theia_current | 2500 | 0.464032 | 0.474224 | 0.489190 | 0.614970 |
| native_memory_theia_current | 3500 | 0.409250 | 0.421950 | 0.432112 | 0.590074 |
| native_memory_theia_current | 5000 | 0.354963 | 0.368629 | 0.372374 | 0.543080 |

尚未实际保存的点数：0，具体见JSON，不插值、不以未来结果覆盖本快照。

低于zero参考只说明超过零预测；低于全局均值、每相机均值、空间模板或task模板分别排除不同程度的静态先验解释。即使超过这些参考，也不能直接证明动作利用了额外语义，或OOD控制改善。

这些参照没有进入actor、训练loss或checkpoint选择；不据此调整Theia权重、学习率或训练步数。独立验证episode不意味着开发评测物理初始化与训练示范独立。
