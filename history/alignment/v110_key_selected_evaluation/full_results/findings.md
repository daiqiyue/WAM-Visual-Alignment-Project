# 动作key关系对齐：20k训练后验证选点开发评测

全部计分案例先核验实际动作、初始图像/物理状态、权重、counter/RNG及来源。

| 条件 | 类别 | 成功 |
|---|---|---:|
| none | Clean | 20/20 (100.0%) |
| current | Clean | 19/20 (95.0%) |
| future | Clean | 19/20 (95.0%) |
| none | Light Conditions | 36/40 (90.0%) |
| current | Light Conditions | 33/40 (82.5%) |
| future | Light Conditions | 35/40 (87.5%) |
| none | Background Textures | 11/40 (27.5%) |
| current | Background Textures | 10/40 (25.0%) |
| future | Background Textures | 11/40 (27.5%) |
| none | Sensor Noise | 21/40 (52.5%) |
| current | Sensor Noise | 20/40 (50.0%) |
| future | Sensor Noise | 20/40 (50.0%) |
| none | OOD | 68/120 (56.7%) |
| current | OOD | 63/120 (52.5%) |
| future | OOD | 66/120 (55.0%) |

单seed已暴露开发子集；不是完整Plus或未见final。KL/动作变化不直接证明鲁棒性；配对胜负、任务bootstrap及全部案例另存。未自动准入OOD或续训。
