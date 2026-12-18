# 原生接口固定V-JEPA2读出：单seed开发对照

全部420条完成，真实step-limit失败保留；未重复v3 final。

| 分支 | 条件 | 成功 | 比新none新增成功/失败 |
|---|---|---|---|
| none | Clean | 20/20 (100.0%) | 0/0 |
| none | Light Conditions | 34/40 (85.0%) | 0/0 |
| none | Background Textures | 10/40 (25.0%) | 0/0 |
| none | Sensor Noise | 20/40 (50.0%) | 0/0 |
| none | OOD | 64/120 (53.3%) | 0/0 |
| current | Clean | 20/20 (100.0%) | 0/0 |
| current | Light Conditions | 35/40 (87.5%) | 3/2 |
| current | Background Textures | 10/40 (25.0%) | 2/2 |
| current | Sensor Noise | 21/40 (52.5%) | 2/1 |
| current | OOD | 66/120 (55.0%) | 7/5 |
| future | Clean | 20/20 (100.0%) | 0/0 |
| future | Light Conditions | 36/40 (90.0%) | 3/1 |
| future | Background Textures | 11/40 (27.5%) | 2/1 |
| future | Sensor Noise | 21/40 (52.5%) | 3/2 |
| future | OOD | 68/120 (56.7%) | 8/4 |

一个seed、已暴露LIBERO10/Long三视觉类别开发子集，不是完整Plus或未见final。不能把损失、单seed开发胜数或初始接口恢复直接当作普遍鲁棒性提升。

所有分支共用C0、native784/8reader/原actorLoRA、数据和预算；current/future只改变本轮T1标签，固定语义readout的共同预拟合用过clean当前+近未来标签。C0发布前见过libero_all，后训练仅clean LIBERO10。

全部正负配对及录像见[逐案例](results/rollouts.csv)。
