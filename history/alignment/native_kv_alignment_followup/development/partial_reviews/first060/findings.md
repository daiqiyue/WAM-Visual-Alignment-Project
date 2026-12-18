# 原顺序前60个OOD：已完成配对的开发子集

原冻结调度器已逐case审核相应分片；本工具另外核对真实Slurm完成、case顺序、checkpoint/protocol、三个策略的配对及来源SHA。没有根据成败挑选case，没有新增rollout。

| 范围 | 共同10k | 匹配无新增KV15k | 当前KV15k |
|---|---:|---:|---:|
| OOD | 68.3% (41/60) | 60.0% (36/60) | 58.3% (35/60) |
| Light Conditions | 90.0% (18/20) | 85.0% (17/20) | 85.0% (17/20) |
| Background Textures | 50.0% (10/20) | 45.0% (9/20) | 40.0% (8/20) |
| Sensor Noise | 65.0% (13/20) | 50.0% (10/20) | 50.0% (10/20) |

相对matched：新增成功1例、失去成功2例。
新增成功：plus_t03_c0_v0_i07。
失去成功：plus_t03_c0_v1_i08, plus_t03_c1_v0_i07。

相对parent：新增成功0例、失去成功6例。
新增成功：无。
失去成功：plus_t01_c1_v0_i08, plus_t02_c2_v0_i08, plus_t02_c2_v1_i07, plus_t02_c2_v1_i08, plus_t03_c0_v1_i08, plus_t03_c1_v0_i07。

尚余60个固定OOD案例。上述类别分母仅属于当前前缀，不称全类别40case结果；任务覆盖计数保留在summary。它不是未见正式测试或完整LIBERO-Plus。

原控制模型结果复用，不能算新的独立seed。少量得失或loss下降不构成普遍OOD收益证据。

[逐case原始配对](paired_rollouts.csv) · [来源SHA、真实GPU成本及全部指标](summary.json)。
