# 原顺序前80个OOD：已完成配对的开发子集

原冻结调度器已逐case审核相应分片；本工具另外核对真实Slurm完成、case顺序、checkpoint/protocol、三个策略的配对及来源SHA。没有根据成败挑选case，没有新增rollout。

| 范围 | 共同10k | 匹配无新增KV15k | 当前KV15k |
|---|---:|---:|---:|
| OOD | 66.2% (53/80) | 60.0% (48/80) | 57.5% (46/80) |
| Light Conditions | 92.9% (26/28) | 89.3% (25/28) | 85.7% (24/28) |
| Background Textures | 39.3% (11/28) | 35.7% (10/28) | 32.1% (9/28) |
| Sensor Noise | 66.7% (16/24) | 54.2% (13/24) | 54.2% (13/24) |

相对matched：新增成功2例、失去成功4例。
新增成功：plus_t03_c0_v0_i07, plus_t05_c2_v1_i08。
失去成功：plus_t03_c0_v1_i08, plus_t03_c1_v0_i07, plus_t05_c0_v0_i07, plus_t05_c2_v0_i07。

相对parent：新增成功2例、失去成功9例。
新增成功：plus_t05_c1_v0_i07, plus_t05_c2_v1_i08。
失去成功：plus_t01_c1_v0_i08, plus_t02_c2_v0_i08, plus_t02_c2_v1_i07, plus_t02_c2_v1_i08, plus_t03_c0_v1_i08, plus_t03_c1_v0_i07, plus_t05_c0_v0_i07, plus_t05_c1_v0_i08, plus_t05_c2_v0_i07。

尚余40个固定OOD案例。上述类别分母仅属于当前前缀，不称全类别40case结果；任务覆盖计数保留在summary。它不是未见正式测试或完整LIBERO-Plus。

原控制模型结果复用，不能算新的独立seed。少量得失或loss下降不构成普遍OOD收益证据。

[逐case原始配对](paired_rollouts.csv) · [来源SHA、真实GPU成本及全部指标](summary.json)。
