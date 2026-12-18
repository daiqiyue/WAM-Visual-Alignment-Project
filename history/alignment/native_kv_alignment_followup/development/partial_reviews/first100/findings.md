# 原顺序前100个OOD：已完成配对的开发子集

原冻结调度器已逐case审核相应分片；本工具另外核对真实Slurm完成、case顺序、checkpoint/protocol、三个策略的配对及来源SHA。没有根据成败挑选case，没有新增rollout。

| 范围 | 共同10k | 匹配无新增KV15k | 当前KV15k |
|---|---:|---:|---:|
| OOD | 69.0% (69/100) | 64.0% (64/100) | 62.0% (62/100) |
| Light Conditions | 94.4% (34/36) | 91.7% (33/36) | 88.9% (32/36) |
| Background Textures | 40.6% (13/32) | 37.5% (12/32) | 34.4% (11/32) |
| Sensor Noise | 68.8% (22/32) | 59.4% (19/32) | 59.4% (19/32) |

相对matched：新增成功2例、失去成功4例。
新增成功：plus_t03_c0_v0_i07, plus_t05_c2_v1_i08。
失去成功：plus_t03_c0_v1_i08, plus_t03_c1_v0_i07, plus_t05_c0_v0_i07, plus_t05_c2_v0_i07。

相对parent：新增成功2例、失去成功9例。
新增成功：plus_t05_c1_v0_i07, plus_t05_c2_v1_i08。
失去成功：plus_t01_c1_v0_i08, plus_t02_c2_v0_i08, plus_t02_c2_v1_i07, plus_t02_c2_v1_i08, plus_t03_c0_v1_i08, plus_t03_c1_v0_i07, plus_t05_c0_v0_i07, plus_t05_c1_v0_i08, plus_t05_c2_v0_i07。

尚余20个固定OOD案例。上述类别分母仅属于当前前缀，不称全类别40case结果；任务覆盖计数保留在summary。它不是未见正式测试或完整LIBERO-Plus。

原控制模型结果复用，不能算新的独立seed。少量得失或loss下降不构成普遍OOD收益证据。

[逐case原始配对](paired_rollouts.csv) · [来源SHA、真实GPU成本及全部指标](summary.json)。
