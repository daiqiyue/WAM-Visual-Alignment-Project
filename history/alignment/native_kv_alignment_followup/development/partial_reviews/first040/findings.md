# 原顺序前40个OOD：已完成配对的开发子集

原冻结调度器已逐case审核相应分片；本工具另外核对真实Slurm完成、case顺序、checkpoint/protocol、三个策略的配对及来源SHA。没有根据成败挑选case，没有新增rollout。

| 范围 | 共同10k | 匹配无新增KV15k | 当前KV15k |
|---|---:|---:|---:|
| OOD | 72.5% (29/40) | 60.0% (24/40) | 60.0% (24/40) |
| Light Conditions | 87.5% (14/16) | 81.2% (13/16) | 81.2% (13/16) |
| Background Textures | 66.7% (8/12) | 58.3% (7/12) | 58.3% (7/12) |
| Sensor Noise | 58.3% (7/12) | 33.3% (4/12) | 33.3% (4/12) |

相对matched：新增成功1例、失去成功1例。
新增成功：plus_t03_c0_v0_i07。
失去成功：plus_t03_c0_v1_i08。

相对parent：新增成功0例、失去成功5例。
新增成功：无。
失去成功：plus_t01_c1_v0_i08, plus_t02_c2_v0_i08, plus_t02_c2_v1_i07, plus_t02_c2_v1_i08, plus_t03_c0_v1_i08。

尚余80个固定OOD案例。上述类别分母仅属于当前前缀，不称全类别40case结果；任务覆盖计数保留在summary。它不是未见正式测试或完整LIBERO-Plus。

原控制模型结果复用，不能算新的独立seed。少量得失或loss下降不构成普遍OOD收益证据。

[逐case原始配对](paired_rollouts.csv) · [来源SHA、真实GPU成本及全部指标](summary.json)。
