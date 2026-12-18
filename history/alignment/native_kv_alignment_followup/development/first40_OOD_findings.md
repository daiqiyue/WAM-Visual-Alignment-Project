# 原定前40个OOD开发案例：实际完成的配对子集

两个20case分片均已Slurm COMPLETED0:0并由原冻结控制器独立审核；没有按成败选case，没有重跑真实step-limit失败。只覆盖原顺序前40例，四个任务且部分任务不完整，不能外推全120或完整LIBERO-Plus。

| 范围 | 共同10k起点 | 匹配无新增KV15k | 当前KV15k |
|---|---:|---:|---:|
| OOD | 72.5% (29/40) | 60.0% (24/40) | 60.0% (24/40) |
| Light Conditions | 87.5% (14/16) | 81.2% (13/16) | 81.2% (13/16) |
| Background Textures | 66.7% (8/12) | 58.3% (7/12) | 58.3% (7/12) |
| Sensor Noise | 58.3% (7/12) | 33.3% (4/12) | 33.3% (4/12) |

相对matched新增成功1例、失去成功1例。
新增成功：plus_t03_c0_v0_i07。
失去成功：plus_t03_c0_v1_i08。

相对parent新增成功0例、失去成功5例。
新增成功：无。
失去成功：plus_t01_c1_v0_i08, plus_t02_c2_v0_i08, plus_t02_c2_v1_i07, plus_t02_c2_v1_i08, plus_t03_c0_v1_i08。

尚余80个固定OOD案例。clean已完成20/20，对照和共同起点也20/20；本文件没有把clean混入OOD分母，也不把三份复用模型当作多个新seed。

[原始逐例配对](first40_OOD_paired.csv) · [全部来源SHA与实际GPU完成凭据](first40_OOD_completed.json)。
