# 固定开发清单：已审核OOD 120/120

| 范围 | 共同10k | 匹配无新增KV | KV0.001 | KV0.01 |
|---|---:|---:|---:|---:|
| Clean | 100.0% (20/20) | 100.0% (20/20) | 100.0% (20/20) | 95.0% (19/20) |
| OOD | 60.0% (72/120) | 55.0% (66/120) | 54.2% (65/120) | 54.2% (65/120) |
| Light Conditions | 90.0% (36/40) | 85.0% (34/40) | 87.5% (35/40) | 90.0% (36/40) |
| Background Textures | 32.5% (13/40) | 30.0% (12/40) | 27.5% (11/40) | 25.0% (10/40) |
| Sensor Noise | 57.5% (23/40) | 50.0% (20/40) | 47.5% (19/40) | 47.5% (19/40) |

Clean逐案例配对（新权重0.01）：
- 对matched_native：新增成功0，失去成功1。
  新增：无；失去：clean_t05_i08。
- 对weight_001：新增成功0，失去成功1。
  新增：无；失去：clean_t05_i08。
- 对common_10k：新增成功0，失去成功1。
  新增：无；失去：clean_t05_i08。

OOD逐案例配对（新权重0.01）：
- 对matched_native：新增成功6，失去成功7。
  新增：plus_t03_c0_v0_i07, plus_t05_c1_v0_i08, plus_t05_c2_v1_i08, plus_t09_c0_v0_i07, plus_t09_c0_v0_i08, plus_t09_c0_v1_i07；失去：plus_t01_c1_v0_i07, plus_t03_c1_v0_i07, plus_t05_c0_v1_i07, plus_t05_c1_v0_i07, plus_t05_c2_v1_i07, plus_t06_c2_v0_i07, plus_t09_c0_v1_i08。
- 对weight_001：新增成功6，失去成功6。
  新增：plus_t03_c0_v1_i08, plus_t05_c0_v0_i07, plus_t05_c1_v0_i08, plus_t05_c2_v0_i07, plus_t08_c2_v1_i08, plus_t09_c0_v1_i07；失去：plus_t01_c1_v0_i07, plus_t05_c0_v1_i07, plus_t05_c1_v0_i07, plus_t05_c2_v1_i07, plus_t06_c2_v0_i07, plus_t09_c0_v1_i08。
- 对common_10k：新增成功3，失去成功10。
  新增：plus_t05_c2_v1_i08, plus_t09_c0_v0_i08, plus_t09_c0_v1_i07；失去：plus_t01_c1_v0_i07, plus_t01_c1_v0_i08, plus_t02_c2_v0_i08, plus_t02_c2_v1_i07, plus_t02_c2_v1_i08, plus_t03_c1_v0_i07, plus_t05_c0_v1_i07, plus_t05_c2_v1_i07, plus_t06_c2_v0_i07, plus_t09_c0_v1_i08。

本前缀与已完成基础设施诊断GPU费用8368秒，含reset失败842秒、已完成零策略诊断449秒；训练相关8889秒；已完成分配合计4.79361GPU小时。尚在运行的分配不假称完成，不计复用控制为新seed或新GPU费用。

已审核新增140/140例；剩余0个OOD。保持全部连续案例，不跳过不利结果。该开发集已暴露，单训练seed；辅助loss或前缀成功率不代表普遍鲁棒性。

[逐案例CSV](paired_cases.csv) · [来源SHA、全部配对及实际费用](summary.json)。
