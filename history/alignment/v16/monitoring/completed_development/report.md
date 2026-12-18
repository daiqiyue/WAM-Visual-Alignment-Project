# v16：80开发结果展示与完整起点核对

One seed/exposed cases; task bootstrap is descriptive, not training-seed or unseen-family evidence. Shared initial state does not prove identical dynamics or later trajectories.

| 模型 | Clean | OOD | Light | Background | Sensor |
|---|---:|---:|---:|---:|---:|
| native_official_aug | 10/10 (100.0%) | 18/30 (60.0%) | 8/10 (80.0%) | 6/10 (60.0%) | 4/10 (40.0%) |
| native_official_memory | 9/10 (90.0%) | 21/30 (70.0%) | 9/10 (90.0%) | 6/10 (60.0%) | 6/10 (60.0%) |

图中只显示真实百分比，原始分子分母在表格/CSV保留；不扩大C0分母或把重复扰动当独立示范。

两模型所有clean/OOD同task起点比较60组：精确相同60/60，描述性1e-12内60/60；这不修改主对照按case的精确配对门槛，也不证明后续轨迹同态。

如某些跨suite起点不一致，clean/OOD差距不能仅归因为视觉。即使起点一致，也不能单靠state数组证明全部动力学配置相同。原始比较逐条保留，不丢弃不利或不匹配案例。

原先12个设置共同失败的9例是预先固定诊断子组，不能把它当全量benchmark或与旧2000模型做单一loss因果解释：
[
  {
    "model": "native_official_aug",
    "successes": 0,
    "trials": 9,
    "successful_cases": [],
    "scope": "Fixed prior12-model common-failure subset, not a new benchmark or an alignment-only causal comparison with old2000 models"
  },
  {
    "model": "native_official_memory",
    "successes": 1,
    "trials": 9,
    "successful_cases": [
      "plus_case020"
    ],
    "scope": "Fixed prior12-model common-failure subset, not a new benchmark or an alignment-only causal comparison with old2000 models"
  }
]

主要收益与损失、描述性task bootstrap见原evaluation/report.md与paired_cases.csv。单seed、旧暴露案例、已知光学家族的结果不足以证明跨seed/未见家族的普遍收益；不从正式保留成绩反复调参。

Figure: /path/to/shared/assets/cosmos_visual_alignment/figures/v16_completed_development/fixed_attempt0/clean_OOD_success.png
