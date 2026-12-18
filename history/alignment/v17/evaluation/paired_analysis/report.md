# 三seed配对开发评测：预先固定的统计补充

Exposed development, three seeds, ten task/init groups, known training perturbation families/severities; does not establish unseen-state/family generalization. Same start/RNG rules, later trajectories diverge. No automatic new training or reserved140 execution.

| Group | Control | Memory | Difference pp | Descriptive2.5–97.5 range pp | Seed0 /1 /2 pp |
|---|---:|---:|---:|---:|---:|
| Clean | 29/30 | 29/30 | +0.00 | [-16.67, +13.33] | -10.00 / +10.00 / +0.00 |
| OOD | 55/90 | 61/90 | +6.67 | [-2.22, +16.67] | +10.00 / +6.67 / +3.33 |
| Light | 26/30 | 27/30 | +3.33 | [-10.00, +20.00] | +10.00 / +0.00 / +0.00 |
| Background | 16/30 | 17/30 | +3.33 | [-13.33, +20.00] | +0.00 / +10.00 / +0.00 |
| Sensor | 13/30 | 17/30 | +13.33 | [+0.00, +36.67] | +20.00 / +10.00 / +10.00 |

固定40case规格重复三seed并不构成120个独立物理案例；这组共有10个task/init组。上表是描述性重采样区间，不保证只有3seed时的95%覆盖率，不宣称普遍显著性。全部gain与loss/old9失败子组均保留，无选择性丢弃。

Clean–OOD差距及分解见summary.json；不能把clean退化导致的差距缩小归为OOD进步。额外290GPU秒已经单列，checkpoint存储去重了hardlink。延迟为驻留策略8动作chunk中位数，排除渲染/IPC/加载，包含首次prompt；峰值只覆盖父策略Torch allocated，非整卡全部进程。

重采样借鉴独立抽取行/列的交叉因子思路：[Owen2007, The pigeonhole bootstrap](https://arxiv.org/abs/0712.1111)。该论文不为这里的小样本3seed提供自动覆盖率保证。

{
  "new_model_cohort_GPU_seconds": 38260,
  "extra_existing_checkpoint_diagnostic_GPU_seconds": 290,
  "total_new_v17_GPU_seconds": 38550,
  "reused_v16_GPU_seconds": 19050,
  "combined_v16_plus_v17_GPU_seconds": 57600,
  "checkpoint_bytes_all_six_retained_outputs_unique_inodes": 4131983138,
  "checkpoint_storage_scope": "logical bytes of top-level retained/latest delta checkpoint files, including optimizer/RNG; hardlinks deduplicated, excludes common C0, environments/data and prior project versions"
}
