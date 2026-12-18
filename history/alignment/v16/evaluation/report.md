# v16：固定5000步官方光学增强与memory对齐

One training seed, exposed fixed40 development cases per model, known-family augmentation; not full LIBERO-Plus

| 设置 | Clean | OOD | Light | Background | Sensor |
|---|---:|---:|---:|---:|---:|
| native_official_aug | 10/10 (100.0%) | 18/30 (60.0%) | 8/10 (80.0%) | 6/10 (60.0%) | 4/10 (40.0%) |
| native_official_memory | 9/10 (90.0%) | 21/30 (70.0%) | 9/10 (90.0%) | 6/10 (60.0%) | 6/10 (60.0%) |

两模型同5000更新、独立C0，唯一配对因素为memory辅助权重0与0.1。旧2000步成绩仅历史参考。
同物理起点和随机规则配对，执行后状态自然分歧。全部原始失败保留；gain与loss均在paired_cases.csv。
已知扰动家族训练和已暴露开发案例不能支持未见家族泛化或普遍显著性；loss改善也不等于控制改善。

[
  {
    "control": "native_official_aug",
    "method": "native_official_memory",
    "group": "Clean",
    "cases": 10,
    "difference_pp": -10.0,
    "descriptive_task_percentile95_pp": [
      -30.0,
      0.0
    ],
    "gains": [],
    "losses": [
      "clean_case009"
    ]
  },
  {
    "control": "native_official_aug",
    "method": "native_official_memory",
    "group": "OOD",
    "cases": 30,
    "difference_pp": 10.0,
    "descriptive_task_percentile95_pp": [
      0.0,
      23.333333333333332
    ],
    "gains": [
      "plus_case018",
      "plus_case020",
      "plus_case026"
    ],
    "losses": []
  },
  {
    "control": "native_official_aug",
    "method": "native_official_memory",
    "group": "Light",
    "cases": 10,
    "difference_pp": 10.0,
    "descriptive_task_percentile95_pp": [
      0.0,
      30.0
    ],
    "gains": [
      "plus_case018"
    ],
    "losses": []
  },
  {
    "control": "native_official_aug",
    "method": "native_official_memory",
    "group": "Background",
    "cases": 10,
    "difference_pp": 0.0,
    "descriptive_task_percentile95_pp": [
      0.0,
      0.0
    ],
    "gains": [],
    "losses": []
  },
  {
    "control": "native_official_aug",
    "method": "native_official_memory",
    "group": "Sensor",
    "cases": 10,
    "difference_pp": 20.0,
    "descriptive_task_percentile95_pp": [
      0.0,
      50.0
    ],
    "gains": [
      "plus_case020",
      "plus_case026"
    ],
    "losses": []
  }
]
