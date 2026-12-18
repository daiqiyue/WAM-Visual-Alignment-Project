# v23：按latent时间均衡的动作梯度Memory固定开发对照

One adaptive development seed,40 exposed cases per setting/10 task-init groups, LIBERO10/Long three-visual-family subset, not full LIBERO-Plus. Task ranges descriptive, not calibrated significance. Same start and RNG rules, subsequent physical trajectories diverge. No checkpoint/case selection and every real520 failure retained; additional training VJP compute differs from controls.

| Setting | Clean | OOD | Light | Background | Sensor |
|---|---:|---:|---:|---:|---:|
| Background augmentation | 9/10 (90.0%) | 24/30 (80.0%) | 9/10 (90.0%) | 6/10 (60.0%) | 9/10 (90.0%) |
| Uniform Memory | 10/10 (100.0%) | 23/30 (76.7%) | 9/10 (90.0%) | 7/10 (70.0%) | 7/10 (70.0%) |
| Time-balanced Memory | 9/10 (90.0%) | 18/30 (60.0%) | 8/10 (80.0%) | 5/10 (50.0%) | 5/10 (50.0%) |

逐案例增损与描述性任务区间：

[
  {
    "control": "background_aug",
    "method": "balanced_memory",
    "group": "Clean",
    "cases": 10,
    "difference_pp": 0.0,
    "descriptive_task_percentile2p5_pp": -30.0,
    "descriptive_task_percentile97p5_pp": 30.0,
    "gains": [
      "clean_case008"
    ],
    "losses": [
      "clean_case006"
    ],
    "net_positive_tasks": [
      8
    ],
    "net_negative_tasks": [
      6
    ]
  },
  {
    "control": "background_aug",
    "method": "balanced_memory",
    "group": "OOD",
    "cases": 30,
    "difference_pp": -20.0,
    "descriptive_task_percentile2p5_pp": -30.0,
    "descriptive_task_percentile97p5_pp": -10.0,
    "gains": [],
    "losses": [
      "plus_case007",
      "plus_case009",
      "plus_case014",
      "plus_case020",
      "plus_case023",
      "plus_case026"
    ],
    "net_positive_tasks": [],
    "net_negative_tasks": [
      2,
      3,
      4,
      6,
      7,
      8
    ]
  },
  {
    "control": "background_aug",
    "method": "balanced_memory",
    "group": "Light",
    "cases": 10,
    "difference_pp": -10.0,
    "descriptive_task_percentile2p5_pp": -30.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": [
      "plus_case009"
    ],
    "net_positive_tasks": [],
    "net_negative_tasks": [
      3
    ]
  },
  {
    "control": "background_aug",
    "method": "balanced_memory",
    "group": "Background",
    "cases": 10,
    "difference_pp": -10.0,
    "descriptive_task_percentile2p5_pp": -30.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": [
      "plus_case007"
    ],
    "net_positive_tasks": [],
    "net_negative_tasks": [
      2
    ]
  },
  {
    "control": "background_aug",
    "method": "balanced_memory",
    "group": "Sensor",
    "cases": 10,
    "difference_pp": -40.0,
    "descriptive_task_percentile2p5_pp": -70.0,
    "descriptive_task_percentile97p5_pp": -10.0,
    "gains": [],
    "losses": [
      "plus_case014",
      "plus_case020",
      "plus_case023",
      "plus_case026"
    ],
    "net_positive_tasks": [],
    "net_negative_tasks": [
      4,
      6,
      7,
      8
    ]
  },
  {
    "control": "uniform_memory",
    "method": "balanced_memory",
    "group": "Clean",
    "cases": 10,
    "difference_pp": -10.0,
    "descriptive_task_percentile2p5_pp": -30.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": [
      "clean_case006"
    ],
    "net_positive_tasks": [],
    "net_negative_tasks": [
      6
    ]
  },
  {
    "control": "uniform_memory",
    "method": "balanced_memory",
    "group": "OOD",
    "cases": 30,
    "difference_pp": -16.666666666666668,
    "descriptive_task_percentile2p5_pp": -33.333333333333336,
    "descriptive_task_percentile97p5_pp": -3.3333333333333335,
    "gains": [],
    "losses": [
      "plus_case007",
      "plus_case009",
      "plus_case020",
      "plus_case025",
      "plus_case026"
    ],
    "net_positive_tasks": [],
    "net_negative_tasks": [
      2,
      3,
      6,
      8
    ]
  },
  {
    "control": "uniform_memory",
    "method": "balanced_memory",
    "group": "Light",
    "cases": 10,
    "difference_pp": -10.0,
    "descriptive_task_percentile2p5_pp": -30.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": [
      "plus_case009"
    ],
    "net_positive_tasks": [],
    "net_negative_tasks": [
      3
    ]
  },
  {
    "control": "uniform_memory",
    "method": "balanced_memory",
    "group": "Background",
    "cases": 10,
    "difference_pp": -20.0,
    "descriptive_task_percentile2p5_pp": -50.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": [
      "plus_case007",
      "plus_case025"
    ],
    "net_positive_tasks": [],
    "net_negative_tasks": [
      2,
      8
    ]
  },
  {
    "control": "uniform_memory",
    "method": "balanced_memory",
    "group": "Sensor",
    "cases": 10,
    "difference_pp": -20.0,
    "descriptive_task_percentile2p5_pp": -50.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": [
      "plus_case020",
      "plus_case026"
    ],
    "net_positive_tasks": [],
    "net_negative_tasks": [
      6,
      8
    ]
  }
]

预先冻结的复核优先规则：

[
  {
    "comparison": "vs_new_aug",
    "rule": {
      "minimum_net_OOD_gains": 2,
      "minimum_net_positive_tasks": 2,
      "clean_nonregression": true
    },
    "actual_net_OOD_successes": -6,
    "actual_net_positive_tasks": 0,
    "clean_difference_pp": 0.0,
    "passed": false
  },
  {
    "comparison": "vs_new_uniform_Memory",
    "rule": {
      "minimum_net_OOD_gains": 2,
      "minimum_net_positive_tasks": 2,
      "clean_nonregression": true
    },
    "actual_net_OOD_successes": -5,
    "actual_net_positive_tasks": 0,
    "clean_difference_pp": -10.0,
    "passed": false
  }
]

本轮模型cohort实际分配GPU秒：10581；旧80条参考不重计。

成功率才是控制结果；对齐loss下降不等于OOD提升。通过优先规则也不等于普遍收益或目标完成。

原native动作expert保留，只训练相同video/action LoRA与八层readers；不是从零动作头或原论文完整复现。
C0之前见过libero_all；本项目后训练仅LIBERO-10。v3final与140预留未使用。
