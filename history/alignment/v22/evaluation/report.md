# v22：动作梯度加权 Memory 的固定开发对照

One adaptive development seed,40 exposed cases per setting/10 task-init groups, LIBERO10/Long three-visual-family subset, not full LIBERO-Plus. Task ranges descriptive, not calibrated significance. Same start and RNG rules, subsequent physical trajectories diverge. No checkpoint/case selection and every real520 failure retained; additional training VJP compute differs from controls.

| Setting | Clean | OOD | Light | Background | Sensor |
|---|---:|---:|---:|---:|---:|
| Background augmentation | 9/10 (90.0%) | 24/30 (80.0%) | 9/10 (90.0%) | 6/10 (60.0%) | 9/10 (90.0%) |
| Uniform Memory | 10/10 (100.0%) | 23/30 (76.7%) | 9/10 (90.0%) | 7/10 (70.0%) | 7/10 (70.0%) |
| Action-weighted Memory | 10/10 (100.0%) | 20/30 (66.7%) | 8/10 (80.0%) | 6/10 (60.0%) | 6/10 (60.0%) |

逐案例增损与描述性任务区间：

[
  {
    "control": "background_aug",
    "method": "weighted_memory",
    "group": "Clean",
    "cases": 10,
    "difference_pp": 10.0,
    "descriptive_task_percentile2p5_pp": 0.0,
    "descriptive_task_percentile97p5_pp": 30.0,
    "gains": [
      "clean_case008"
    ],
    "losses": [],
    "net_positive_tasks": [
      8
    ],
    "net_negative_tasks": []
  },
  {
    "control": "background_aug",
    "method": "weighted_memory",
    "group": "OOD",
    "cases": 30,
    "difference_pp": -13.333333333333334,
    "descriptive_task_percentile2p5_pp": -30.0,
    "descriptive_task_percentile97p5_pp": 3.3333333333333335,
    "gains": [
      "plus_case025"
    ],
    "losses": [
      "plus_case001",
      "plus_case002",
      "plus_case014",
      "plus_case018",
      "plus_case023"
    ],
    "net_positive_tasks": [
      8
    ],
    "net_negative_tasks": [
      0,
      4,
      6,
      7
    ]
  },
  {
    "control": "background_aug",
    "method": "weighted_memory",
    "group": "Light",
    "cases": 10,
    "difference_pp": -10.0,
    "descriptive_task_percentile2p5_pp": -30.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": [
      "plus_case018"
    ],
    "net_positive_tasks": [],
    "net_negative_tasks": [
      6
    ]
  },
  {
    "control": "background_aug",
    "method": "weighted_memory",
    "group": "Background",
    "cases": 10,
    "difference_pp": 0.0,
    "descriptive_task_percentile2p5_pp": -30.0,
    "descriptive_task_percentile97p5_pp": 30.0,
    "gains": [
      "plus_case025"
    ],
    "losses": [
      "plus_case001"
    ],
    "net_positive_tasks": [
      8
    ],
    "net_negative_tasks": [
      0
    ]
  },
  {
    "control": "background_aug",
    "method": "weighted_memory",
    "group": "Sensor",
    "cases": 10,
    "difference_pp": -30.0,
    "descriptive_task_percentile2p5_pp": -60.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": [
      "plus_case002",
      "plus_case014",
      "plus_case023"
    ],
    "net_positive_tasks": [],
    "net_negative_tasks": [
      0,
      4,
      7
    ]
  },
  {
    "control": "uniform_memory",
    "method": "weighted_memory",
    "group": "Clean",
    "cases": 10,
    "difference_pp": 0.0,
    "descriptive_task_percentile2p5_pp": 0.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": [],
    "net_positive_tasks": [],
    "net_negative_tasks": []
  },
  {
    "control": "uniform_memory",
    "method": "weighted_memory",
    "group": "OOD",
    "cases": 30,
    "difference_pp": -10.0,
    "descriptive_task_percentile2p5_pp": -23.333333333333332,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": [
      "plus_case001",
      "plus_case002",
      "plus_case018"
    ],
    "net_positive_tasks": [],
    "net_negative_tasks": [
      0,
      6
    ]
  },
  {
    "control": "uniform_memory",
    "method": "weighted_memory",
    "group": "Light",
    "cases": 10,
    "difference_pp": -10.0,
    "descriptive_task_percentile2p5_pp": -30.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": [
      "plus_case018"
    ],
    "net_positive_tasks": [],
    "net_negative_tasks": [
      6
    ]
  },
  {
    "control": "uniform_memory",
    "method": "weighted_memory",
    "group": "Background",
    "cases": 10,
    "difference_pp": -10.0,
    "descriptive_task_percentile2p5_pp": -30.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": [
      "plus_case001"
    ],
    "net_positive_tasks": [],
    "net_negative_tasks": [
      0
    ]
  },
  {
    "control": "uniform_memory",
    "method": "weighted_memory",
    "group": "Sensor",
    "cases": 10,
    "difference_pp": -10.0,
    "descriptive_task_percentile2p5_pp": -30.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": [
      "plus_case002"
    ],
    "net_positive_tasks": [],
    "net_negative_tasks": [
      0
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
    "actual_net_OOD_successes": -4,
    "actual_net_positive_tasks": 1,
    "clean_difference_pp": 10.0,
    "passed": false
  },
  {
    "comparison": "vs_new_uniform_Memory",
    "rule": {
      "minimum_net_OOD_gains": 2,
      "minimum_net_positive_tasks": 2,
      "clean_nonregression": true
    },
    "actual_net_OOD_successes": -3,
    "actual_net_positive_tasks": 0,
    "clean_difference_pp": 0.0,
    "passed": false
  }
]

本轮模型cohort实际分配GPU秒：10695；旧80条参考不重计。

成功率才是控制结果；对齐loss下降不等于OOD提升。通过优先规则也不等于普遍收益或目标完成。

原native动作expert保留，只训练相同video/action LoRA与八层readers；不是从零动作头或原论文完整复现。
C0之前见过libero_all；本项目后训练仅LIBERO-10。v3final与140预留未使用。
