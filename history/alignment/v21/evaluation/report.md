# v21：背景覆盖×Memory的固定开发对照

One seed,40 exposed cases per setting/10 task-init groups; three-category LIBERO10/Long subset, not full LIBERO-Plus. Task intervals descriptive, not calibrated significance. Fixed5000 and all gains/losses retained. Pairing is initial state and RNG rules; later trajectories naturally diverge. No pooled latency from medians.

| Setting | Clean | OOD | Light | Background | Sensor |
|---|---:|---:|---:|---:|---:|
| Optical + photometric | 10/10 (100.0%) | 18/30 (60.0%) | 8/10 (80.0%) | 6/10 (60.0%) | 4/10 (40.0%) |
| Optical + photometric + Memory | 9/10 (90.0%) | 21/30 (70.0%) | 9/10 (90.0%) | 6/10 (60.0%) | 6/10 (60.0%) |
| Optical + background | 9/10 (90.0%) | 24/30 (80.0%) | 9/10 (90.0%) | 6/10 (60.0%) | 9/10 (90.0%) |
| Optical + background + Memory | 10/10 (100.0%) | 23/30 (76.7%) | 9/10 (90.0%) | 7/10 (70.0%) | 7/10 (70.0%) |

80新＋80旧实际起点、首输入与RNG/缓存/counter已审计；所有真实520失败保留。八个新评测作业均严格恢复336参数和原初始化/source；执行无额外教师、projector、增强或renderer神经输入。

逐案例增损与描述性任务区间：

[
  {
    "control": "new_aug",
    "method": "new_memory",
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
    "control": "new_aug",
    "method": "new_memory",
    "group": "OOD",
    "cases": 30,
    "difference_pp": -3.3333333333333335,
    "descriptive_task_percentile2p5_pp": -13.333333333333334,
    "descriptive_task_percentile97p5_pp": 6.666666666666667,
    "gains": [
      "plus_case025"
    ],
    "losses": [
      "plus_case014",
      "plus_case023"
    ],
    "net_positive_tasks": [
      8
    ],
    "net_negative_tasks": [
      4,
      7
    ]
  },
  {
    "control": "new_aug",
    "method": "new_memory",
    "group": "Light",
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
    "control": "new_aug",
    "method": "new_memory",
    "group": "Background",
    "cases": 10,
    "difference_pp": 10.0,
    "descriptive_task_percentile2p5_pp": 0.0,
    "descriptive_task_percentile97p5_pp": 30.0,
    "gains": [
      "plus_case025"
    ],
    "losses": [],
    "net_positive_tasks": [
      8
    ],
    "net_negative_tasks": []
  },
  {
    "control": "new_aug",
    "method": "new_memory",
    "group": "Sensor",
    "cases": 10,
    "difference_pp": -20.0,
    "descriptive_task_percentile2p5_pp": -50.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": [
      "plus_case014",
      "plus_case023"
    ],
    "net_positive_tasks": [],
    "net_negative_tasks": [
      4,
      7
    ]
  },
  {
    "control": "old_aug",
    "method": "new_aug",
    "group": "Clean",
    "cases": 10,
    "difference_pp": -10.0,
    "descriptive_task_percentile2p5_pp": -30.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": [
      "clean_case008"
    ],
    "net_positive_tasks": [],
    "net_negative_tasks": [
      8
    ]
  },
  {
    "control": "old_aug",
    "method": "new_aug",
    "group": "OOD",
    "cases": 30,
    "difference_pp": 20.0,
    "descriptive_task_percentile2p5_pp": 3.3333333333333335,
    "descriptive_task_percentile97p5_pp": 36.666666666666664,
    "gains": [
      "plus_case002",
      "plus_case013",
      "plus_case014",
      "plus_case018",
      "plus_case020",
      "plus_case023",
      "plus_case026"
    ],
    "losses": [
      "plus_case025"
    ],
    "net_positive_tasks": [
      0,
      4,
      6,
      7
    ],
    "net_negative_tasks": []
  },
  {
    "control": "old_aug",
    "method": "new_aug",
    "group": "Light",
    "cases": 10,
    "difference_pp": 10.0,
    "descriptive_task_percentile2p5_pp": 0.0,
    "descriptive_task_percentile97p5_pp": 30.0,
    "gains": [
      "plus_case018"
    ],
    "losses": [],
    "net_positive_tasks": [
      6
    ],
    "net_negative_tasks": []
  },
  {
    "control": "old_aug",
    "method": "new_aug",
    "group": "Background",
    "cases": 10,
    "difference_pp": 0.0,
    "descriptive_task_percentile2p5_pp": -30.0,
    "descriptive_task_percentile97p5_pp": 30.0,
    "gains": [
      "plus_case013"
    ],
    "losses": [
      "plus_case025"
    ],
    "net_positive_tasks": [
      4
    ],
    "net_negative_tasks": [
      8
    ]
  },
  {
    "control": "old_aug",
    "method": "new_aug",
    "group": "Sensor",
    "cases": 10,
    "difference_pp": 50.0,
    "descriptive_task_percentile2p5_pp": 20.0,
    "descriptive_task_percentile97p5_pp": 80.0,
    "gains": [
      "plus_case002",
      "plus_case014",
      "plus_case020",
      "plus_case023",
      "plus_case026"
    ],
    "losses": [],
    "net_positive_tasks": [
      0,
      4,
      6,
      7,
      8
    ],
    "net_negative_tasks": []
  },
  {
    "control": "old_memory",
    "method": "new_memory",
    "group": "Clean",
    "cases": 10,
    "difference_pp": 10.0,
    "descriptive_task_percentile2p5_pp": 0.0,
    "descriptive_task_percentile97p5_pp": 30.0,
    "gains": [
      "clean_case009"
    ],
    "losses": [],
    "net_positive_tasks": [
      9
    ],
    "net_negative_tasks": []
  },
  {
    "control": "old_memory",
    "method": "new_memory",
    "group": "OOD",
    "cases": 30,
    "difference_pp": 6.666666666666667,
    "descriptive_task_percentile2p5_pp": 0.0,
    "descriptive_task_percentile97p5_pp": 16.666666666666668,
    "gains": [
      "plus_case002",
      "plus_case013"
    ],
    "losses": [],
    "net_positive_tasks": [
      0,
      4
    ],
    "net_negative_tasks": []
  },
  {
    "control": "old_memory",
    "method": "new_memory",
    "group": "Light",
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
    "control": "old_memory",
    "method": "new_memory",
    "group": "Background",
    "cases": 10,
    "difference_pp": 10.0,
    "descriptive_task_percentile2p5_pp": 0.0,
    "descriptive_task_percentile97p5_pp": 30.0,
    "gains": [
      "plus_case013"
    ],
    "losses": [],
    "net_positive_tasks": [
      4
    ],
    "net_negative_tasks": []
  },
  {
    "control": "old_memory",
    "method": "new_memory",
    "group": "Sensor",
    "cases": 10,
    "difference_pp": 10.0,
    "descriptive_task_percentile2p5_pp": 0.0,
    "descriptive_task_percentile97p5_pp": 30.0,
    "gains": [
      "plus_case002"
    ],
    "losses": [],
    "net_positive_tasks": [
      0
    ],
    "net_negative_tasks": []
  },
  {
    "control": "old_aug",
    "method": "old_memory",
    "group": "Clean",
    "cases": 10,
    "difference_pp": -10.0,
    "descriptive_task_percentile2p5_pp": -30.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": [
      "clean_case009"
    ],
    "net_positive_tasks": [],
    "net_negative_tasks": [
      9
    ]
  },
  {
    "control": "old_aug",
    "method": "old_memory",
    "group": "OOD",
    "cases": 30,
    "difference_pp": 10.0,
    "descriptive_task_percentile2p5_pp": 0.0,
    "descriptive_task_percentile97p5_pp": 26.666666666666668,
    "gains": [
      "plus_case018",
      "plus_case020",
      "plus_case026"
    ],
    "losses": [],
    "net_positive_tasks": [
      6,
      8
    ],
    "net_negative_tasks": []
  },
  {
    "control": "old_aug",
    "method": "old_memory",
    "group": "Light",
    "cases": 10,
    "difference_pp": 10.0,
    "descriptive_task_percentile2p5_pp": 0.0,
    "descriptive_task_percentile97p5_pp": 30.0,
    "gains": [
      "plus_case018"
    ],
    "losses": [],
    "net_positive_tasks": [
      6
    ],
    "net_negative_tasks": []
  },
  {
    "control": "old_aug",
    "method": "old_memory",
    "group": "Background",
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
    "control": "old_aug",
    "method": "old_memory",
    "group": "Sensor",
    "cases": 10,
    "difference_pp": 20.0,
    "descriptive_task_percentile2p5_pp": 0.0,
    "descriptive_task_percentile97p5_pp": 50.0,
    "gains": [
      "plus_case020",
      "plus_case026"
    ],
    "losses": [],
    "net_positive_tasks": [
      6,
      8
    ],
    "net_negative_tasks": []
  }
]

冻结的Memory复核优先门槛：

[
  {
    "comparison": "memory_vs_new_matched_aug",
    "rule": {
      "minimum_net_OOD_gains": 2,
      "minimum_net_positive_tasks": 2,
      "clean_nonregression": true
    },
    "actual_net_OOD_successes": -1,
    "actual_net_positive_tasks": 1,
    "clean_difference_pp": 10.0,
    "passed": false
  },
  {
    "comparison": "memory_vs_original_Memory",
    "rule": {
      "minimum_net_OOD_gains": 3,
      "minimum_net_positive_tasks": 2,
      "clean_nonregression": true
    },
    "actual_net_OOD_successes": 2,
    "actual_net_positive_tasks": 2,
    "clean_difference_pp": 10.0,
    "passed": false
  }
]

仅两项均通过才获得Memory多seed优先；通过也不等于可信显著收益或总体目标完成。数据覆盖贡献与对齐贡献分开报告，不自动续步数/加seed。

模型cohort GPU分配24156秒：smoke仅计一次，原v16不重计；142只读补测另账。

当前方法保留原native动作expert＋video/action LoRA与八层residual readers，不是从头重训动作head或S-VAM/AGRA原论文的完整复现。C0此前见过libero_all；后训练仅LIBERO-10。v3final与140预留未运行。


严格配对修正：原两个失败分片各有一条已完成clean案例的首图像哈希与锁定v16对照不同；物理状态和proprio相同，视频外观差异较小但MP4不能代替原RGB。按全部首图像不匹配规则固定这两条，各额外执行一次，原记录字节不变并单独保留。最终80条严格匹配＝60条原完整＋18条恢复＋2条输入修正。另有2条原非canonical完整、2条原中断尝试，总84次尝试。R1两GPU实际完成案例但在严格后检失败；所有四段FAILED分配和新修正GPU都计费，不能说全部Slurm作业成功。原渲染差异根因仍未知。
