# v19：Theia权重十分之一的单因素检查

One training seed and40 exposed development cases/10 task-init groups, known augmentation families; not full LIBERO-Plus or unseen-family/state proof. Bootstrap is descriptive, not a calibrated significance claim. Fixed5000, no outcome-selected checkpoint, all gains/losses retained.

| Setting | Clean | OOD | Light | Background | Sensor |
|---|---:|---:|---:|---:|---:|
| Memory | 9/10 (90.0%) | 21/30 (70.0%) | 9/10 (90.0%) | 6/10 (60.0%) | 6/10 (60.0%) |
| + Theia (1.74) | 10/10 (100.0%) | 20/30 (66.7%) | 8/10 (80.0%) | 6/10 (60.0%) | 6/10 (60.0%) |
| + Theia (0.174) | 10/10 (100.0%) | 17/30 (56.7%) | 7/10 (70.0%) | 5/10 (50.0%) | 5/10 (50.0%) |

40新+80旧逐案例审计通过，80个配对起点/首输入/RNG规则精确核对。执行后状态自然分歧。所有520步失败保留，无策略失败重跑。新模型独立C0，不继承旧训练。
只有Theia权重1.7419→0.17419；Memory0.1、teacher/H17当前patch、head/LoRA/原FM/LR/global clip/数据顺序相同。新模型340张量实际恢复后移除loss head，四组均检查；执行无Theia encoder。

## 原始配对变化

[
  {
    "comparison_factor": "lower_weight_vs_original_weight",
    "group": "Clean",
    "cases": 10,
    "difference_pp": 0.0,
    "descriptive_task_percentile2p5_pp": 0.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": []
  },
  {
    "comparison_factor": "lower_weight_vs_original_weight",
    "group": "OOD",
    "cases": 30,
    "difference_pp": -10.0,
    "descriptive_task_percentile2p5_pp": -23.333333333333332,
    "descriptive_task_percentile97p5_pp": 3.3333333333333335,
    "gains": [
      "plus_case007"
    ],
    "losses": [
      "plus_case009",
      "plus_case013",
      "plus_case025",
      "plus_case029"
    ]
  },
  {
    "comparison_factor": "lower_weight_vs_original_weight",
    "group": "Light",
    "cases": 10,
    "difference_pp": -10.0,
    "descriptive_task_percentile2p5_pp": -30.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": [
      "plus_case009"
    ]
  },
  {
    "comparison_factor": "lower_weight_vs_original_weight",
    "group": "Background",
    "cases": 10,
    "difference_pp": -10.0,
    "descriptive_task_percentile2p5_pp": -40.0,
    "descriptive_task_percentile97p5_pp": 20.0,
    "gains": [
      "plus_case007"
    ],
    "losses": [
      "plus_case013",
      "plus_case025"
    ]
  },
  {
    "comparison_factor": "lower_weight_vs_original_weight",
    "group": "Sensor",
    "cases": 10,
    "difference_pp": -10.0,
    "descriptive_task_percentile2p5_pp": -30.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": [
      "plus_case029"
    ]
  },
  {
    "comparison_factor": "lower_weight_vs_no_Theia",
    "group": "Clean",
    "cases": 10,
    "difference_pp": 10.0,
    "descriptive_task_percentile2p5_pp": 0.0,
    "descriptive_task_percentile97p5_pp": 30.0,
    "gains": [
      "clean_case009"
    ],
    "losses": []
  },
  {
    "comparison_factor": "lower_weight_vs_no_Theia",
    "group": "OOD",
    "cases": 30,
    "difference_pp": -13.333333333333334,
    "descriptive_task_percentile2p5_pp": -30.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": [
      "plus_case009",
      "plus_case018",
      "plus_case020",
      "plus_case025"
    ]
  },
  {
    "comparison_factor": "lower_weight_vs_no_Theia",
    "group": "Light",
    "cases": 10,
    "difference_pp": -20.0,
    "descriptive_task_percentile2p5_pp": -50.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": [
      "plus_case009",
      "plus_case018"
    ]
  },
  {
    "comparison_factor": "lower_weight_vs_no_Theia",
    "group": "Background",
    "cases": 10,
    "difference_pp": -10.0,
    "descriptive_task_percentile2p5_pp": -30.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": [
      "plus_case025"
    ]
  },
  {
    "comparison_factor": "lower_weight_vs_no_Theia",
    "group": "Sensor",
    "cases": 10,
    "difference_pp": -10.0,
    "descriptive_task_percentile2p5_pp": -30.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": [
      "plus_case020"
    ]
  }
]

新cohort六个GPU作业共10896秒；旧v18/v16成本不重记。四组latency分别报告，未保存raw chunk timings所以pooled median unavailable。
未见新结果前固定全部案例和5000 checkpoint；本次仅开发实验，v3final未重跑、140预留未运行、没有新三seed。
