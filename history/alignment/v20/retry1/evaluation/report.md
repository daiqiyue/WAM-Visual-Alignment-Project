# v20：固定C0目标的完整开发结果

One seed,40 exposed cases/10 task-init groups; three-category LIBERO10/Long subset, not fullLIBEROPlus or unseen-family/state proof. Task bootstrap descriptive, not a calibrated significance claim. Fixed5000, all gains/losses retained.

| Setting | Clean | OOD | Light | Background | Sensor |
|---|---:|---:|---:|---:|---:|
| Moving clean target | 9/10 (90.0%) | 21/30 (70.0%) | 9/10 (90.0%) | 6/10 (60.0%) | 6/10 (60.0%) |
| Fixed C0 target | 10/10 (100.0%) | 18/30 (60.0%) | 9/10 (90.0%) | 4/10 (40.0%) | 5/10 (50.0%) |

40新＋40旧实际配对起点、首输入与RNG/缓存/counter已审计；执行后状态自然分歧，所有520步真实失败保留。四组实际恢复336参数；推理无额外teacher/projector。

[
  {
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
    "group": "OOD",
    "cases": 30,
    "difference_pp": -10.0,
    "descriptive_task_percentile2p5_pp": -26.666666666666668,
    "descriptive_task_percentile97p5_pp": 6.666666666666667,
    "gains": [
      "plus_case002"
    ],
    "losses": [
      "plus_case007",
      "plus_case020",
      "plus_case025",
      "plus_case026"
    ]
  },
  {
    "group": "Light",
    "cases": 10,
    "difference_pp": 0.0,
    "descriptive_task_percentile2p5_pp": 0.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": []
  },
  {
    "group": "Background",
    "cases": 10,
    "difference_pp": -20.0,
    "descriptive_task_percentile2p5_pp": -50.0,
    "descriptive_task_percentile97p5_pp": 0.0,
    "gains": [],
    "losses": [
      "plus_case007",
      "plus_case025"
    ]
  },
  {
    "group": "Sensor",
    "cases": 10,
    "difference_pp": -10.0,
    "descriptive_task_percentile2p5_pp": -40.0,
    "descriptive_task_percentile97p5_pp": 20.0,
    "gains": [
      "plus_case002"
    ],
    "losses": [
      "plus_case020",
      "plus_case026"
    ]
  }
]

完整新GPU分配13739秒，包括首设备故障326秒和smoke内32次discarded拟合诊断；旧实验不重复计费。原始chunk timings未保存，pooled median unavailable。

这是一个独立C0继续训练对照，只有目标来源改变。不是S-VAM完整自生成目标、原AGRA完整复现或新动作头；原视频/动作FM及未来Gaussian接口保留。v3final与140预留未运行。
