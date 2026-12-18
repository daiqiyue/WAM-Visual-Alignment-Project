# v16 实际3500次更新的数据覆盖

Dataset and official evaluation task numbering differ; joined by exact canonical instruction, never equal integer alone

quarters of demonstration length in converted indices, not semantic task-stage labels

所有统计来自实际已写出的更新行，而非未消费的缓存或作业计划。覆盖各episode位置不等于已标注抓取/放置等语义阶段。两组序列和增强metadata逐条一致。

每次更新包括clean与增强actionFM；原有clean videoFM仅在窗口真实future全有效时应用。该条件未因方法改变。

训练/验证原308/71 episode划分仍独立；只使用10个固定验证episode做离线曲线。旧开发闭环物理起点是否与训练重合仍未核实。

重复同一窗口和不同噪声不计新示范。实际访问表见all_actual_visits.csv，任务编号对应见per_task.csv。

[
  {
    "model": "native_official_aug",
    "optimizer_updates": 3500,
    "unique_real_windows": 1987,
    "unique_train_episodes": 308,
    "original_validation_episodes_excluded": 71,
    "fixed_offline_validation_episodes": 10,
    "episode_quarter_counts": {
      "0": 869,
      "1": 924,
      "2": 877,
      "3": 830
    },
    "augmentation_branches": {
      "original_v8": 1750,
      "official_external_optical": 1750
    },
    "actual_optical_joint_cells": 50,
    "actual_optical_joint_cell_counts": {
      "gaussian_blur:severity4": 30,
      "glass_blur:severity9": 35,
      "fog:severity3": 36,
      "zoom_blur:severity4": 39,
      "gaussian_blur:severity2": 23,
      "zoom_blur:severity7": 34,
      "motion_blur:severity3": 32,
      "zoom_blur:severity6": 36,
      "zoom_blur:severity5": 30,
      "glass_blur:severity7": 43,
      "fog:severity8": 41,
      "motion_blur:severity2": 28,
      "glass_blur:severity5": 36,
      "motion_blur:severity8": 38,
      "fog:severity5": 32,
      "gaussian_blur:severity3": 31,
      "motion_blur:severity6": 27,
      "glass_blur:severity1": 37,
      "motion_blur:severity10": 32,
      "motion_blur:severity5": 38,
      "motion_blur:severity1": 36,
      "gaussian_blur:severity5": 32,
      "fog:severity10": 43,
      "gaussian_blur:severity8": 27,
      "fog:severity6": 30,
      "gaussian_blur:severity6": 35,
      "gaussian_blur:severity10": 42,
      "glass_blur:severity10": 40,
      "gaussian_blur:severity9": 41,
      "gaussian_blur:severity1": 41,
      "gaussian_blur:severity7": 34,
      "glass_blur:severity4": 34,
      "glass_blur:severity8": 41,
      "zoom_blur:severity10": 36,
      "fog:severity1": 31,
      "fog:severity7": 33,
      "glass_blur:severity2": 37,
      "zoom_blur:severity9": 38,
      "zoom_blur:severity8": 41,
      "fog:severity4": 43,
      "glass_blur:severity6": 37,
      "motion_blur:severity4": 32,
      "zoom_blur:severity3": 29,
      "motion_blur:severity7": 37,
      "fog:severity9": 36,
      "motion_blur:severity9": 30,
      "zoom_blur:severity1": 42,
      "fog:severity2": 30,
      "zoom_blur:severity2": 39,
      "glass_blur:severity3": 25
    },
    "original_clean_video_FM_updates": 3403,
    "updates_prefix_sha256": "ec4bebc62da8dd33e8ca06b6c192f29af4b2ace33d8417b60d045336b118723f"
  },
  {
    "model": "native_official_memory",
    "optimizer_updates": 3500,
    "unique_real_windows": 1987,
    "unique_train_episodes": 308,
    "original_validation_episodes_excluded": 71,
    "fixed_offline_validation_episodes": 10,
    "episode_quarter_counts": {
      "0": 869,
      "1": 924,
      "2": 877,
      "3": 830
    },
    "augmentation_branches": {
      "original_v8": 1750,
      "official_external_optical": 1750
    },
    "actual_optical_joint_cells": 50,
    "actual_optical_joint_cell_counts": {
      "gaussian_blur:severity4": 30,
      "glass_blur:severity9": 35,
      "fog:severity3": 36,
      "zoom_blur:severity4": 39,
      "gaussian_blur:severity2": 23,
      "zoom_blur:severity7": 34,
      "motion_blur:severity3": 32,
      "zoom_blur:severity6": 36,
      "zoom_blur:severity5": 30,
      "glass_blur:severity7": 43,
      "fog:severity8": 41,
      "motion_blur:severity2": 28,
      "glass_blur:severity5": 36,
      "motion_blur:severity8": 38,
      "fog:severity5": 32,
      "gaussian_blur:severity3": 31,
      "motion_blur:severity6": 27,
      "glass_blur:severity1": 37,
      "motion_blur:severity10": 32,
      "motion_blur:severity5": 38,
      "motion_blur:severity1": 36,
      "gaussian_blur:severity5": 32,
      "fog:severity10": 43,
      "gaussian_blur:severity8": 27,
      "fog:severity6": 30,
      "gaussian_blur:severity6": 35,
      "gaussian_blur:severity10": 42,
      "glass_blur:severity10": 40,
      "gaussian_blur:severity9": 41,
      "gaussian_blur:severity1": 41,
      "gaussian_blur:severity7": 34,
      "glass_blur:severity4": 34,
      "glass_blur:severity8": 41,
      "zoom_blur:severity10": 36,
      "fog:severity1": 31,
      "fog:severity7": 33,
      "glass_blur:severity2": 37,
      "zoom_blur:severity9": 38,
      "zoom_blur:severity8": 41,
      "fog:severity4": 43,
      "glass_blur:severity6": 37,
      "motion_blur:severity4": 32,
      "zoom_blur:severity3": 29,
      "motion_blur:severity7": 37,
      "fog:severity9": 36,
      "motion_blur:severity9": 30,
      "zoom_blur:severity1": 42,
      "fog:severity2": 30,
      "zoom_blur:severity2": 39,
      "glass_blur:severity3": 25
    },
    "original_clean_video_FM_updates": 3403,
    "updates_prefix_sha256": "ac10460ce1f2075c8cebad940c495a0415a77752da5902a286bf6b37fe369d9c"
  }
]
