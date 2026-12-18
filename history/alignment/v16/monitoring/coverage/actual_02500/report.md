# v16 实际2500次更新的数据覆盖

Dataset and official evaluation task numbering differ; joined by exact canonical instruction, never equal integer alone

quarters of demonstration length in converted indices, not semantic task-stage labels

所有统计来自实际已写出的更新行，而非未消费的缓存或作业计划。覆盖各episode位置不等于已标注抓取/放置等语义阶段。两组序列和增强metadata逐条一致。

每次更新包括clean与增强actionFM；原有clean videoFM仅在窗口真实future全有效时应用。该条件未因方法改变。

训练/验证原308/71 episode划分仍独立；只使用10个固定验证episode做离线曲线。旧开发闭环物理起点是否与训练重合仍未核实。

重复同一窗口和不同噪声不计新示范。实际访问表见all_actual_visits.csv，任务编号对应见per_task.csv。

[
  {
    "model": "native_official_aug",
    "optimizer_updates": 2500,
    "unique_real_windows": 1987,
    "unique_train_episodes": 308,
    "original_validation_episodes_excluded": 71,
    "fixed_offline_validation_episodes": 10,
    "episode_quarter_counts": {
      "0": 626,
      "1": 637,
      "2": 651,
      "3": 586
    },
    "augmentation_branches": {
      "original_v8": 1247,
      "official_external_optical": 1253
    },
    "actual_optical_joint_cells": 50,
    "actual_optical_joint_cell_counts": {
      "gaussian_blur:severity4": 24,
      "glass_blur:severity9": 27,
      "fog:severity3": 26,
      "zoom_blur:severity4": 27,
      "gaussian_blur:severity2": 16,
      "zoom_blur:severity7": 25,
      "motion_blur:severity3": 21,
      "zoom_blur:severity6": 20,
      "zoom_blur:severity5": 22,
      "glass_blur:severity7": 36,
      "fog:severity8": 32,
      "motion_blur:severity2": 22,
      "glass_blur:severity5": 30,
      "motion_blur:severity8": 23,
      "fog:severity5": 24,
      "gaussian_blur:severity3": 19,
      "motion_blur:severity6": 19,
      "glass_blur:severity1": 26,
      "motion_blur:severity10": 20,
      "motion_blur:severity5": 26,
      "motion_blur:severity1": 21,
      "gaussian_blur:severity5": 24,
      "fog:severity10": 33,
      "gaussian_blur:severity8": 20,
      "fog:severity6": 20,
      "gaussian_blur:severity6": 20,
      "gaussian_blur:severity10": 30,
      "glass_blur:severity10": 36,
      "gaussian_blur:severity9": 30,
      "gaussian_blur:severity1": 33,
      "gaussian_blur:severity7": 28,
      "glass_blur:severity4": 21,
      "glass_blur:severity8": 29,
      "zoom_blur:severity10": 27,
      "fog:severity1": 25,
      "fog:severity7": 26,
      "glass_blur:severity2": 28,
      "zoom_blur:severity9": 23,
      "zoom_blur:severity8": 27,
      "fog:severity4": 37,
      "glass_blur:severity6": 22,
      "motion_blur:severity4": 19,
      "zoom_blur:severity3": 23,
      "motion_blur:severity7": 25,
      "fog:severity9": 23,
      "motion_blur:severity9": 21,
      "zoom_blur:severity1": 29,
      "fog:severity2": 24,
      "zoom_blur:severity2": 23,
      "glass_blur:severity3": 21
    },
    "original_clean_video_FM_updates": 2429,
    "updates_prefix_sha256": "db2d2067a514ae8e8a7524d7915324f376acf800bb35e758b16732103b47bcff"
  },
  {
    "model": "native_official_memory",
    "optimizer_updates": 2500,
    "unique_real_windows": 1987,
    "unique_train_episodes": 308,
    "original_validation_episodes_excluded": 71,
    "fixed_offline_validation_episodes": 10,
    "episode_quarter_counts": {
      "0": 626,
      "1": 637,
      "2": 651,
      "3": 586
    },
    "augmentation_branches": {
      "original_v8": 1247,
      "official_external_optical": 1253
    },
    "actual_optical_joint_cells": 50,
    "actual_optical_joint_cell_counts": {
      "gaussian_blur:severity4": 24,
      "glass_blur:severity9": 27,
      "fog:severity3": 26,
      "zoom_blur:severity4": 27,
      "gaussian_blur:severity2": 16,
      "zoom_blur:severity7": 25,
      "motion_blur:severity3": 21,
      "zoom_blur:severity6": 20,
      "zoom_blur:severity5": 22,
      "glass_blur:severity7": 36,
      "fog:severity8": 32,
      "motion_blur:severity2": 22,
      "glass_blur:severity5": 30,
      "motion_blur:severity8": 23,
      "fog:severity5": 24,
      "gaussian_blur:severity3": 19,
      "motion_blur:severity6": 19,
      "glass_blur:severity1": 26,
      "motion_blur:severity10": 20,
      "motion_blur:severity5": 26,
      "motion_blur:severity1": 21,
      "gaussian_blur:severity5": 24,
      "fog:severity10": 33,
      "gaussian_blur:severity8": 20,
      "fog:severity6": 20,
      "gaussian_blur:severity6": 20,
      "gaussian_blur:severity10": 30,
      "glass_blur:severity10": 36,
      "gaussian_blur:severity9": 30,
      "gaussian_blur:severity1": 33,
      "gaussian_blur:severity7": 28,
      "glass_blur:severity4": 21,
      "glass_blur:severity8": 29,
      "zoom_blur:severity10": 27,
      "fog:severity1": 25,
      "fog:severity7": 26,
      "glass_blur:severity2": 28,
      "zoom_blur:severity9": 23,
      "zoom_blur:severity8": 27,
      "fog:severity4": 37,
      "glass_blur:severity6": 22,
      "motion_blur:severity4": 19,
      "zoom_blur:severity3": 23,
      "motion_blur:severity7": 25,
      "fog:severity9": 23,
      "motion_blur:severity9": 21,
      "zoom_blur:severity1": 29,
      "fog:severity2": 24,
      "zoom_blur:severity2": 23,
      "glass_blur:severity3": 21
    },
    "original_clean_video_FM_updates": 2429,
    "updates_prefix_sha256": "ae47aa4759c838c6f7553560162ddcbf288e46666e8fd8bde1b1731d0dd47346"
  }
]
