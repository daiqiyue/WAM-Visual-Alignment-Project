# v16 实际2000次更新的数据覆盖

Dataset and official evaluation task numbering differ; joined by exact canonical instruction, never equal integer alone

quarters of demonstration length in converted indices, not semantic task-stage labels

所有统计来自实际已写出的更新行，而非未消费的缓存或作业计划。覆盖各episode位置不等于已标注抓取/放置等语义阶段。两组序列和增强metadata逐条一致。

每次更新包括clean与增强actionFM；原有clean videoFM仅在窗口真实future全有效时应用。该条件未因方法改变。

训练/验证原308/71 episode划分仍独立；只使用10个固定验证episode做离线曲线。旧开发闭环物理起点是否与训练重合仍未核实。

重复同一窗口和不同噪声不计新示范。实际访问表见all_actual_visits.csv，任务编号对应见per_task.csv。

[
  {
    "model": "native_official_aug",
    "optimizer_updates": 2000,
    "unique_real_windows": 1987,
    "unique_train_episodes": 308,
    "original_validation_episodes_excluded": 71,
    "fixed_offline_validation_episodes": 10,
    "episode_quarter_counts": {
      "0": 504,
      "1": 507,
      "2": 515,
      "3": 474
    },
    "augmentation_branches": {
      "original_v8": 1002,
      "official_external_optical": 998
    },
    "actual_optical_joint_cells": 50,
    "actual_optical_joint_cell_counts": {
      "gaussian_blur:severity4": 19,
      "glass_blur:severity9": 21,
      "fog:severity3": 24,
      "zoom_blur:severity4": 22,
      "gaussian_blur:severity2": 13,
      "zoom_blur:severity7": 20,
      "motion_blur:severity3": 16,
      "zoom_blur:severity6": 15,
      "zoom_blur:severity5": 20,
      "glass_blur:severity7": 29,
      "fog:severity8": 26,
      "motion_blur:severity2": 22,
      "glass_blur:severity5": 23,
      "motion_blur:severity8": 20,
      "fog:severity5": 18,
      "gaussian_blur:severity3": 16,
      "motion_blur:severity6": 11,
      "glass_blur:severity1": 23,
      "motion_blur:severity10": 19,
      "motion_blur:severity5": 21,
      "motion_blur:severity1": 18,
      "gaussian_blur:severity5": 21,
      "fog:severity10": 24,
      "gaussian_blur:severity8": 13,
      "fog:severity6": 13,
      "gaussian_blur:severity6": 16,
      "gaussian_blur:severity10": 22,
      "glass_blur:severity10": 31,
      "gaussian_blur:severity9": 22,
      "gaussian_blur:severity1": 25,
      "gaussian_blur:severity7": 24,
      "glass_blur:severity4": 17,
      "glass_blur:severity8": 23,
      "zoom_blur:severity10": 25,
      "fog:severity1": 20,
      "fog:severity7": 21,
      "glass_blur:severity2": 25,
      "zoom_blur:severity9": 19,
      "zoom_blur:severity8": 19,
      "fog:severity4": 30,
      "glass_blur:severity6": 18,
      "motion_blur:severity4": 14,
      "zoom_blur:severity3": 16,
      "motion_blur:severity7": 25,
      "fog:severity9": 18,
      "motion_blur:severity9": 14,
      "zoom_blur:severity1": 20,
      "fog:severity2": 19,
      "zoom_blur:severity2": 14,
      "glass_blur:severity3": 14
    },
    "original_clean_video_FM_updates": 1940,
    "updates_prefix_sha256": "7061de7a2d866c2348060b82741e49a56392da93d6438d6e0dd92bd5123fc047"
  },
  {
    "model": "native_official_memory",
    "optimizer_updates": 2000,
    "unique_real_windows": 1987,
    "unique_train_episodes": 308,
    "original_validation_episodes_excluded": 71,
    "fixed_offline_validation_episodes": 10,
    "episode_quarter_counts": {
      "0": 504,
      "1": 507,
      "2": 515,
      "3": 474
    },
    "augmentation_branches": {
      "original_v8": 1002,
      "official_external_optical": 998
    },
    "actual_optical_joint_cells": 50,
    "actual_optical_joint_cell_counts": {
      "gaussian_blur:severity4": 19,
      "glass_blur:severity9": 21,
      "fog:severity3": 24,
      "zoom_blur:severity4": 22,
      "gaussian_blur:severity2": 13,
      "zoom_blur:severity7": 20,
      "motion_blur:severity3": 16,
      "zoom_blur:severity6": 15,
      "zoom_blur:severity5": 20,
      "glass_blur:severity7": 29,
      "fog:severity8": 26,
      "motion_blur:severity2": 22,
      "glass_blur:severity5": 23,
      "motion_blur:severity8": 20,
      "fog:severity5": 18,
      "gaussian_blur:severity3": 16,
      "motion_blur:severity6": 11,
      "glass_blur:severity1": 23,
      "motion_blur:severity10": 19,
      "motion_blur:severity5": 21,
      "motion_blur:severity1": 18,
      "gaussian_blur:severity5": 21,
      "fog:severity10": 24,
      "gaussian_blur:severity8": 13,
      "fog:severity6": 13,
      "gaussian_blur:severity6": 16,
      "gaussian_blur:severity10": 22,
      "glass_blur:severity10": 31,
      "gaussian_blur:severity9": 22,
      "gaussian_blur:severity1": 25,
      "gaussian_blur:severity7": 24,
      "glass_blur:severity4": 17,
      "glass_blur:severity8": 23,
      "zoom_blur:severity10": 25,
      "fog:severity1": 20,
      "fog:severity7": 21,
      "glass_blur:severity2": 25,
      "zoom_blur:severity9": 19,
      "zoom_blur:severity8": 19,
      "fog:severity4": 30,
      "glass_blur:severity6": 18,
      "motion_blur:severity4": 14,
      "zoom_blur:severity3": 16,
      "motion_blur:severity7": 25,
      "fog:severity9": 18,
      "motion_blur:severity9": 14,
      "zoom_blur:severity1": 20,
      "fog:severity2": 19,
      "zoom_blur:severity2": 14,
      "glass_blur:severity3": 14
    },
    "original_clean_video_FM_updates": 1940,
    "updates_prefix_sha256": "40c2ca137b5b5485c7fd365a47960ae7ec3f68a2af4ee40685ebc89cce6854ec"
  }
]
