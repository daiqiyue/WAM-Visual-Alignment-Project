# v16 实际1000次更新的数据覆盖

Dataset and official evaluation task numbering differ; joined by exact canonical instruction, never equal integer alone

quarters of demonstration length in converted indices, not semantic task-stage labels

所有统计来自实际已写出的更新行，而非未消费的缓存或作业计划。覆盖各episode位置不等于已标注抓取/放置等语义阶段。两组序列和增强metadata逐条一致。

每次更新包括clean与增强actionFM；原有clean videoFM仅在窗口真实future全有效时应用。该条件未因方法改变。

训练/验证原308/71 episode划分仍独立；只使用10个固定验证episode做离线曲线。旧开发闭环物理起点是否与训练重合仍未核实。

重复同一窗口和不同噪声不计新示范。实际访问表见all_actual_visits.csv，任务编号对应见per_task.csv。

[
  {
    "model": "native_official_aug",
    "optimizer_updates": 1000,
    "unique_real_windows": 999,
    "unique_train_episodes": 308,
    "original_validation_episodes_excluded": 71,
    "fixed_offline_validation_episodes": 10,
    "episode_quarter_counts": {
      "0": 249,
      "1": 256,
      "2": 252,
      "3": 243
    },
    "augmentation_branches": {
      "original_v8": 517,
      "official_external_optical": 483
    },
    "actual_optical_joint_cells": 50,
    "actual_optical_joint_cell_counts": {
      "gaussian_blur:severity4": 7,
      "glass_blur:severity9": 11,
      "fog:severity3": 13,
      "zoom_blur:severity4": 12,
      "gaussian_blur:severity2": 4,
      "zoom_blur:severity7": 10,
      "motion_blur:severity3": 11,
      "zoom_blur:severity6": 9,
      "zoom_blur:severity5": 10,
      "glass_blur:severity7": 18,
      "fog:severity8": 13,
      "motion_blur:severity2": 8,
      "glass_blur:severity5": 11,
      "motion_blur:severity8": 12,
      "fog:severity5": 7,
      "gaussian_blur:severity3": 9,
      "motion_blur:severity6": 5,
      "glass_blur:severity1": 13,
      "motion_blur:severity10": 7,
      "motion_blur:severity5": 11,
      "motion_blur:severity1": 7,
      "gaussian_blur:severity5": 10,
      "fog:severity10": 9,
      "gaussian_blur:severity8": 9,
      "fog:severity6": 5,
      "gaussian_blur:severity6": 3,
      "gaussian_blur:severity10": 11,
      "glass_blur:severity10": 16,
      "gaussian_blur:severity9": 14,
      "gaussian_blur:severity1": 12,
      "gaussian_blur:severity7": 14,
      "glass_blur:severity4": 10,
      "glass_blur:severity8": 10,
      "zoom_blur:severity10": 9,
      "fog:severity1": 10,
      "fog:severity7": 10,
      "glass_blur:severity2": 14,
      "zoom_blur:severity9": 7,
      "zoom_blur:severity8": 10,
      "fog:severity4": 14,
      "glass_blur:severity6": 9,
      "motion_blur:severity4": 7,
      "zoom_blur:severity3": 10,
      "motion_blur:severity7": 11,
      "fog:severity9": 11,
      "motion_blur:severity9": 5,
      "zoom_blur:severity1": 7,
      "fog:severity2": 8,
      "zoom_blur:severity2": 5,
      "glass_blur:severity3": 5
    },
    "original_clean_video_FM_updates": 964,
    "updates_prefix_sha256": "12b32d70278251c9f737da9baddfc28f3ceed9bad0bf870850e8dec07f167b21"
  },
  {
    "model": "native_official_memory",
    "optimizer_updates": 1000,
    "unique_real_windows": 999,
    "unique_train_episodes": 308,
    "original_validation_episodes_excluded": 71,
    "fixed_offline_validation_episodes": 10,
    "episode_quarter_counts": {
      "0": 249,
      "1": 256,
      "2": 252,
      "3": 243
    },
    "augmentation_branches": {
      "original_v8": 517,
      "official_external_optical": 483
    },
    "actual_optical_joint_cells": 50,
    "actual_optical_joint_cell_counts": {
      "gaussian_blur:severity4": 7,
      "glass_blur:severity9": 11,
      "fog:severity3": 13,
      "zoom_blur:severity4": 12,
      "gaussian_blur:severity2": 4,
      "zoom_blur:severity7": 10,
      "motion_blur:severity3": 11,
      "zoom_blur:severity6": 9,
      "zoom_blur:severity5": 10,
      "glass_blur:severity7": 18,
      "fog:severity8": 13,
      "motion_blur:severity2": 8,
      "glass_blur:severity5": 11,
      "motion_blur:severity8": 12,
      "fog:severity5": 7,
      "gaussian_blur:severity3": 9,
      "motion_blur:severity6": 5,
      "glass_blur:severity1": 13,
      "motion_blur:severity10": 7,
      "motion_blur:severity5": 11,
      "motion_blur:severity1": 7,
      "gaussian_blur:severity5": 10,
      "fog:severity10": 9,
      "gaussian_blur:severity8": 9,
      "fog:severity6": 5,
      "gaussian_blur:severity6": 3,
      "gaussian_blur:severity10": 11,
      "glass_blur:severity10": 16,
      "gaussian_blur:severity9": 14,
      "gaussian_blur:severity1": 12,
      "gaussian_blur:severity7": 14,
      "glass_blur:severity4": 10,
      "glass_blur:severity8": 10,
      "zoom_blur:severity10": 9,
      "fog:severity1": 10,
      "fog:severity7": 10,
      "glass_blur:severity2": 14,
      "zoom_blur:severity9": 7,
      "zoom_blur:severity8": 10,
      "fog:severity4": 14,
      "glass_blur:severity6": 9,
      "motion_blur:severity4": 7,
      "zoom_blur:severity3": 10,
      "motion_blur:severity7": 11,
      "fog:severity9": 11,
      "motion_blur:severity9": 5,
      "zoom_blur:severity1": 7,
      "fog:severity2": 8,
      "zoom_blur:severity2": 5,
      "glass_blur:severity3": 5
    },
    "original_clean_video_FM_updates": 964,
    "updates_prefix_sha256": "2a78da5ef5aa51404ace840f0f37ce58eacadeae363bcc3bd5e8998e9f38ef25"
  }
]
