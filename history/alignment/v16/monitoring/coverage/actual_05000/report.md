# v16 实际5000次更新的数据覆盖

Dataset and official evaluation task numbering differ; joined by exact canonical instruction, never equal integer alone

quarters of demonstration length in converted indices, not semantic task-stage labels

所有统计来自实际已写出的更新行，而非未消费的缓存或作业计划。覆盖各episode位置不等于已标注抓取/放置等语义阶段。两组序列和增强metadata逐条一致。

每次更新包括clean与增强actionFM；原有clean videoFM仅在窗口真实future全有效时应用。该条件未因方法改变。

训练/验证原308/71 episode划分仍独立；只使用10个固定验证episode做离线曲线。旧开发闭环物理起点是否与训练重合仍未核实。

重复同一窗口和不同噪声不计新示范。实际访问表见all_actual_visits.csv，任务编号对应见per_task.csv。

[
  {
    "model": "native_official_aug",
    "optimizer_updates": 5000,
    "unique_real_windows": 1987,
    "unique_train_episodes": 308,
    "original_validation_episodes_excluded": 71,
    "fixed_offline_validation_episodes": 10,
    "episode_quarter_counts": {
      "0": 1246,
      "1": 1313,
      "2": 1276,
      "3": 1165
    },
    "augmentation_branches": {
      "original_v8": 2509,
      "official_external_optical": 2491
    },
    "actual_optical_joint_cells": 50,
    "actual_optical_joint_cell_counts": {
      "gaussian_blur:severity4": 47,
      "glass_blur:severity9": 47,
      "fog:severity3": 53,
      "zoom_blur:severity4": 59,
      "gaussian_blur:severity2": 37,
      "zoom_blur:severity7": 48,
      "motion_blur:severity3": 49,
      "zoom_blur:severity6": 46,
      "zoom_blur:severity5": 48,
      "glass_blur:severity7": 53,
      "fog:severity8": 63,
      "motion_blur:severity2": 36,
      "glass_blur:severity5": 54,
      "motion_blur:severity8": 52,
      "fog:severity5": 44,
      "gaussian_blur:severity3": 52,
      "motion_blur:severity6": 43,
      "glass_blur:severity1": 56,
      "motion_blur:severity10": 49,
      "motion_blur:severity5": 55,
      "motion_blur:severity1": 54,
      "gaussian_blur:severity5": 45,
      "fog:severity10": 63,
      "gaussian_blur:severity8": 37,
      "fog:severity6": 39,
      "gaussian_blur:severity6": 50,
      "gaussian_blur:severity10": 48,
      "glass_blur:severity10": 56,
      "gaussian_blur:severity9": 56,
      "gaussian_blur:severity1": 56,
      "gaussian_blur:severity7": 45,
      "glass_blur:severity4": 48,
      "glass_blur:severity8": 48,
      "zoom_blur:severity10": 49,
      "fog:severity1": 49,
      "fog:severity7": 46,
      "glass_blur:severity2": 53,
      "zoom_blur:severity9": 51,
      "zoom_blur:severity8": 58,
      "fog:severity4": 56,
      "glass_blur:severity6": 50,
      "motion_blur:severity4": 45,
      "zoom_blur:severity3": 46,
      "motion_blur:severity7": 54,
      "fog:severity9": 55,
      "motion_blur:severity9": 47,
      "zoom_blur:severity1": 62,
      "fog:severity2": 44,
      "zoom_blur:severity2": 55,
      "glass_blur:severity3": 35
    },
    "original_clean_video_FM_updates": 4878,
    "updates_prefix_sha256": "72c69d5e78f907d827798ea8e4807a00d336e3ad4fbf477f6c4933c422ea4594"
  },
  {
    "model": "native_official_memory",
    "optimizer_updates": 5000,
    "unique_real_windows": 1987,
    "unique_train_episodes": 308,
    "original_validation_episodes_excluded": 71,
    "fixed_offline_validation_episodes": 10,
    "episode_quarter_counts": {
      "0": 1246,
      "1": 1313,
      "2": 1276,
      "3": 1165
    },
    "augmentation_branches": {
      "original_v8": 2509,
      "official_external_optical": 2491
    },
    "actual_optical_joint_cells": 50,
    "actual_optical_joint_cell_counts": {
      "gaussian_blur:severity4": 47,
      "glass_blur:severity9": 47,
      "fog:severity3": 53,
      "zoom_blur:severity4": 59,
      "gaussian_blur:severity2": 37,
      "zoom_blur:severity7": 48,
      "motion_blur:severity3": 49,
      "zoom_blur:severity6": 46,
      "zoom_blur:severity5": 48,
      "glass_blur:severity7": 53,
      "fog:severity8": 63,
      "motion_blur:severity2": 36,
      "glass_blur:severity5": 54,
      "motion_blur:severity8": 52,
      "fog:severity5": 44,
      "gaussian_blur:severity3": 52,
      "motion_blur:severity6": 43,
      "glass_blur:severity1": 56,
      "motion_blur:severity10": 49,
      "motion_blur:severity5": 55,
      "motion_blur:severity1": 54,
      "gaussian_blur:severity5": 45,
      "fog:severity10": 63,
      "gaussian_blur:severity8": 37,
      "fog:severity6": 39,
      "gaussian_blur:severity6": 50,
      "gaussian_blur:severity10": 48,
      "glass_blur:severity10": 56,
      "gaussian_blur:severity9": 56,
      "gaussian_blur:severity1": 56,
      "gaussian_blur:severity7": 45,
      "glass_blur:severity4": 48,
      "glass_blur:severity8": 48,
      "zoom_blur:severity10": 49,
      "fog:severity1": 49,
      "fog:severity7": 46,
      "glass_blur:severity2": 53,
      "zoom_blur:severity9": 51,
      "zoom_blur:severity8": 58,
      "fog:severity4": 56,
      "glass_blur:severity6": 50,
      "motion_blur:severity4": 45,
      "zoom_blur:severity3": 46,
      "motion_blur:severity7": 54,
      "fog:severity9": 55,
      "motion_blur:severity9": 47,
      "zoom_blur:severity1": 62,
      "fog:severity2": 44,
      "zoom_blur:severity2": 55,
      "glass_blur:severity3": 35
    },
    "original_clean_video_FM_updates": 4878,
    "updates_prefix_sha256": "d83dc3f456526ec5d8e4efa04c11e3489eafe626d198b80e4d209207a84ca27f"
  }
]
