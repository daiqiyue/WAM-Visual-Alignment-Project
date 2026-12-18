# v16 实际学习曲线：固定2000步

Fixed20 held-out windows/10 episodes; own moving clean targets, not control success or an external teacher score

全部既定验证点均保留，CSV含原始点与逐窗口数值，没有插值或按好坏选点。两组同预算，独立C0；memory误差相对自身移动clean目标，不能单独解释为更有用的表示或成功率。

训练访问重复不是新的独立示范。旧2000步成绩不并入这组5000步的匹配因果比较。

{
  "mean_action_loss": 0.5374149407590734,
  "mean_photometric_action_loss": -3.948948439928379,
  "mean_photometric_readout_error": -8.557348052445214,
  "mean_photometric_memory_error": -16.35682005097171,
  "mean_background_action_loss": -6.700109917937425,
  "mean_background_readout_error": -7.238294847711235,
  "mean_background_memory_error": -17.507902561559195,
  "mean_official_optical_action_loss": 0.48737827364961905,
  "mean_official_optical_readout_error": -4.8118563236061895,
  "mean_official_optical_memory_error": -13.80085835183773,
  "mean_augmented_action_loss": 0.48737827364961905,
  "mean_alignment_loss": -13.80085835183773,
  "mean_video_loss": -0.08254692294445976
}

Figures: /path/to/shared/assets/cosmos_visual_alignment/figures/v16_official_memory/actual_02000
