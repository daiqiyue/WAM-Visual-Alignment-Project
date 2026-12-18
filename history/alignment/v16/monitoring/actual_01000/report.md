# v16 实际学习曲线：固定1000步

Fixed20 held-out windows/10 episodes; own moving clean targets, not control success or an external teacher score

全部既定验证点均保留，CSV含原始点与逐窗口数值，没有插值或按好坏选点。两组同预算，独立C0；memory误差相对自身移动clean目标，不能单独解释为更有用的表示或成功率。

训练访问重复不是新的独立示范。旧2000步成绩不并入这组5000步的匹配因果比较。

{
  "mean_action_loss": -0.8092820758092145,
  "mean_photometric_action_loss": -2.3400455967962253,
  "mean_photometric_readout_error": -2.907761726953162,
  "mean_photometric_memory_error": -6.872038802449065,
  "mean_background_action_loss": -3.178978728607962,
  "mean_background_readout_error": -2.4313183309094932,
  "mean_background_memory_error": -7.800456320161175,
  "mean_official_optical_action_loss": -1.2374877991075728,
  "mean_official_optical_readout_error": -1.3201248441825242,
  "mean_official_optical_memory_error": -5.17252824524509,
  "mean_augmented_action_loss": -1.2374877991075728,
  "mean_alignment_loss": -5.17252824524509,
  "mean_video_loss": 0.13790728205005376
}

Figures: /path/to/shared/assets/cosmos_visual_alignment/figures/v16_official_memory/actual_01000
