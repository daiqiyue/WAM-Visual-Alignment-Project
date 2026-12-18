# v16 实际学习曲线：固定3500步

Fixed20 held-out windows/10 episodes; own moving clean targets, not control success or an external teacher score

全部既定验证点均保留，CSV含原始点与逐窗口数值，没有插值或按好坏选点。两组同预算，独立C0；memory误差相对自身移动clean目标，不能单独解释为更有用的表示或成功率。

训练访问重复不是新的独立示范。旧2000步成绩不并入这组5000步的匹配因果比较。

{
  "mean_action_loss": 0.36507021156952923,
  "mean_photometric_action_loss": -2.3150404096291544,
  "mean_photometric_readout_error": -10.569796958514367,
  "mean_photometric_memory_error": -20.899611403800144,
  "mean_background_action_loss": -4.426380207690195,
  "mean_background_readout_error": -8.612225140466133,
  "mean_background_memory_error": -21.654174371498502,
  "mean_official_optical_action_loss": -1.11598977163484,
  "mean_official_optical_readout_error": -6.774344665997834,
  "mean_official_optical_memory_error": -21.309153205492482,
  "mean_augmented_action_loss": -1.11598977163484,
  "mean_alignment_loss": -21.309153205492482,
  "mean_video_loss": -0.0027525873180000993
}

Figures: /path/to/shared/assets/cosmos_visual_alignment/figures/v16_official_memory/actual_03500
