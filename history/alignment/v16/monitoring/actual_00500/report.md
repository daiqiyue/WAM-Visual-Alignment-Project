# v16 实际学习曲线：固定500步

Fixed20 held-out windows/10 episodes; own moving clean targets, not control success or an external teacher score

全部既定验证点均保留，CSV含原始点与逐窗口数值，没有插值或按好坏选点。两组同预算，独立C0；memory误差相对自身移动clean目标，不能单独解释为更有用的表示或成功率。

训练访问重复不是新的独立示范。旧2000步成绩不并入这组5000步的匹配因果比较。

{
  "mean_action_loss": -0.28369393805121046,
  "mean_photometric_action_loss": -0.9407904723453431,
  "mean_photometric_readout_error": -0.5726091863415439,
  "mean_photometric_memory_error": -1.6876685950988457,
  "mean_background_action_loss": 0.14129613483675474,
  "mean_background_readout_error": -0.44794268034947793,
  "mean_background_memory_error": -1.9260940683548444,
  "mean_official_optical_action_loss": 0.02360327505253057,
  "mean_official_optical_readout_error": -0.2002062494595891,
  "mean_official_optical_memory_error": -1.18312899755193,
  "mean_augmented_action_loss": 0.02360327505253057,
  "mean_alignment_loss": -1.18312899755193,
  "mean_video_loss": 0.07124094968318229
}

Figures: /path/to/shared/assets/cosmos_visual_alignment/figures/v16_official_memory/actual_00500
