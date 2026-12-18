# v16 实际学习曲线：固定2500步

Fixed20 held-out windows/10 episodes; own moving clean targets, not control success or an external teacher score

全部既定验证点均保留，CSV含原始点与逐窗口数值，没有插值或按好坏选点。两组同预算，独立C0；memory误差相对自身移动clean目标，不能单独解释为更有用的表示或成功率。

训练访问重复不是新的独立示范。旧2000步成绩不并入这组5000步的匹配因果比较。

{
  "mean_action_loss": 0.17327228195684885,
  "mean_photometric_action_loss": -2.1569510040604922,
  "mean_photometric_readout_error": -9.939483101726687,
  "mean_photometric_memory_error": -18.44877676479255,
  "mean_background_action_loss": -5.8891028880596945,
  "mean_background_readout_error": -8.48441484855872,
  "mean_background_memory_error": -19.452068776938315,
  "mean_official_optical_action_loss": -0.46622627771899516,
  "mean_official_optical_readout_error": -6.079894033736711,
  "mean_official_optical_memory_error": -16.893741771455804,
  "mean_augmented_action_loss": -0.46622627771899516,
  "mean_alignment_loss": -16.893741771455804,
  "mean_video_loss": 0.00939477737273986
}

Figures: /path/to/shared/assets/cosmos_visual_alignment/figures/v16_official_memory/actual_02500
