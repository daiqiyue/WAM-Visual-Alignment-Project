# v16 实际学习曲线：固定5000步

Fixed20 held-out windows/10 episodes; own moving clean targets, not control success or an external teacher score

全部既定验证点均保留，CSV含原始点与逐窗口数值，没有插值或按好坏选点。两组同预算，独立C0；memory误差相对自身移动clean目标，不能单独解释为更有用的表示或成功率。

训练访问重复不是新的独立示范。旧2000步成绩不并入这组5000步的匹配因果比较。

{
  "mean_action_loss": -0.06939754620273186,
  "mean_photometric_action_loss": -1.9074807876673483,
  "mean_photometric_readout_error": -10.961551948115211,
  "mean_photometric_memory_error": -23.739871996627627,
  "mean_background_action_loss": -4.503433724282491,
  "mean_background_readout_error": -8.773977880740913,
  "mean_background_memory_error": -24.978274134084057,
  "mean_official_optical_action_loss": -3.629786877704466,
  "mean_official_optical_readout_error": -8.100779703759976,
  "mean_official_optical_memory_error": -26.11268146762655,
  "mean_augmented_action_loss": -3.629786877704466,
  "mean_alignment_loss": -26.11268146762655,
  "mean_video_loss": -0.07700025263882582
}

Figures: /path/to/shared/assets/cosmos_visual_alignment/figures/v16_official_memory/actual_05000
