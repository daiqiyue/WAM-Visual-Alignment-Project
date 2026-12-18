# 最新：显式深度诊断完成，未准入策略训练

30对/10任务/120相机时间点全部完成；70组去重双帧、71次教师前向。重复首序列最大差0。粗形状常保留，但背景和传感器仍改变深度；高相关不等于数值稳定或控制收益。失败与修复记录保留，总GPU442秒。新训练0、新rollout0。[实际结果](findings.md)。

---

CPU7096313 FAILED1:0/44s beforeGPU. Detected six omittedsharedLayerNormaliasnames; originalsource/plan/log preserved. PendingGPU7096332 cancelledwithoutallocation. Independentalias_v2 uses actualparameterobjectidentity andstrictloading, no inventedweights; CPUregressionandfreshpreflightnext. No newdepthresult/training/rollout.
