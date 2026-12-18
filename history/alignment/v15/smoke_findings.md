# v15 16-step smoke：实际结果

H100作业6890216已COMPLETED，分配584 GPU秒。CPU终审6890217已COMPLETED35秒并通过：336训练张量/优化器有限、覆盖与序列、全部loss/参数恢复及推理检查合格。完整2000训练和40条开发闭环尚未完成。

初始C0六项共同验证及首步动作/视频/未加权对齐loss与v14光度基线精确一致。当前观察＋未来噪声重复、相同动作噪声与时间、stop-gradient目标、原位置0–7检查通过。未加权辅助梯度实际到达30个动作LoRA和72个视频LoRA张量，首步加权辅助/动作H17梯度比0.7341；峰值显存6.58GiB。

保存恢复后336训练张量和下一步全部loss/augmentation精确相同；实际四步动作采样返回8×7，重复一致。checkpoint和动作资产在团队共享盘，代码日志在personal。

| 固定20验证窗口指标 | C0 | 16 updates |
|---|---:|---:|
| mean_action_loss | 0.038598352 | 0.038608443 |
| mean_photometric_action_loss | 0.125966023 | 0.125837941 |
| mean_background_action_loss | 0.651097495 | 0.651214862 |
| mean_photometric_readout_error | 1.006498998 | 1.006168358 |
| mean_background_readout_error | 2.300383729 | 2.301225948 |
| mean_video_loss | 0.232586028 | 0.232444176 |

16步仅验证可训练性和恢复正确性，不能用这几乎未变化的验证数值推断2000步收敛或控制鲁棒性。完整训练仍按预定2000固定终点，不根据当前loss更改实验。

完整CPU证书入口：smoke_admission.json；下一阶段作业记录：training_jobs/after_smoke.json；全局目标尚未达到。
