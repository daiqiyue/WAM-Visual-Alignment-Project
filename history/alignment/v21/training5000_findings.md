# v21：两组5,000步训练已完成并实际终审

时间：2026-11-10T07:00:00.806697+00:00。两组均为seed0、独立从同一发布C0开始，没有继承smoke、v20或彼此权重。训练/保存恢复/重复推理已实际通过，新闭环仍在进行，当前没有完整新成功率。

| Setting | Updates | Episodes / unique windows | Valid videoFM updates | GPU allocation | CPU admission |
|---|---:|---|---:|---|---|
| Optical + background | 5,000 | 308 / 1987 | 4878 | 6916208 / 7721s | 6916209 / 137s |
| Optical + background + Memory | 5,000 | 308 / 1987 | 4878 | 6916210 / 7825s | 6916211 / 89s |

每组保留336可训练张量：video/action LoRA与八层residual readers。各自的动作LoRA/readers随视频LoRA一起训练；保留原动作expert基座，不是随机新action head。原动作位置、归一化、未来Gaussian接口和四步原生采样保持不变。真实未来RGB仅供原videoFM训练标签。

本轮相对v16只改图像覆盖：原光度半支路换成同物理状态桌面纹理，原官方光学分支逐像素/元数据/seed相同。两新组分别lambda0与0.1，目标仍是moving detached clean student实际八个actor memory；没有新教师、projector或在线参考模型。

两个锁定5,000 checkpoint（大文件在团队共享盘）：

- Optical + background：[/path/to/shared/checkpoints/cosmos_visual_alignment/alignment/v21/outputs/optical_background5000_attempt0/native_official_aug/seed0/step_05000_locked.pt](/path/to/shared/checkpoints/cosmos_visual_alignment/alignment/v21/outputs/optical_background5000_attempt0/native_official_aug/seed0/step_05000_locked.pt)；SHA256 `6bfbde8ce31c46c21fe8f6dc2c7c77a063e33beb07709f2069a1fd92bc696b50`。

- Optical + background + Memory：[/path/to/shared/checkpoints/cosmos_visual_alignment/alignment/v21/outputs/optical_background5000_attempt0/native_official_memory/seed0/step_05000_locked.pt](/path/to/shared/checkpoints/cosmos_visual_alignment/alignment/v21/outputs/optical_background5000_attempt0/native_official_memory/seed0/step_05000_locked.pt)；SHA256 `78de2c4197845fee79bed8a70e6965015445fe9aff8b2e97d185e701be55e23d`。

完整参数/optimizer/RNG payload精确恢复，下一步全部loss和增强精确复现；原生重复推理shape8x7、八reader路由重复四次通过。500/1,000/2,000/3,500验证后的RNG/模式检查通过。首真实背景支路辅助梯度进入实际视频LoRA和reader，非独立丢弃projector。首样本H17加权辅助/动作梯度比约0.0409%；仅首样本，不外推全训练。

| New Memory vs matched new Aug | Relative validation change | Lower / higher dataset tasks |
|---|---:|---|
| mean_action_loss | +0.739% | 3 / 7 |
| mean_photometric_action_loss | -2.079% | 6 / 4 |
| mean_official_optical_action_loss | -3.881% | 6 / 4 |
| mean_background_action_loss | -4.704% | 8 / 2 |
| mean_video_loss | +0.009% | 2 / 8 |
| mean_alignment_loss | -34.896% | 10 / 0 |

背景动作FM的额外优势从2,500步10.622%收窄到5,000步4.704%，辅助memory误差优势却达34.896%；这些是不同目标，不能将其视为控制成功。新Memory相对原Memory的背景FM低48.000%，包含数据变化，不能全部归因于alignment。Clean略高0.739%、视频高0.009%，保留所有方向。

3,500到5,000的新Memory背景验证FM仍低13.114%、aux误差低9.988%，clean仅低0.383%。不同指标的平台程度不同，moving target也不等于固定教师收敛证据。固定5,000预算已经完成；本轮不据loss下降自动加步数或seed。

完整训练分配GPU 15546s（4.3183h）；smoke整个作业只计一次776s；加smoke为4.5339h。原Aug142补测另664s，本轮到新控制/142开始前已终态合计16986s（4.7183h）。新在跑评测尚不能计最终费用，旧结果/旧数据不重计。

[完整实测曲线与逐点CSV](/path/to/Conv_AI/alignment/v21/monitoring/actual5000_CPU_6920449/report.md)。图表为实际0/500/1,000/2,000/2,500/3,500/5,000点，两图已实际AI查看，人类0。142窗口端点单独报告，不拼入20窗口曲线。

80条新开发rollout与旧80条只读参考形成2x2对照，固定5,000不选点。全部增损、真实520失败和起点/RNG检查会保留。只有真实终态评测与CPU汇总通过才报告成功率。predeclared Memory复核优先门槛不变；通过也不是显著性或全目标完成。

发布C0见过libero_all；后训练仅LIBERO-10。该开发集仅三类视觉扰动的LIBERO-10/Long子集，不是完整LIBERO-Plus。v3final与140预留不运行。整体目标仍未达。
