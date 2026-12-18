# v20已完成：固定C0目标未带来净OOD控制收益

记录时间：2026-11-10T03:52:00.231036+00:00。独立同C0、seed0、固定5,000步训练及40条新开发rollout全部完成，CPU6914970/26秒终审通过，复用40条旧Memory案例；全部80条有效、0基础设施错误。新12条真实策略失败保留，未为改善成绩重跑。

## 实际成功数

| 类别 | 原Moving-clean Memory | Fixed-C0 Memory |
|---|---:|---:|
| Clean | 9/10 (90.0%) | 10/10 (100.0%) |
| OOD | 21/30 (70.0%) | 18/30 (60.0%) |
| Light | 9/10 (90.0%) | 9/10 (90.0%) |
| Background | 6/10 (60.0%) | 4/10 (40.0%) |
| Sensor | 6/10 (60.0%) | 5/10 (50.0%) |

这是已暴露的单seed、40案例、10任务起点开发子集；三类视觉扰动来自与LIBERO-10/Long对应的LIBERO-Plus子集，不是完整benchmark或新的未见测试。C0发布模型见过libero_all，后训练仅LIBERO-10。

OOD新增成功仅`plus_case002`，新增损失`plus_case007/020/025/026`，净少3例（−10个百分点）；clean新增成功`clean_case009`。描述性任务重采样区间[−26.67,+6.67]个百分点包含0，不能声称总体显著变差，也没有净收益证据。所有gain/loss与其余不变案例均保留。

全部40初始物理状态与输入配对精确，counter/cache/RNG沿用冻结原协议；执行后状态自然分歧，不能说整段处于同一状态。每组336张量实际恢复精确、完整训练optimizer/RNG/loss恢复通过，无额外在线教师/projector；原动作DiT与动作归一化/重规划不改。

## 离线表示与控制的差别

两个5,000端点都完成原71保留episode/142窗口补测。原20窗口已有标量全部精确复现：基线313项，新模型含额外固定C0列共398项；CPU6915020/4秒已汇总，2图实际AI查看。原20学习曲线没有拼入142均值。

新模型相对原Memory的142 micro变化：clean动作loss+0.71%、光学+1.61%、背景+2.59%、视频−0.12%。相同固定C0参照下，clean记忆距离−54.88%、光学−1.55%、背景+7.20%；clean更近与背景更远的符号在全部71个episode都出现。OWN-clean一致性误差另为+19.64%，不得冒充固定目标指标。

这些现象与本轮背景控制退化方向一致，但仍不能推出单一表示变化造成失败。目标拟合、特征更相似和动作改变都不能替代控制成功。后期固定目标仍改善约2.03%（3,500→5,000），不足以证明平台期，也不构成自动加步数的理由。

## 费用、录像和下一步

本轮完整费用：训练/闭环模型队列含首故障 **13,739 GPU秒**＋独立验证原生缓存 **1,001秒**＋两个142模型只读补测 **962秒**＝**15,702 GPU秒（4.36 GPU小时）**。原v16/v19复用成本没有重复计入。CPU调度失败、恢复与小日志全部保留；CPU费用不混成GPU时间。独立推理延迟本轮未另测，不能拿整个rollout作业时长冒充推理延迟。

全部40组/80段既有录像已由CPU6914974/122秒提取固定pre-action帧，未新增rollout。当前只实际AI审阅clean000..004共5张，剩余35张待按编号继续；人类审阅0、完整视频播放0。稀疏截图可能漏掉接触/放下/关抽屉等事件，last不是保证的terminal observation。

预先priority规则已由CPU6914973/1秒执行：净OOD−3、不满足复核门槛，**不扩展这条固定C0分支的seed或继续盲目长训**。先读完全部40配对截图及既有曲线，再决定一个后续控制变量；尚未选择或提交新方法。目标“明显改善OOD并接近clean”仍未达到，项目继续。v3final不补跑、不用于新调参，140预留仍not run。

完整数据：[逐案配对](/path/to/Conv_AI/alignment/v20/retry1/evaluation/paired_cases.csv)；[142配对报告](/path/to/Conv_AI/alignment/v20/retry1/diagnostics/validation71/comparison_actual142/report.md)；[录像提取](/path/to/Conv_AI/alignment/v20/retry1/diagnostics/all_case_videos/summary.json)。

![全部成功率](/path/to/shared/assets/cosmos_visual_alignment/figures/v20_fixed_C0_target/CPU_6914970/success_rates.png)
