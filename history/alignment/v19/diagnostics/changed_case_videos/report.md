# v19低权重Theia：全部结果变化案例的已有录像诊断

CPU6912248实际COMPLETED56秒，复用旧v18逐字节相同的抽帧程序；24条已有录像、8个案例，0新GPU/rollout。8张对比图已实际AI查看，人类审阅0、完整视频播放审阅0。

Outcome-selected diagnostic union, not an unbiased test or extra performance denominator. Only5 fixed pre-action slots per video, with unavailable post-termination slots; no full playback/human review or causal same-state claim.

选择为低权重对Memory、对高权重两项对照的全部gain/loss案例并集，既展示clean/背景增益，也展示四个相对Memory的OOD损失；不把该选择当额外性能分母。

| Case | Perturbation | Memory / High / Low | Visible stage difference |
|---|---|---|---|
| clean_case009 | clean | F / S / S | 晚期放置/关门行为差异 |
| plus_case007 | table_20 | S / F / S | 点火后放置阶段差异；低权重恢复一个相对高权重的成功 |
| plus_case009 | light_49 | S / S / F | 放碗后/抽屉附近晚期停滞 |
| plus_case013 | table_27 | F / S / F | 对象选择或抓取后放置进展不同 |
| plus_case018 | light_18 | S / F / F | 第一子任务之后的第二物体阶段失败 |
| plus_case020 | view_0_0_100_0_0_initstate_0_noise_39 | S / F / F | 低权重在同为失败的轨迹中推进到更后子任务 |
| plus_case025 | table_2 | S / S / F | 第二物体晚期放置阶段差异 |
| plus_case029 | view_0_0_100_0_0_initstate_0_noise_50 | F / S / F | 抓取之后的放置/关门阶段差异 |

低权重保留clean微波炉成功并恢复一个相对高Theia的背景成功，但没有相对匹配Memory新增OOD成功，既有净损失四例不变。
两个新的低权重特有损失（light_49黑碗/抽屉、table_2双摩卡壶）主要可见差异出现在已开始操作物体之后；不能一概说完全未识别对象。
雾/暗光双物体案例出现任务阶段进展差异却仍失败，表征/动作变化不能替代任务完成证据。
没有从这些稀疏录像定位可复现实现错误；不支持仅凭画面继续扫Theia权重、增加步数或延长评测horizon。当前独立固定C0目标实验保持预先配方。

每例观察、具体不确定性和图片入口见observations.csv及AI_frame_review.json。最后帧为最后一次动作前观察，不冒充终止状态；起点和随机数规则配对，后续状态自然分歧。所有520步失败保留，不为潜在“差一点成功”延长评测或重跑。

旧v19开发结果表、checkpoint/协议/哈希和11301GPU秒不改。本项只是CPU补充诊断，当前v20固定C0目标训练与40案例协议不受该结果修改。
