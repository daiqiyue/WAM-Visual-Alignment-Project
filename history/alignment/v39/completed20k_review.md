# 20k动作可见投影：完成结果及下一步

两组各40条固定开发rollout全部完成，八个GPU作业和严格CPU汇总均成功。全部视频、实际step-limit失败、初始状态/RNG规则和原始动作记录保留；无基础设施错误被当作策略失败，也没有为了改成绩重跑。

| 同结构方法 | Clean | 光照 | 背景纹理 | 传感器 | OOD |
|---|---:|---:|---:|---:|---:|
| P无对齐控制 | 0/10 | 0/10 | 0/10 | 0/10 | 0/30 |
| P + Theia监督 | 2/10 | 0/10 | 0/10 | 0/10 | 0/30 |

Theia在clean任务6、7新增成功，没有clean新增失败；OOD无新增成功或失败。这个seed、这些案例上没有观察到OOD净收益。两组都处于OOD零成功的底部，不能据此称为等效，或断言对齐/未来表示没有信息。对全零观察做任务bootstrap得到[0,0]只是条件重采样的退化结果，不是总体真实效应必为零的置信证据。

作为相同40案例的背景参考，未加P的随机动作头无对齐clean5/10、OOD5/30，Theia版clean4/10、OOD2/30；warm参考clean10/10、OOD17/30。只有各自同结构的Theia/控制可以用于描述alignment差别；不同头、初始化及训练范围之间不能把差异归因于单一loss或P瓶颈。

已完成的142窗/71独立验证episodes上，动作FM控制0.109089716、Theia0.101478555，Theia低6.977%，但这没有转化为本次OOD成功率。辅助cosine loss0.569088184也不是语义理解充分或控制鲁棒性的证明。所有历史波动保留，不以单个终点称收敛。

80条新增评测实际分配6.608611 GPU-hours。resident policy每8动作chunk的耗时中位数控制0.259463秒、Theia0.256028秒，p95分别0.454949/0.461511秒；两组Torch峰值22,302,615,040bytes。执行不调用标签教师，P保留。耗时排除renderer/IPC，节点/负载不受控，不能将这两组微小差异当加速收益。

训练只使用clean LIBERO-10：308个训练episodes；71个验证episodes独立保留。发布视频C0见过libero_all。本评测为一个训练seed、LIBERO-10/Long对应的三类已暴露视觉开发子集，不是完整LIBERO-Plus或未见final。原v3/v4结果、协议和checkpoint不改写。

**下一步决定：保持已锁定v46的两组50k匹配实验，暂不增加第三种P结构或新的超参数组合。** 该预算是在查看本次OOD成绩之前根据clean学习曲线批准，当前没有重新选择checkpoint/案例。当前clean基础能力很弱，50k结果用于检验更充分训练是否能改善；不预先保证会改善，也不自动延长到更大预算。同时CPU7098883正从全部十任务的既有clean录像提取固定帧，实际图像查看完成之前不声称失败机制。

[80条完成凭据](continuation_evaluation_completion.json) · [全部原始案例/视频](continuation_results/rollouts.csv) · [配对得失](continuation_results/paired_cases.json) · [五模型匹配统计](../paired_head_comparison_20261115/findings.md) · [50k先验准入](../v46/decision_after20000.json)

## 既有录像审阅补充已完成

CPU7098883完成187秒；全部十任务的两组clean录像固定帧均已实际AI查看，包含两条成功案例。策略可接近或搬动物体，但多例未完成抓取/转移或多步后续条件；这不是统一根因诊断，也不是人工评审。[全部观察与来源](diagnostics/clean20k_review_v1/findings.md)。
