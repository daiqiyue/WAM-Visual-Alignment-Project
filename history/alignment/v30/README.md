# v30 当前状态 · 已退出研究主线

2026-11-11 按用户要求撤下针对评测扰动设计的训练路线。本版本相关策略权重已删除。v14 的光度增强对照权重作为历史参考保留。v28 和 v31 原为只读诊断，无新增策略权重。历史结果、日志、录像和冻结源码快照保留用于审计。

[清理范围与实际执行记录](/path/to/Conv_AI/alignment/cleanup_20261111/README.md) · [当前视觉编码器对齐入口](/path/to/Conv_AI/alignment/VISUAL_ENCODER_ALIGNMENT.md)

以下保留旧状态快照。

---

UTC 2026-11-11T16:01:16.004713+00:00：v30固定5000／40新增开发／142验证及全部40案例四模型稀疏抽帧AI审阅完成；clean10/10、OOD22/30，弱于增强24/30和Memory23/30，主比较1获益3损失。0人类审阅／完整播放，全部8批逐案例回执与哈希保留；不扩展v30。累计13472 GPU秒。下一项只补当前采样动作目标的训练窗梯度强度／方向诊断，未开始新训练。旧正式3278／140预留不动，目标active未达。入口：[v30完成报告](/path/to/Conv_AI/alignment/v30/completed_findings.md)。以下保留历史快照。

UTC 2026-11-11T14:12:42.318794+00:00：v30原GPU6957373仍RUNNING，实际日志2621/5000。2500验证/四设置相同前缀完成（CPU6958410/9秒），308episode/1987窗口，两图实际AI查看。相对增强背景/光学FM低1.55%/0.22%，clean/video高0.18%/0.24%；相对Memory背景高10.15%，仍无一致离线优势或新控制成绩。原2500观察自然完成，下一3500观察PID3034332/session53435经ps确认运行。固定5000/40开发/142验证不变，目标active未达，旧正式/140预留不动。入口：[2500实测](/path/to/Conv_AI/alignment/v30/milestone2500_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T13:58:26.284673+00:00：v30原GPU6957373仍RUNNING，实际日志2157/5000。2000验证/四设置前缀与全部308episode/1987合格窗口核对完成（CPU6958215/26秒），两图实际AI查看。相对增强背景/光学FM低0.65%/0.62%，clean/video高0.20%/0.26%；相对Memory背景高10.81%，仍无一致离线优势或新控制成绩。原2000观察自然完成，下一2500观察PID2840852/session44862已确认运行。固定5000/40开发/142验证不变；目标active未达，旧正式/140预留不动。入口：[2000实测](/path/to/Conv_AI/alignment/v30/milestone2000_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T13:27:56.040976+00:00：v30原GPU6957373仍RUNNING，实际日志1149/5000。1000验证/四设置前缀核对完成（CPU6957821/6秒），308episode/999窗口，两图实际AI查看。相对增强clean/videoFM高0.12%/0.66%，背景/光学仅低0.27%/0.14%；相对Memory背景高5.17%，仍无一致离线优势或新控制成功率。全40案例四模型录像CPU协议6957802/15秒完成，后续只复用旧录像/原计划40新录像，当前未抽帧。固定5000/40开发/142验证不变，目标active未达，旧正式/140预留不动。入口：[1000实测](/path/to/Conv_AI/alignment/v30/milestone1000_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T13:12:39.643686+00:00：v30原GPU6957373持续RUNNING，实际日志639/5000。500验证、四设置相同输入前缀与308episode/500窗口核对完成（CPU6957683/16秒），两图实际AI查看。相对增强clean/背景/光学FM低0.17%/0.45%/1.25%，但相对Uniform三项均高约0.7%，暂无一致优势或新闭环成功率。固定5000及40开发/142验证不变，不调参/换checkpoint。目标active未达，旧正式3278/140预留不动。入口：[500步实测](/path/to/Conv_AI/alignment/v30/milestone500_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。

UTC 2026-11-11T12:55:42.735099+00:00：v30实际20窗口机制、独立零16/正16及全部336参数/optimizer/RNG恢复均CPU通过（325+357 GPU秒）；原采样前向逐位一致。独立C0全5000 GPU6957373 RUNNING，实际日志92/5000，前16训练字段精确复现正16。固定40开发/142验证CPU协议已通过，等待5000终审，新成功率为空。CPU绘图漏导入失败8秒保留，独立R1协议23秒完成，未绘图。v29完成负结果10/10、21/30不扩展；目标active未达，旧正式/140预留不动。入口：[资格完成实测](/path/to/Conv_AI/alignment/v30/qualification_completed_findings.md)、[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)、[v29完成报告](/path/to/Conv_AI/alignment/v29/completed_findings.md)。以下保留历史快照。

# v30：辅助梯度作用位置的单因素消融

原因：v29已经完成并得到负控制结果（clean10/10、OOD21/30；匹配增强9/10、24/30）。20个C0训练窗口中辅助梯度平方范数份额中位数约97.84%在action LoRA；这只是诊断依据，不是失败原因的证明。

唯一变化：计算扰动观察的辅助采样输出时，临时关闭64个action LoRA参数的梯度记录，然后在backward之前恢复。输入memory不detach，辅助梯度仍通过原动作DiT进入video LoRA和readers。原动作FM仍正常训练action LoRA；总训练参数仍336。目标、四步采样、C0、层、动作头、学习率1e-5、辅助权重0.33791022673520676、数据、增强及执行协议不变。权重不重新标定，不再声称整体辅助梯度为主梯度的10%。

CPU图计算fixture → GPU固定20训练窗零更新检查 → 独立C0零16/正16与精确恢复 → 固定5000端点 → 40旧开发案例和142独立验证。每一步必须实际终审才能推进。目标是超过匹配增强基线；只恢复v29损失不算alignment收益。v29作为同目标的路由对照，Uniform Memory为描述性参考。

这是项目的梯度路由消融，不是S-VAM/Robust-WAM/AGRA原方法复现，也不声称文献首次。旧正式3278与预留140不运行，旧负结果不改写。代码与报告personal scratch，bulk资产team共享。无GPU小时软上限，严格使用实际Slurm配额和权限。
