# v19 当前状态 · 已退出研究主线

2026-11-11 按用户要求撤下针对评测扰动设计的训练路线。本版本相关策略权重已删除。v14 的光度增强对照权重作为历史参考保留。v28 和 v31 原为只读诊断，无新增策略权重。历史结果、日志、录像和冻结源码快照保留用于审计。

[清理范围与实际执行记录](/path/to/Conv_AI/alignment/cleanup_20261111/README.md) · [当前视觉编码器对齐入口](/path/to/Conv_AI/alignment/VISUAL_ENCODER_ALIGNMENT.md)

以下保留旧状态快照。

---

v19已全部完成并审计：新低权重Theia clean10/10、OOD17/30，对Memory9/10、21/30，净OOD−4且0新增成功；旧高权重10/10、20/30。40新＋80旧有效、0基础设施错误，13新真实520失败保留；10896模型cohort＋405探针＝11301GPU秒。CPU6910196/108秒完成，2结果图AI已查看、人类0。按预先规则不扩Theia seed/不继续扫权重；下一固定C0目标单seed对照已选定、训练未提交。入口[completed_findings.md](completed_findings.md)、[continuation.json](continuation.json)。目标未达，v3final不重跑、140预留不运行；以下旧进度历史。

当前v19实际3500验证/CPU6909546曲线完成39秒：Theia loss0.42582；相对Memory clean误差+0.04%、光学−0.86%、背景−1.32%，只有小幅离线差异。原GPU6907569继续固定5000，CPU监看已完成派发；40新开发未运行，新成功率空。当前入口[training3500_findings.md](training3500_findings.md)、[continuation.json](continuation.json)。v3final不重跑、140预留不运行、目标未达；下方旧进度均为历史。

最新v19真实2000步验证/CPU曲线完成（6908754/40秒，1图AI实际查看，人类0）：Theia未加权loss0.50509对旧0.50155；norm>1为13.5%对旧90.5%。相对Memory clean误差+1.17%、光学−0.49%、背景−0.64%，差异小且混合；相对旧高权重clean/光学更低但背景更高。实际覆盖全部308训练EP/1987窗口。原GPU6907569继续固定5000，40开发未运行，成功率空。见training2000_findings.md及continuation.json；以下旧进度为历史快照。

监看执行更新：原GPU6907569持续运行，无训练/评测重启；本地监看退出143后已迁到CPU6908594并实际RUNNING，仅整理已有验证。完整GPU成本尚未最终确定；已有1000步资源记录见resource_progress.md。当前权威continuation.json。

最新v19实际1000步验证/CPU曲线完成（6908395/49秒，1图AI实际查看、人类0）：新Theia loss0.60173对旧0.59863，norm>1为107/1000对旧968/1000；相对Memory clean误差+0.53%、官方光学−0.38%，变化小且混合。原GPU6907569继续固定5000；40新开发尚未执行，成功率空。见training1000_findings.md与continuation.json。以下早先进度为历史快照。

最新500步：同一完整训练GPU6907569继续；实际20窗口/10episode验证与CPU6908180/55秒曲线完成，1图AI实际查看、人类0。新Theia项0.7254对旧0.7230，norm>1为46/500对旧500/500；clean接近Memory、光学低约1.23%，差异小且混合，不是控制收益或收敛。见training500_findings.md和continuation.json；固定5000及40开发计划不变，新成功率空。以下旧进度为历史快照。

最新实际更新：完整训练GPU6907569已独立C0完成50次动作更新，首16步全部损失/梯度norm/增强逐项精确重放自身smoke；CPU证据monitoring/full_first16_actual_replay.json。固定5000未完成，40新开发rollout尚未运行，成功率仍为空。当前权威continuation.json，以下为保留的早先状态。

最新：新旧权重16步检查已实际完成、CPU终审通过（GPU456秒、CPU42秒），独立C0固定5000 GPU6907569已在H100运行，尚未完成。新首步norm0.249对旧2.214，16步clip1/16；这是梯度强度证据，不是控制收益。评测490来源CPU6907631通过21秒，40开发仍未运行。真实详情smoke_completed_findings.md；当前状态continuation.json。下方提交时条目保留为历史。

# v19 当前入口：只检查Theia权重，尚无新控制成绩

更新：2026-11-09T21:04:23.159114+00:00。新目标未达，GPU小时软预算已取消，遵守实际Slurm与文件系统限制。代码、环境和日志保留personal scratch；checkpoint、缓存与录像继续进入team共享目录。

v18完整结果保留：增强对照clean10/10 OOD18/30；Memory9/10/21/30；Theia10/10/18/30；Memory+Theia10/10/20/30。80新+80旧已完成并审计，没有额外Theia净OOD收益。原v17三seedMemory有限正信号仍成立，但不叫接近clean或普遍显著。

新增只读诊断已实际通过GPU6907160/550秒、CPU6907161/15秒：160原memory标量精确重现，20窗口/10episode。Theia组合对自身clean的光学memory误差减少约57%，相对固定C0参考却增加约49%；整体RMS/C0接近1，未见明显整体压小。Clean action/video验证分别8/10和9/10episode升高、global clip更频繁。这些是权重检查依据，不是控制失败因果证明。6个全部成败变化案例、24旧录像均已抽帧并由AI实际查看，人类审阅0。v18费用含失败诊断271秒后合计23704GPU秒，旧17作业表22883不改。

本轮只改一个数：在原Memory0.1配方中将Theia权重1.741900182239548降为0.1741900182239548。Theia教师、H17当前patch位置、video/action LoRA、原动作expert/8残差reader、batch1、LR1e-5、global clip1、5000更新预算、1987窗口/308训练episode、全部顺序保持一致。当前RGB+未来Gaussian接口保留，不向动作输入teacher或真实未来。P只进入loss，推理恢复全部340张量后删除，不在线运行Theia。

CPU6907566已实际通过92秒；GPU6907567正在独立C0执行zero-teacher16与新权重16，CPU6907568随后做精确恢复终审。通过后GPU6907569才独立从C0固定5000更新，不继承smoke或v18模型，CPU6907570终审。训练验证仍是原20窗口/10episode，而非声称覆盖全部71验证episode；val不进训练。

评测490来源已锁定，CPU6907631检查；调度CPU6907632必须等它与实际fullCPU6907570通过，才提交四组各10例。仍只用同40已暴露开发case（10clean、30OOD，光照/背景/传感器各10），复用v18高权重和v16无Theia各40旧控制。一次新模型，最多40新rollout，非新三seed/正式测试；真实520失败不重跑。固定5000、不看开发分数选checkpoint，v3final不重跑、140预留不运行。

来源：training_plan.json（359文件，c3afc1210e43…）、evaluation/source_plan.json（490文件，1da34da119c0…）。当前作业以continuation.json、training_jobs.json、evaluation/conditional_jobs.json为准。排队不是完成；新成功率空，不把loss变化当成OOD收益。不扫多档权重、不同时改teacher/head/layer/LR，也不自动增加训练步数或扩3seed。
