# v29 固定5000训练已真实完成，40开发/142验证正在运行

检查UTC 2026-11-11T12:09:59.028396+00:00。GPU6954382实际COMPLETED，分配9483秒（2.634 GPU-hours）；CPU6954383实际COMPLETED/16秒并终审通过。共同C0独立5000更新，未继承其他方法/smoke结果，未延长或选早期checkpoint。

终点checkpoint SHA256 `eea3b46f8be09a51c48ce6f26a104ff9b00dc0456fc61a4fa02eabf26da0760c`，实际文件 `/path/to/shared/checkpoints/cosmos_visual_alignment/alignment/v29/outputs/sampled_action5000_attempt0/sampled_action_alignment/seed0/step_05000_locked.pt`。全部336训练参数、optimizer、RNG与下一更新loss保存恢复精确，通过回滚保留5000；训练后原生no-grad与可微四步采样forward最大差异0，原生执行重复一致，没有新增在线教师/模块。

实际5000输入和两个只读对照逐条一致，308训练episode/1987唯一窗口，BG/官方光学更新2509/2491；恢复测试的额外probe不计入更新量。后训练只LIBERO10，发布C0见过libero_all。

七个真实20窗口/10独立episode验证点与全部5000训练原始点保留。首次CPU曲线6954771因aggregate JSONL没有samples而失败38秒，原源码/日志/契约不改；独立R1从immutable per-step JSON读取samples，逐一验证每个原aggregate不变，CPU6956882实际66秒完成，三张图实际AI查看，人工0。修复只影响报告，不影响模型、训练、评测或数值。

监控曾在两作业已结束时未读到full_admission文件；直接文件、日志与已启动的下游门控作业交叉确认终审通过。暂缺查找的具体原因unverified，不称模型错误或训练失败。停止的仅是只读监控，未重跑GPU；完整内存监控数组终止后unavailable，既有逐次tool输出保留，另存evidence/monitor5000_observation_note.json。

| 5000步公共指标 | 增强基线 | Uniform Memory | 新采样动作对齐 | 相对增强 | 相对Memory |
|---|---:|---:|---:|---:|---:|
| Clean action FM | 0.02441362 | 0.02459404 | 0.02408141 | -1.361% | -2.084% |
| Background action FM | 0.14192687 | 0.13525070 | 0.13470159 | -5.091% | -0.406% |
| Optical action FM | 0.04164803 | 0.04003176 | 0.04118380 | -1.115% | +2.878% |
| Video FM | 0.12278346 | 0.12279469 | 0.12303789 | +0.207% | +0.198% |

从3500至5000，背景动作FM仍低13.853%、背景自身采样MSE低16.875%，clean FM低1.196%；不是已充分收敛的证明，更不是OOD成功率。moving clean目标会随策略变化，clean自一致零是机械结果，Memory MSE仅为另一诊断；不同目标/单位不直接排名或相加。

闭环四GPU6956814–6956817和离线142 GPU6956819已经实际RUNNING，来源为固定终点同一checkpoint；40开发总表需CPU6956818终审，142需CPU6956820终审。只复用80旧对照，不重跑正式3278或140预留。尚未完整终审，不报告新成功率或把部分案例成绩当总体收益。

已有后续CPU6956822全40稀疏录像、6956823成功率图、6956824首块实际执行动作分析依赖。生成图片不算实际审阅；未来状态自然分歧，只保证初态/随机数规则配对。每个真实step-limit失败保留，基础设施错误单独记录。

保持原生动作头/未来token接口/归一化/采样/重规划和336参数范围，新目标直接更新action LoRA及video/readers，训练额外8次动作采样前向，推理没有额外教师；不是纯视觉因果或三篇原论文完整复现。

下一步只收齐当前40闭环、142验证及配对成败/视频。没有依据仅凭loss改善自动续训10000或同时换教师/层/头/LR。整体OOD接近clean目标active未达。无GPU小时软限制，仍遵守Slurm与硬配额，所有资产在团队共享，旧结果和失败证据保留。
