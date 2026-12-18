# Clean恢复已验证；继续固定OOD开发评测

UTC 2026-11-18T16:15:12.744214+00:00。本轮不新增训练。

三个7500更新checkpoint已经完成全部60clean，GPU三作业均COMPLETED0:0，独立CPU7159427也COMPLETED0:0；全部初始物理状态、RGB/proprio、规范起点、随机数/计数器/缓存和checkpoint绑定检查通过。

| 同结构分支 | clean成功 | 成功率 |
|---|---:|---:|
| none，无视觉对齐 | 20/20 | 100% |
| current，V-JEPA2当前目标 | 20/20 | 100% |
| future，V-JEPA2近未来目标 | 20/20 | 100% |

三项配对（current-vs-none、future-vs-none、future-vs-current）均0新增成功、0新增失败。只说明这20例上成功率相同，不能据此宣称对齐无效、普遍100%或OOD有收益。

与旧故障的关系：旧20k无对齐checkpoint学习32-token输入仅5/20；同一旧权重零更新恢复原生784则20/20。该严格同权重干预支持接口兼容性是首要问题。本轮三个7500新权重也能保持20/20，支持修复路线可运行；不是新旧两个系统的单一loss因果比较。

模型范围：使用原动作DiT预训练主体，主要冻结；训练动作/视频LoRA和8层残差reader，没有从头完整重训action head。新评测用7500更新、308clean训练episodes/7206独特windows。原先10000段已GPU/CPU核验，但仅用于已有离线分析，不替换锁定评测权重；10000数据覆盖9452windows，不能混称为7500控制模型的覆盖。

后续固定360OOD：当前{'RUNNING': 13, 'PENDING': 3}，另2个20例shard尚未提交；由仅评测控制器7159057按16并行上限接续。运行或排队不是完成，最终成功率暂未汇总。

这是一个训练seed、十个任务×两个已暴露初始化的clean开发子集。OOD也是已暴露Long/LIBERO10开发任务的三类视觉扰动，不是完整LIBERO-Plus或未见最终测试。所有分支权重、案例、随机数和损失/模型结构已固定，不依据这些结果改参数或换checkpoint。

成本分开：本轮60clean实际GPU分配10107秒（2.8075GPU小时），含加载、完整性检查、容量扫描等待与策略执行；不是纯神经网络推理时间。3模型部署准入另1075GPU秒。主训练10000各组共14.399722GPU分配小时，另记独立诊断/评测费用，不能代替S-VAM蒸馏成本。

只读吞吐审计：13例/组时，8步动作推理耗时中位数约0.25秒，单条完整rollout约21秒，案例间约132秒，进程证据显示同步Shared容量du扫描在等待文件系统RPC。未放宽400GB检查，未修改冻结评测代码。该测量只覆盖3worker clean，不保证16worker OOD同速。

下一步只完成现有360OOD并保留全部正负结果。当前没有理由为修clean再增加训练步数；训练继续暂停。OOD收益、泛化与新训练的必要性仍待实际结果。

独立完整clean报告：/path/to/shared/assets/cosmos_visual_alignment/v80_native7500_evaluation/clean_stage/20261118T160733287391Z/findings.md
完整60例CSV：/path/to/shared/assets/cosmos_visual_alignment/v80_native7500_evaluation/clean_stage/20261118T160733287391Z/clean_rollouts.csv
