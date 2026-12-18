## 最新：三组完整5000已GPU/CPU核验

CPU7168948和最终学习分析CPU7169765均正常完成。原三组各5000，308episodes/4877窗口；完整恢复通过。当前等待fresh容量和clean60，0新增rollout，不以loss宣布控制收益。[真实最终训练报告](completed_training_findings.md)。下文运行/排队描述作为历史保留。

## 最新资源状态：none/current继续原主训练；未来以同配置换到8h

原三臂最初16参数/AdamW/RNG及初始142窗指标均精确通过。未来实测吞吐表明4h不够，Slurm拒绝在线延时后，已保留218未完成更新、确认取消原未来子任务，再按相同C0和5000预算提交新7168947_2、时限8h。原none/current不重启；新独立CPU7168948。当前没有新完成模型/rollout。[资源来源与边界](resource_time/findings.md) · [实时快照](live_progress.json)。下文4h是原申请历史。

## 当前：三臂固定5000已提交；旧基线精确复用未通过

CPU7168690已完成来源/数据/容量准入；旧baseline因16步参数/优化器/标量非精确一致而拒绝复用，不放宽容差。GPU数组7168743为全新none/current/future三臂各5000，独立CPU7168744等待，当前仅启动/排队，不算训练完成。Shared394.335GB+全部新增3.094GB预留=397.429GB<400GB。0新rollout，旧失败32不续步。[实际准入与边界](submission_findings.md)。

# v99：原生视频memory的当前/未来关系对齐，固定5000步比较

前置v98三组真实16更新及非零optimizer/RNG/下一更新恢复全部完成，已人工智能核查证据；不是人类审阅。当前CPU7168690检查旧基线精确复用及容量，主训练尚未提交。所有状态以jobs/actual完成回执为准。

## 对比与训练

保留原生Cosmos H17的784-token memory、八个原多层残差读取器、原动作DiT与Q/V LoRA，视频使用现有LoRA。没有新action head/32预测器/线上教师或图像增强。发布C0见过libero_all；后训练仅308clean LIBERO10 episodes，71个episode-level独立验证episodes。

三组共用C0/seed0/数据窗口/原动作与视频FM/可训练范围/AdamW LR1e-5及辅助权重0.00761440098。none没有视觉loss；current用当前教师的空间自对应监督学生当前↔未来关系；future改用当前↔近未来教师对应。学生仅看当前观察和未来噪声，真实未来只进入loss。相同lambda不意味着每步辅助梯度强度相同，会保存实测梯度与局限。

教师仍为已有冻结V-JEPA2，四帧因果clip、train-only标准化、近未来端点[2,4,6,8]平均。H17[time2,row14,view2,column14]按teacher resize292/crop256的名义中心映射到每视角8×8；64×64中心化余弦矩阵作温度0.1双向KL。无可单独吸收loss的projector或动作query attention bias。

主训练独立重建C0，最初16更新必须精确重现自己的资格参数、AdamW/RNG和标量，才继续到固定5000。常规batch1、每窗口4次FM噪声不算4个独立示范。预期覆盖308episodes/4877窗口；实际覆盖完成后单列。

## 旧无对齐模型只在精确检查后复用

v72已有原生2500/5000无对齐checkpoint。先检查本轮真实16资格与旧16的全部参数/AdamW/RNG/覆盖和16步loss逐项精确相同，以及旧2500/5000的hash、C0、初始action/bridge、优化器协议和clean覆盖。任一不通过即从C0训练新的none，不能事后挑容差。

若CPU全部通过，none不重复训练：新GPU冷加载原文件到本轮相同原生策略，逐参数拷贝精确核对，重新测本轮共同关系指标；原142窗actionFM及全部逐窗值必须逐项精确重现旧记录。再破坏一个参数重载并核对实际动作恢复。模型文件不复制/不改写，明确区分历史5000模型与本轮0新增baseline训练。current/future各自真正新训练5000；不会继承baseline或彼此训练参数。

## 验证、保存及后续闭环

完整142窗口在0/2500/5000测量；新训练臂另每500步测固定20验证窗口，不与142窗均值混称。三个条件均记录同一真实未来/当前关系KL、重复学生当前和重复教师当前。无效future在算loss前屏蔽，不伪造零目标。训练逐步保留action/aux/video loss。KL下降和更好对应不视作控制收益。

1000/2500保存分析点（无optimizer）；5000保存完整FP32参数/AdamW/RNG，无损gzip，真实恢复及物理动作须一致。共同固定5000用于未来闭环，不按新Plus成绩挑点。完整CPU再次核验全模型/源码/覆盖/权重与恢复后才准入部署。

140开发案例/模型已在训练结果前锁定：旧已暴露LIBERO10/Long子集，20clean+光照40/背景40/传感器40；非完整Plus或未见final。先独立部署和clean，审阅基础设施/控制能力，再决定执行剩余预锁OOD；本阶段不会自动提交rollout或加步。v3 final/旧所有成绩保留。

## 资源

ece/coe-gpu/coe-ice，每任务1H100/4h，最多3同时；没有累计GPU小时上限。Shared全部<=400,000,000,000B。CPU按资格实际未压缩checkpoint界限保守预留全部主训练文件、分析点、source、2.1GB后续视频和日志；GPU保存前重查容量。不缓存全量多层hidden。旧文件不删。

[准入与科学计划](plan.json) · [精确复用检查](baseline_reuse_audit.json) · [实际作业](jobs.json) · [锁定开发清单](evaluation_protocol.json) · [独立完成证明](completed.json)。尚不存在的完成证明不是完成结果。
