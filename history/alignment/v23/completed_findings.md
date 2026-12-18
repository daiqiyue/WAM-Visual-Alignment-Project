# v23完成结果：时间均衡加权未改善控制

独立C0固定5,000更新、40新增有效开发rollout＋80只读参考、142窗口／71保留episode验证、最终模型只读梯度、所有40三模型固定抽帧及全部图表AI审阅均已完成。基础设施错误0，13个新模型失败全部是真实520步失败，没有为改变成绩重跑。人类审阅0，完整视频播放0。整体项目目标仍未实现。

| 设置 | Clean | OOD | 光照 | 背景 | 传感器 |
|---|---:|---:|---:|---:|---:|
| 背景增强，无对齐 | 90.0% (9/10) | 80.0% (24/30) | 90.0% (9/10) | 60.0% (6/10) | 90.0% (9/10) |
| 均匀Memory对齐 | 100.0% (10/10) | 76.7% (23/30) | 90.0% (9/10) | 70.0% (7/10) | 70.0% (7/10) |
| v23时间均衡加权 | 90.0% (9/10) | 60.0% (18/30) | 80.0% (8/10) | 50.0% (5/10) | 50.0% (5/10) |

相对均匀对齐：clean净−1，OOD无新增成功、5新增失败（007／009／020／025／026），净−16.67个百分点；相对无对齐增强：clean008成功与clean006失败相抵，OOD无新增成功、6新增失败，净−20个百分点。两项预先扩seed优先门槛均未通过。表内全部是同一seed、40已暴露开发案例／10 task-init组；不是完整LIBERO-Plus，也不是新的正式三seed结论。任务百分位范围仅描述性，不宣称经适应性多轮比较校准的显著性。
额外与旧v22全局加权比较：clean10/10→9/10，OOD20/30→18/30；001／002／018三个旧失败恢复，但007／009／020／025／026五个新增失败，净−2。这个弱对照只用于归一化诊断，不能把局部恢复当alignment收益。

## 方法与公平比较

这是本项目自定义的Memory一致性消融，不是S-VAM／Robust-WAM／AGRA的原论文完整复现。唯一训练改变是动作梯度重要性由全局784token归一化变为两latent时间各392token归一化。教师仍为自身停止梯度clean actor memory，λ0.1／LR1e-5／原FM目标／数据／原native动作expert和336个LoRA及reader张量保持；没有新增在线教师。
每个模型独立从相同C0开始，没有从smoke、其他方法或旧训练端点继续。C0见过libero_all，后训练仅LIBERO-10。全部5,000实际sample／增强元数据／video可用性前缀与两个控制一致；全部308训练episode／1,987窗口覆盖，与71验证episode零交叉。4,878次使用原future视频FM。当前latent对应RGB0，future latent聚合RGB2/4/6/8；原动作接口本来含future Gaussian tokens，未改动作归一化、位置、时间精度、4步采样及重规划。
全部40新trial的原生checkpoint恢复及首动作前两相机RGB／proprio／指令／物理起点canonical检查通过，每trial重置counter／cache／RNG。配对的是起点和随机数规则；策略执行后状态自然分歧，不是同状态因果干预。

## 学习与机制证据

完整0/500/1000/2000/2500/3500/5000原始验证点及5,000训练raw点已保存并实际AI查看。相对均匀，最终原20窗口clean FM基本持平（−0.00917%），optical+0.5842%、background+0.8550%。Clean FM后期趋平，但光学／背景仍改善，不能认定所有目标充分收敛；这也不支持只靠加步数补救本次负控制结果。
扩展142窗口原20的313项scalar精确复现；相对均匀，clean／photometric／optical／background FM分别+0.417%／+0.793%／+0.197%／+1.367%，task-macro方向一致。自己移动Memory目标MSE不同模型不能直接排名。固定C0共同诊断的clean距离降低约18.27%，并未转化成额外控制成功。142端点不拼入20窗口学习曲线。
只读诊断证明对齐梯度实际到达video LoRA和readers；action LoRA直接aux梯度0是既定Memory设计，head仍由动作FM更新。新模型shared aux/main norm约背景10.55%、光学3.56%，cosine近0／−0.047，不能归因为普遍严重梯度冲突。时间均衡同时改变空间权重与梯度强度，不能只归因为future信息。
名义future质量50%不等于memory辅助平方梯度占比50%；新模型约背景6.67%、光学5.01%。这些是固定20训练窗口的局部后验诊断，不是sharedF17／参数更新、未来信息、推理敏感性或控制贡献。未据此扫gate／调teacher／改LR或做额外策略训练。

## 视频核查与可见边界

全部40个contact sheet已按顺序分8批实际AI查看，覆盖120段现有视频、600个请求帧格，其中445格可用；这不是445个独立示范或连续录像审阅。终止后灰格为保留的不可用时刻，最后一帧是pre-action，不保证是真正终止状态。原始metadata环境成功标记决定结果，不根据截图重新评分。
新增失败包含clean006及007／009／020／025／026。稀疏帧能看到部分案例完成前一操作后，后续抓取／放置未完成或后期停滞，不能定位确切接触／释放原因，更不能推断是哪层表示导致。成功案例也全部审阅，例如clean008保留了与均匀Memory一致、超过Aug的成功；不是只展示负案例。
本轮三模型共同失败019／022／027／028／029。历史九模型的共同失败列表只有019／022／027／028；029在两个v18 Theia版本成功，因此不能泛化成本项目所有方法都失败。所有旧结果和反例保留。
实际发现并修正了验证图例遮住标题的展示问题：原冻结源码／图／CSV保留，独立CPU布局修订的30端点／40比较CSV byte-exact，无新模型测量、GPU或rollout。它不影响政策成绩，也不作为方法贡献。

## 实测资源

| 项目 | GPU秒 | GPU小时 |
|---|---:|---:|
| 两阶段smoke，同一作业只计一次 | 407 | 0.1131 |
| 独立C0固定5,000主训练 | 7,930 | 2.2028 |
| 四组新增40闭环 | 2,244 | 0.6233 |
| 新142窗口补测 | 354 | 0.0983 |
| 历史＋最终模型只读梯度补充 | 868 | 0.2411 |
| 本轮新增GPU总计 | 11,803 | 3.2786 |

主模型cohort（smoke＋train＋rollout）10,581秒；142验证和只读诊断分列，旧参考不重复计费。CPU终审、图表、抽帧及布局修正不记作GPU时间。数字均来自实际Slurm根作业终态，未把batch／extern重复相加或把排队当完成。Checkpoint及asset在共享课程盘，代码和小日志在personal，无公开上传或删除旧结果。

## 下一步决定

结束当前动作梯度加权／时间再均衡配置的扩展，不续训、不复制seed。项目继续。现有证据支持检验另一个问题：除了让中间memory相像，是否需要直接约束同一干净／扰动场景的动作预测一致。下一步先核对同噪声、同时间动作输出和mask的可用接口，保留native head／C0／数据／LR；新的loss和系数须先锁定并通过CPU正确性与GPU回归，再从C0独立试验。目前没有宣称新方法已训练或有收益。
这只是下一项有依据的假设，不是“未来无用”或“单一loss必然有效”的结论。仍不使用v3 final和140预留调参，不通过反复挑seed或删失败获得正结果。

证据入口：
- [严格逐案例闭环](/path/to/Conv_AI/alignment/v23/evaluation/by_case.csv)；[配对关系](/path/to/Conv_AI/alignment/v23/evaluation/paired_cases.csv)；[v22诊断](/path/to/Conv_AI/alignment/v23/evaluation/v22_normalization_diagnostic.json)。
- [完整学习曲线](/path/to/Conv_AI/alignment/v23/learning_progress.md)；[142窗口及修正版图](/path/to/Conv_AI/alignment/v23/validation71/completed_findings.md)；[只读诊断](/path/to/Conv_AI/alignment/v23/diagnostics/gradient_contract/combined_findings.md)。
- [全部40抽帧观察](/path/to/Conv_AI/alignment/v23/analysis/AI_frame_observations.csv)；[真实审阅记录](/path/to/Conv_AI/alignment/v23/analysis/AI_frame_review.json)。
- [结构化结果、哈希及实测作业账本](/path/to/Conv_AI/alignment/v23/completed_findings.json)。

