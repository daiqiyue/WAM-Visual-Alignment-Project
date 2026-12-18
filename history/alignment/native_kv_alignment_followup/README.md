## 2026-11-23T23:17:40.770933+00:00 原生KV主续训已真实运行：新增保留166/5000，恢复读出逐值一致

H100主作业7262336已在compute-node获配并真实更新，当前观测总step10166，包括16次资格前缀和150次新增主更新。不是5000完成，也没有本候选新成功率。共同起点142验证窗/71episodes的逐窗口动作MAE和first-four误差与原v184记录完全一致；恢复10016后，20个资格窗口的完整指标逐值复现。主训练首更新的辅助梯度到视频LoRA与bridge均非零。指标相等不冒充逐元素动作张量相等。[CPU只读实际启动核验](segmentation/actual_startup_verified.json)。

仅16步的同20窗辅助KL从2.393391466140747到2.39315687417984；两个早期点不能证明收敛或OOD收益。固定5000预算、原784-token/动作DiT/完整AdamW、教师/损失/学习率/样本顺序/精度均保持原冻结协议。12500边界之后仍须实际跨分配验证完整参数/optimizer/RNG和下一更新；CPU9=4+5夹具通过不能代替尚未运行的GPU边界检查。

独立终点审核7262337和固定20clean+120Plus开发调度7260528继续等待真实训练完成。已完成的无对齐15k模型/结果按既定代码等价与17步精确前缀规则复用，不作为新seed或新增rollout。既有只读匹配基线教师验证7260847已成功转入获准coe-gpu/coe-ice，仍以实际完成证据为准；未修改其他项目作业。Shared最近全量398631636480B，含全部预留399762150400B<400GB；当前主作业尚未新增checkpoint。训练覆盖仍308episodes/4880重复RGB窗口，不宣称扩数据。整体OOD接近clean的目标仍未实现。

[主日志](segment-gpu-7262336.log) · [实时训练状态](training_status.json) · [执行协议与证据](segmentation/README.md)。

## 2026-11-23T23:02:29.846139+00:00 已授权原生KV续训：精确分段CPU验收完成，主作业链已替换

真实资格GPU7260524与独立CPU7260525此前均完成：两个分支各16次保留更新、非零AdamW/RNG冷恢复和下一步精确，原生784/八reader保留，V-JEPA2仅loss。新增CPU7262121实际COMPLETED0:0/372秒，连续9步与4+checkpoint+冷建模+5步完整参数/optimizer/RNG及loss精确；CPU7261953真实自重新排队后，7261954核验afterok只在最终分配完成后生效。不能将CPU夹具算作Cosmos训练。

原4小时长作业7260526及其旧审核7260527均在0秒/0主更新时取消，原文件与处置凭据保留。替代H100主作业7262336、独立CPU7262337已真实提交，已有开发调度7260528已改接新审核。当前主状态`PENDING|(MaxGRESRunMinsPerUser)`，尚未新增主更新或新成功率。两次最多90分钟分配仍是同一候选5000次保留更新（资格16+2484+2500），边界12501额外探针恢复丢弃，跨实际分配须精确核验全state和下一更新。教师、损失、LR、数据顺序、精度和最终15k选点不变。

新执行计划`d79346527681fb2d34bad64b7750655d264d2ec2edda868e30466eda055433e1`保留原41来源及全部科学字段，扩展52来源；旧84bec计划不覆盖。匹配无对齐15k旧结果20/20clean、66/120Plus按已固定等价复用规则保留，不称新seed；起点v184为20/20、72/120。新候选固定20clean+120Plus开发，当前未运行。全部仍为暴露LIBERO10/Long视觉子集，不是新正式留出或完整Plus。

CPU实际容量398631636480B，全预留399762150400B<400000000000B。额外12500恢复点计入原800MB资产预留，旧唯一checkpoint/结果不删除，其他项目作业不改。训练覆盖仍308episodes/4880不同RGB窗口，与父训练段重复，不能称扩数据。[实际分段与证据入口](segmentation/README.md) · [当前作业链](submission.json) · [安全依赖切换](segmentation/actual_handoff.json)。

# 原生接口的当前键值视觉对齐配对实验

用户已经明确回复“解除训练暂停，执行这轮配对实验”。具体授权保存在 authorization.json；原先 plan.json 的 awaiting 状态是授权前的冻结快照。现行训练源、样本顺序和指标见 execution_plan.json，作业链见 submission.json。旧 32-token 和其他挂起分支未释放。

## 问题与单一改动

在保持原生 784-token 视觉 memory、原动作 DiT、Q/V LoRA、视频 LoRA 和八个 bridge 的条件下，对动作训练前向的后四层实际 K/V 加入当前空间关系监督。冻结 V-JEPA2 只编码原始 clean 当前及过去四帧双相机片段，目标仅进入 loss。现有当前与未来噪声 latent 均保留，执行不运行教师或辅助头。目标实现复用已经通过真实 GPU 梯度／动作无变化验证的 v508，不重设计动作接口。

K 决定当前 patch 对其他 patch 的邻域权重，再用这些权重聚合对应 V，最后让这种键值关系向教师关系靠近。权重固定0.001，由十个原始训练窗校准，所测读取输入的辅助／动作梯度比中位5.43%、最大22.17%。这不是全参数AdamW更新比例的保证。辅助也可能改变现有value LoRA，不能声称只改变encoder。

## 公平比较与执行顺序

共同起点是已有 v184 的10k权重和完整AdamW，两臂独立加载，初始参数指纹必须相同。新无辅助臂先复现旧对照的17步前缀和全部损失、检查参数／优化器／RNG；满足代码等价和恢复条件后复用旧匹配15k终点及其已有rollout，不把复现前缀算成新seed。若不满足，停止复用并排查或另跑匹配臂。候选新增总5000步，包含资格16步，主作业再保留4984步。普通训练同序覆盖308条clean训练示范，71条episode-level验证隔离，不制造测试风格图像。

资格16步要求非零视觉／bridge梯度、lossless checkpoint、完整AdamW/RNG下一步两次重放、重建模型后的cold restore及下一步再重放、物理动作一致。每臂16个保留更新加3次被恢复丢弃的第17步探针，共19次实际调用。CPU小模型检查只作实现测试，不冒充此GPU验收。

主训练记录所有动作／视频／辅助损失，固定142个验证窗监测动作误差，固定20窗监测教师目标。记录10k起点、10016、11k、12.5k和15k，不按Plus分数选点。15k保存完整恢复点并再次检查参数、AdamW、RNG和物理动作恢复。只有独立CPU审核通过，才调度20个clean和120个旧Plus开发案例。逐trial沿用原始物理起点、policy counter／缓存／RNG重置和原动作协议。真实step-limit失败不重跑；基础设施错误单列。

匹配的原生15k对照clean20/20、Plus66/120，起点v184为20/20、72/120。新候选要同时报告相对这两者的成败配对，避免把从更弱续训对照恢复误称为超过原策略。当前整体最高已核验完整直接开发分数仍为20/20、73/120，没有本候选新成功率。全部属于一个seed的暴露LIBERO10/Long视觉开发子集；旧v3 final不用于新选参，新封存留出不访问。

## 资源与入口

代码、日志、源码快照放个人工作区。checkpoint及rollout资产放团队共享目录的assets/cosmos_visual_alignment/native_kv_alignment_followup。团队硬上限400GB，最新CPU准入398.450GB实占，加本轮0.8GB和其他在途0.512GB后预计399.762GB。每次保存及评测分片前重新核实。旧唯一权重、正式v3结果和原校验哈希保留。

CPU准入已实际通过三项真实autograd／恢复夹具、数据划分、源码哈希和容量。真实H100资格已提交并开始执行，完成状态以qualification_status.json和qualification_verified.json为准；主训练以training_status.json及training_verified.json为准；闭环以development/verified_shard*.json及summary.json为准，排队不算完成。

```bash
sacct -j 7260523,7260524,7260525,7260526,7260527,7260528 -X -o JobIDRaw,State,ExitCode,Elapsed
tail -f alignment/native_kv_alignment_followup/gpu-7260524.log
```

[授权](authorization.json) · [科学协议](plan.json) · [实际冻结执行协议](execution_plan.json) · [CPU准入](admission.json) · [作业链](submission.json) · [既有背景机制证据](../v511_joint_target_background_transfer/findings.md)。

## 首次保存前错误与恢复

原GPU7259965的16个无辅助更新与旧基线逐步精确一致，随后因容量日志文件名的Path/string拼接错误退出，未写checkpoint、未执行候选对齐更新。496分配H100秒及16条未保留更新单列为排错成本。原源码、冻结协议、日志和取消的未运行依赖均保存在recovery_7259965。只修正文件名括号；CPU recovery增加执行真实save_checked函数的临时文件／模型检查，并核对所有其他38份原来源未变。新资格必须重新完成真实保存／恢复，不借用旧失败状态宣称通过。当前链以recovery_submission.json为准；失败源和v3/v4结果不覆盖。

## 数据覆盖的额外核实

锁定5000个更新实际包含4880个不同RGB窗口，覆盖308条训练示范、全部十任务，每任务500次，每条示范12–21次且均覆盖早／中／晚三段。该RGB窗口顺序与v184上一段5000步完全相同，新窗口数为0；新一段使用不同的动作／视频噪声，且首次在这些窗口上优化本次KV教师目标。不能将重复窗口称为扩大示范或图像覆盖。原始合格clean训练示范共82651帧；文件被完整解码不等于所有帧都进入训练loss。保留这轮已授权匹配对照，不在中途改采样；是否需要更广窗口应由这轮结果和独立验证决定。[实际元数据核查](training_coverage_contract.json)。

闭环汇总的CPU整合测试7260708已实际COMPLETED，仅在临时目录读取旧contact对照验证逐案wins/losses与分母完全一致，并证实错误candidate checkpoint会被拒绝。临时旧结果不会成为本候选成绩。[测试范围](evaluator_cpu_fixture.json)。

## 匹配16步的实际参数作用

CPU7261528对三个真实checkpoint完成指纹和增量分析。视频LoRA／bridge／动作Q／动作V的条件差异，相对各自普通16步更新L2约4.98%／4.51%／4.71%／4.37%，视频低秩乘积也实际改变。说明不是只更新动作头，但不是特征鲁棒性或控制收益证据。[全部定义和限制](matched16_parameter_effect.md)。
