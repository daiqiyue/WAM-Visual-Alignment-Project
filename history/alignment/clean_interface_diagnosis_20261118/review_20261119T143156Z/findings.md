# Clean 低成功率排查：本次复核结论

更新：UTC 2026-11-19T14:31:56.778451+00:00。本次只读取实际代码、已有GPU/独立CPU回执并重新统计逐案例记录；0新训练更新、0新rollout、0新作业提交。不重复已完成的大规模评测。

主要定位是新32-token输入与发布动作头的适配，而不是已有证据支持的推理协议故障。

|设置|Clean|证据性质|
|---|---:|---|
|旧warm基线，保留原生784输入|20/20（100%）|不同权重的历史参照|
|新32输入，无对齐20k|5/20（25%）|失败分支的实际结果|
|同一20k权重，零更新恢复784输入|20/20（100%）|同checkpoint输入干预，15胜0负|
|原生接口5000，无对齐/当前/未来关系对齐|20/20、19/20、20/20|另三模型，不能当单因素同权重对照|

## 1. 新接口改了什么

旧路径读取H17全部784个token：2个latent时间位置×2相机×14×14空间网格；原生路径包含future-noise位置。失败路径选择H8/H17/H27的当前槽，经预测器生成32状态token，再由512→2048投影，完全替换动作cross-attention的视觉memory，没有原生旁路。当前槽仍可能通过视频attention与未来噪声位置交互，不能说视频没有future tokens。

同权重固定20验证窗的动作FM：新32为0.057978，恢复原生为0.003233。pre-K/V memory RMS分别约2.48与127.91（约51.6倍）。但直接把原生token池化成32也显著退化，因此不能只归咎于scale、只归咎于token数，或未经验证地直接放大。空间/时间路由、通道坐标、幅度与有限适配的各自贡献尚未隔离。

## 2. Action head是否真的重新训练

失败32分支Runtime明确action_update='lora'：约163.07M主体冻结，只更新475,136个Q/V LoRA参数，另更新预测器、投影及video LoRA。它没有实现该分支所要求的完整随机初始化action head。旧好基线也用LoRA，因此LoRA本身不是已隔离根因；更换全部输入却只有限适配，是这轮设计中需要明确记录的问题。

后续完整163,548,680参数头的更新、非零AdamW/RNG与下一步恢复已实际通过。三组512步小样本诊断可以降动作FM；按预定验证规则选出的固定输入参考头闭环仍0/20，全部真实520步超时。只有20训练episodes、512更新，不足断言完整头无效，也不支持自动扩大训练。其余两个512模型本轮没有闭环结果。

## 3. 推理与恢复检查

已有检查包含：20k optimizer计数和应训练参数变化、严格checkpoint恢复、40段首8步物理动作逐元素重放、固定输入train/eval一致、去掉loss-only教师的动作一致、原动作归一化与位置、4步flow采样/8动作重规划、trial counter/cache/RNG重置。完整视频train/eval补测在C0/none20k、4窗口/两类噪声规则的有限范围内也逐张量一致。

这些测试暂未支持上述推理协议是主要故障；范围有限，不声称全代码绝无错误。有效0/20的规范输入均通过严格检查，不能用另行保留的0动作RGB基础设施错误解释真实策略失败。

## 执行决定

按本次用户指令，继续暂停增加训练步数，包括尚未提交的v107 20k计划；不启动新训练、调scale或更改融合。原32失败分支保持停止。可靠参照是保留原生784输入的策略；任何后续新接口必须先证明clean兼容性，再单独比较alignment。当前尚未隔离全部表示因素，不将接口恢复算作视觉对齐贡献。

以上均为一个训练seed、十任务各两个初始状态的已暴露clean开发子集，不是完整LIBERO/Plus benchmark或未见测试。发布C0见过libero_all，后训练仅clean LIBERO-10，308/71训练验证episodes隔离。旧checkpoint、结果、哈希和失败记录均保留。

## 可复查入口

- 同权重逐案例/录像：`alignment/v69_native_regression/paired_clean_results.csv`
- 实际接口代码：`alignment/v66_arps/state.py`，`alignment/v67_arps/runtime.py`
- 原始完整诊断：`alignment/v68_interface_audit/findings.md`
- 完整头诊断与闭环：`alignment/v87_input_recovery/clean_diagnosis_conclusion.md`
- 最新原生clean实际表：`alignment/v100_native_relation_evaluation/full_results/rates.csv`
- 本次来源SHA、重新统计与队列快照：同目录`evidence.json`
