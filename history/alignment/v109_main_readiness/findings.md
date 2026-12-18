# 下一项主实验的CPU就绪检查（不是新训练）

UTC 2026-11-19T15:14:59.418527+00:00。CPU7172138实际COMPLETED0:0/158秒；5项回归测试通过。没有加载策略或教师模型，没有解码视频，没有GPU作业、策略更新、checkpoint、rollout或Shared新资产。

## 修正的真实范围

在尚未执行的v107主训练脚本中发现两项相关成本记录缺口：恢复会新建教师对象，原最终计数只覆盖最后一个allocation；同一个教师的计数还混合训练、验证及冷恢复重放。若直接拿该数字当完整训练费用，将漏掉旧段并混淆用途。

已加入单调计数账本，按validation、cold_restore_probe、retained_training_updates拆分，在resource_yield元数据保留全部已完成段，恢复后合计。每个实际保留更新的日志记录教师counter delta；最终CPU核验会与全段原始更新日志交叉核对。none控制的训练编码应严格为0，独立验证编码另计。计时仍使用原教师实测计时器，未改变精度、前向或梯度。

5项CPU合成回归覆盖：跨段累计/用途分离、none延迟创建validation teacher、遗漏计数报错、重置计数报错、重复allocation拒绝。在合成复现中，最后段52clips、全段122clips，修正后可以保留122；这不是新的GPU测量值。另使用真实Windows类完成coverage保存/恢复测试，不访问图像。

旧v106资格的16保留更新+2次重放共用计时器，原始记录没有分段点，精确时间拆分保持unavailable。新账本明确将它作为单列历史成本，不推测补齐。v99及旧正式报告不改。这处问题只在尚未提交的v107脚本；138份已通过资格的策略代码/配置哈希逐项不变，Runtime/optimizer/update/data/teacher实际实现未修改。新账本尚未在新的GPU主训练中实测，不能称主训练资格已再次通过。

## 实际采样器计算出的20k覆盖预测

以下只调用实际采样器spec，未执行任何训练。不是已完成的覆盖：

|计划动作更新|预测训练episodes|预测不同窗口|
|---:|---:|---:|
|16|16|16|
|2500|308|2477|
|5000|308|4877|
|10000|308|9452|
|15000|308|13749|
|20000|308|17788|

20k预测每任务2000次，总308个训练episodes，每episode曝光50–84次；每个episode均覆盖早/中/晚阶段。总阶段计数6669/6668/6663。71个validation episodes与后训练集隔离；发布C0见过libero_all的限制保留，不声称基础模型从未见过验证episodes。

预测19389/20000窗口可用完整近未来教师/视频FM目标（offsets2,4,6,8），611个尾部窗口仍有动作loss，但不对缺失的完整未来伪造监督。完整8动作标签窗口19471/20000，其他窗口使用既有action mask。当前/未来对齐控制共享既有近未来有效性mask。远未来教师组offsets10,12,14,16完整可用18797次，但本项action-key loss只用近未来组；没有将该18797冒充有效对齐步数。

重复窗口和FM的4次噪声重复均不算独立episodes；17788个独特窗口也不是17788个独立演示。全部预测样本与episode分拆保存在forecast_windows.csv、forecast_episodes.csv。

## 当前决定

三组20k主训练尚未提交；TRAINING_HOLD.json仍active，准备、GPU staging和主训练入口都会拒绝启动。已有“解除暂停还是继续暂停”的问题仍等待明确人类回复，不将自动goal续轮当解除暂停。不会改为继续失败32分支、重跑v3 final或按OOD结果调参。

本轮是实际完成的CPU正确性工作，没有新clean/OOD成绩；项目OOD接近clean的目标仍未达到。恢复训练后按已准备的native784同结构匹配方案执行，仍须重新容量/Slurm准入，不把CPU预测当20k训练完成。

入口：completed.json、qualified_policy_sources_unchanged.json、forecast_windows.csv、forecast_episodes.csv、prepared_source_before_accounting_fix/。所有改动限定于未执行的v107记录逻辑及v109 CPU检查，旧模型和评测证据保留。
