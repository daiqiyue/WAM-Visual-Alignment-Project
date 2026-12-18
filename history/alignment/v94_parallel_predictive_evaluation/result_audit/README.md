# 实际clean结果的独立CPU核验和汇总

先核验每个trial的checkpoint/协议/案例来源，实际执行actions.npy的形状、finite和夹爪符号，动作chunk/counter/seed，原始初始化guard、postwarm状态hash，以及新observer保存的RGB/wrist/proprio/instruction数组。之后才统计成功/失败。全部60例齐备才输出，不以部分案例当完整评测。

保留三种新模型的匹配逐案例胜/负；旧native7500各20/20仅作为不同结构和预算的历史参考，不混入新对齐因果对照。只有一个seed和20个已暴露clean开发案例，不能当完整Plus或鲁棒性证据。不自动提交OOD或续训。

CPU7164734已实际COMPLETED0:0/1秒，读取旧v80一个真实成功和一个真实520步失败，验证失败不会被筛掉；临时目录中的错checkpoint、错协议、旧结果冒充新v94均被拒绝，正负配对均保留。这是分析工具测试，不是新策略成功率。[真实CPU回执](CPU_verified.json)。

首次CPU7164721 FAILED1:0/6秒：fixture准备脚本错误假定Plus metadata有clean的versions字段，准备失败后shell仍提交了缺少plan的测试。源码、日志和错误都保留在failed_attempt0_7164721。修正为先完成并固定plan、再单独提交；clean/Plus使用实际各自schema，不伪造缺失字段。没有修改GPU评测或训练来源，没有新GPU计算/rollout，也不影响当前训练。

清单和分析源码在实际新clean成绩前固定。汇总CPU依赖三个clean GPU和上述测试成功，当前等待，不是已汇总。[作业回执](jobs.json)。结果入口完成后为上级clean_results/rollouts.csv、summary.json和findings.md；这些文件目前尚未生成。

CPU测试仅读取旧真实结果；测试中的合成错配都在自身临时目录，没有修改旧模型、录像、成绩或协议。
