## 2026-11-18T22:40:39.242308+00:00 新32-token接口clean排查已完成汇总

完整头512模型的20条clean开发检查已GPU执行/独立CPU核验：**0/20**，全部真实520步超时；20起点输入精确、1300动作chunk finite、counter/RNG正确。原两个0动作guard错误保留并另计，不混入策略失败。无新OOD或续步训练。

同一旧none20k权重32→原生784、零更新clean **5/20→20/20**，仍是定位接口/表示适配的最强证据。旧32只训动作LoRA，不是完整head；新完整头确能下降FM，但512诊断尚未恢复控制，不能据此继续堆步数。保留native784可靠参照，旧失败32不续训，不自动启动新大训练。[完整结论](/path/to/Conv_AI/alignment/v87_input_recovery/clean_diagnosis_conclusion.md) · [20例CSV](/path/to/shared/assets/cosmos_visual_alignment/v87_clean_control/summary_attempt0/rollouts.csv)。

# 新32-token接口的clean退化排查

更新时间：UTC 2026-11-18T17:29:00.472130+00:00。未提交新训练。原失败权重、结果和源码快照保留。

## 主要证据

| 对照 | clean | 动作FM（固定20验证窗口） |
|---|---:|---:|
| 同一none 20k checkpoint，学习32-token接口 | 5/20（25%） | 0.057978 |
| 同一权重，零更新恢复原生H17全部784-token | 20/20（100%） | 0.003233 |
| 旧warm dense参考（不同权重） | 20/20（100%） | 不混入同权重比较 |

同权重闭环配对：15例失败变成功，0例成功变失败。起始状态、RGB/proprio与随机数规则精确配对；执行后的轨迹自然分歧。该干预强烈支持接口/表示兼容性是主要因素；尚不能分离token压缩、通道/尺度、时间路由及动作头适配范围各自的影响，也不证明所有32-token设计无效。

## 实际实现与原先要求的差别

新接口用约13.79M预测器和1.05M投影产生32-token，完全替换原生784-token memory；读取H8/H17/H27当前槽，上游视频前向仍含future-noise位置。旧warm路径保留原输入并以零初始化残差加入多层特征。

原动作DiT约163M主体冻结，只更新475,136个Q/V LoRA参数。这不是从头训练或完整微调新的action head。用户此前要求的“从头训练action head”在这一轮并未真正完成。旧warm参考同样使用动作LoRA，所以不能只把问题归咎LoRA；关键区别是是否保留原动作头熟悉的输入。

## 已完成的工程核验

- 真实20,000优化器更新，应训练模块有参数变化，FP32/finite与完整checkpoint恢复通过。
- 固定视频特征的action路径train/eval一致，移除仅用于loss的教师后部署动作一致。
- 四模型共40段保存的首段动作重放，前8步物理动作逐元素误差0。
- 动作归一化、位置索引、重规划、counter/cache/RNG重置与起始状态检查通过。
- 全142验证窗口重算与原记录一致，新32三臂action FM约0.0605–0.0635，旧warm约0.00429。退化训练侧已存在，不能只归咎评测。
- 新增v81完整视频动作条件前向检查已GPU/CPU完成：旧C0与none20k，4窗口/2episodes、两噪声规则。相同输入下flow、H8/H17/H27及learned32/native784的采样动作数值与字节全部一致。0更新、0backward、0rollout。此小范围未发现模式差异，不能外推排除全部模型和数据的错误。

32-token memory RMS约2.48，原生约127.91，只是描述；不按比例放大，不以此断定唯一根因。

## 后续原生接口的实际clean回归

固定7500端点、保留784-token并用8层零初始化残差reader的三组：none（无视觉对齐）、current（V-JEPA2当前目标）、future（V-JEPA2近未来目标）均20/20。独立GPU及CPU检查完成。三个模型不是上述旧20k同权重干预，不能把系统/接口收益归因于alignment。

只覆盖一个训练seed、十任务各两个已暴露开发初始化，不能外推普遍100%或完整Plus。发布C0见过libero_all，后训练只使用clean LIBERO-10。

## 执行决定

停止失败32-token分支，自动续训控制器7156263/7157073已取消。原已在运行的10000段已保存并通过GPU/CPU核验，没有12500+续训，也不启动v79或新的全头训练。固定控制评测仍用7500，不把10000端点混称为其闭环结果。

固定7500端点的完整420条开发评测已完成，clean各20/20；OOD无对齐64/120、当前对齐66/120、近未来68/120。近未来较无对齐+3.33个百分点，任务bootstrap描述区间[-0.83,+8.33]跨0，不能称可信普遍收益。仅一个seed的已暴露开发子集，不是完整Plus或未见final。

三项原OOD首帧guard失败发生在0策略动作之前，错误与有界恢复均归档，原guard未放宽，根因未确定。全部420有效案例已严格验证，真实step-limit失败保留。统计入口为根STATUS与v80 evaluation_completed.json。

## 证据入口

- [完整接口审计](../v68_interface_audit/findings.md)
- [同权重clean回归](../v69_native_regression/findings.md)
- [20例配对及全部视频路径](../v69_native_regression/paired_clean_results.csv)
- [三分支完整clean结果](../v80_native7500_evaluation/clean_completed_findings.md)
- [训练停止回执](../v68_interface_audit/user_training_hold_20261118.json)
- [最新只读进度](../v80_native7500_evaluation/progress_audit/latest.json)

## 2026-11-18T18:41:30.768603+00:00 完整视频模式补测完成

实际GPU7160784与CPU7160785均COMPLETED0:0，16组配对、48次视频前向的全部256项原始比较均数值及字节一致。新补测未提供train/eval模式差异解释，接口兼容性仍是主要直接证据。报告：/path/to/shared/assets/cosmos_visual_alignment/v81_video_mode_audit/GPU_7160784/findings.md。新诊断首项API处理错误的失败460秒和修正后488秒均保留，总948GPU秒，不能混作策略训练成本。

## 2026-11-18T20:04:56.389164+00:00 完整动作头实现的独立检查完成

显式完整/随机初始化头已实现；C0与none20k共16组真实GPU采样字节一致、主体梯度与内存恢复通过，CPU独立复验完成。这是0更新实现核验，不是训练好的新head；完整策略优化器恢复与小样本拟合仍未运行。[详细证据](../v82_action_head_contract/README.md)。当前不继续增加训练步数。
