# 当前v27方法与训练实现核对

本轮完整微调发布C0里的原动作专家，沿用已经验证的多层reader接口。新旧四组是匹配比较，不是四篇论文复现；新组没有DINO/Theia教师、S-VAM decoupler或Robust-WAM query。

| 设置 | 原动作基础参数 | 原有LoRA/readers | 额外Memory目标 |
|---|---|---|---|
| v21增强 |冻结|训练336个FP32张量|权重0，仅计算日志|
| v21 Memory |冻结|训练336个FP32张量|权重0.1|
| v27完整动作增强 |训练247个BF16张量|训练同一336张量|权重0，仅计算日志|
| v27完整动作Memory |训练247个BF16张量|训练同一336张量|权重0.1|

336张量由64个动作LoRA、224个视频LoRA、48个reader张量组成。原动作基础共有163,073,544参数：核心DiT151,922,176，state encoder2,010,368，action encoder1,777,920，action decoder6,576,648，position embedding786,432。首次新实验把核心DiT计数误用于完整专家断言，3个作业各200秒、0次更新时失败。原源码/日志保留，revision1纠正统计后实测通过；修复不是方法贡献，旧模型/正式结果不受影响。

原构造器仍先用action_update=lora安装相同LoRA；revision1随后把上述247个基础张量设为可训练。因此构造阶段parameter_audit.json记录336，真实训练以trainable_parameter_audit.json的583、initialization.json及优化器/梯度证据为准，不能只读变量名判定冻结。总可训练参数171,233,800。第一步247个基础张量均有非零梯度，16,679,190个BF16权重元素发生可表示变化；全部583张量及247份FP32主权重/AdamW状态/RNG/下一步loss通过精确恢复。

原动作基础参数、输入动作/噪声与时间保持BF16。优化器为这些BF16权重保留FP32主副本和FP32动量，积累小更新后投回原BF16参数；已有FP32 LoRA/readers保留原精度。没有调用旧full模式的native.float()入口。更新position embedding权重属于完整专家微调，动作位置索引、状态token排列、时间精度和动作协议保持原值。

视频前向仍只接收当前双相机RGB与未来Gaussian latent位置。8个实际memory依次为F17加reader_i(F_layer_i)，层号0/4/8/12/15/19/23/27；形状均为1×784×2048，保留2个latent时间×2视角×14×14空间位置。原8个cross-attention读取对应memory，不做全局池化。当前时间对应RGB0，未来latent组压缩RGB2/4/6/8的时间范围；本轮Memory不声称单RGB patch教师对齐，也没有把真实未来喂进策略。未来Gaussian位置本来就存在，未重新修改接口。

Memory教师是本步clean分支的实际8个动作memory，stop-gradient；学生是相同未来初始Gaussian、相同动作噪声/时间下的配对增强memory。每个token先算通道MSE，再除以该clean token通道均方能量（下限1e−6），对所有token和8层求平均。教师随策略变化，没有EMA或外部语义编码器。它是相对MSE域一致性改编，不能称S-VAM、AGRA或Robust-WAM原法。权重0的增强组同样计算该量供日志和同图比较，额外目标不参与更新。

两组各自从C0联合训练视频LoRA、reader和对应动作专家，每个checkpoint保存同一时刻的配套视频/动作权重与优化器/RNG；评测不会把别组动作头接到当前视频checkpoint。主目标均为0.5clean+0.5增强动作FM，以及有效真实未来窗口的原视频FM（权重1）。真实未来只进原视频训练loss。LR1e−5、AdamW0.9/0.95、weight decay1e−8、global clip1、batch1/同示范配对增强与动作重复4次均保留。

训练范围改变后，全局裁剪集合也改变。固定C0只读诊断的40冻结/解冻配对中，前向loss与原336参数的裁剪前梯度均精确相同；新基础参数占平方梯度范数约99.9%，使global norm及clip系数改变。跨新旧范围的效果属于整个适配/优化系统，不能全部说成增加容量的纯因果效果。主要对齐比较应在两个新的完整动作设置之间进行。

数据/order/增强与v21匹配：308训练episodes、1,987不同窗口、独立71验证episodes；5,000访问中2,509背景、2,491官方外部光学增强。曲线固定20窗口/10验证episodes，最终另查142窗口/71episodes；paired views、noise repeats与同episode窗口均不增加独立示范数。每模型固定5,000端点，训练预算按更新可比，实际GPU/显存/存储另报。

执行仍用原Franka归一化与mask、8×7动作、4步Euler、replan8、520步上限。每条开发trial重置counter/cache/RNG，首动作前验证双相机/proprio/instruction与物理起点匹配。新的80条rollout尚未完成；当前不能推断OOD收益或普遍显著性。C0之前见过libero_all，本项目后训练只用LIBERO-10。

140预留仍未运行。复用的旧CPU数值审计确认40份clean/Plus raw init数组对记录旧索引0–6和同任务另一预留索引没有精确重复；它们对应20个task/raw-state组，visual variants共享这些起点。一组光照只能回退到已暴露variant名字，且检查不覆盖post-warmup物理状态或C0训练数据，不能把140条称完全未见/独立示范。仅在开发配置锁定和完整证据支持后才进入新正式评测。
