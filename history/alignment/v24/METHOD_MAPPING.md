# v24方法边界

| 部分 | 实际实现 | 状态与限制 |
|---|---|---|
| 公共初始化 | 发布C0；native动作base冻结，video/action rank8 LoRA及八个零初始化多层残差reader训练 | 336 FP32张量；不是scratch action head |
| 匹配对照 | v21 uniform Memory 5,000及无对齐增强5,000 | 只读复用；同数据、增强、初始化与架构 |
| 唯一新因素 | 干净／扰动native FM速度的masked MSE，停止干净目标梯度 | 固定λ0.5，无新增前向或在线模块 |
| 保留目标 | half clean + half augmented action FM、λ0.1均匀memory、可用原video FM | 不更换教师编码器、动作头、LR或采样协议 |
| 数据与划分 | 308训练episode／1987合格窗口；71独立episode验证 | 原5,000序列，未将验证加入训练 |
| 视觉教师 | 当前模型自身干净memory及速度输出 | 移动目标，不是外部教师、EMA或冻结C0 |
| 方法归属 | 自定义动作预测一致性消融 | 不称原S-VAM／Robust-WAM／AGRA完整复现 |
| 评测 | 40条旧暴露开发案例，同起点与随机数规则 | 不是完整LIBERO-Plus；v3final及预留140不用 |

先CPU资格，再两段独立C0 16步smoke和恢复，实际终审后才允许新的独立C0 5,000训练。未通过或未运行项目保持空值，不能将作业提交算完成。旧v23负结果不改写。

## 实测资格与首500步

CPU6933541、真实H100双16步6933595及CPU终审6933596均通过，lambda0全部336参数／optimizer／native动作精确复现。正项实际梯度到达action LoRA、readers与video LoRA，mask排除第8填充维度。独立C0主训练首500样本／增强／video可用性与两控制精确一致，已覆盖308训练episode／500个窗口。该中间checkpoint已保存，未独立做500步恢复，不冒称完整训练终审。

新旧模型在共同20验证窗口上出现小幅混合差异，不能据此称OOD改善；新闭环仍为0。全40案例展示协议在新控制结果前CPU资格通过（6934220），不按成功率挑视频。完整证据见monitoring/first500_learning_progress.md。

## 1,000步中期证据

实际1,000共同验证与checkpoint已保存；新动作一致性在clean／背景／光学FM较均匀对照分别低约0.62%／4.31%／3.00%，video FM高2.41%。只有三次验证，不能推断控制收益或平台期，不选中间checkpoint、不改系数。全部1,050训练raw点与三个validation点的CPU图已实际AI查看；独立修订只处理坐标且数据byte-exact，未改任何模型或评测源码。新闭环仍0。详见monitoring/milestone1000_learning_progress.md。

## 2,000步实际覆盖与验证

实际sample集合已覆盖全部1,987合格训练窗口／308episode；前2,000输入与两个控制完全匹配。新分支的共同背景／光学action FM比均匀对照低约10.4%／5.2%，clean接近、video FM略高。这不是闭环或充分收敛证据，未据此改权重／选择checkpoint。新评测仍未运行，原三方法与历史结果不重写。

## 第2,500步实际进展

前2,500输入／增强／video可用性与两控制完全一致，未改任何实验因素。背景／光学共同验证FM较均匀对照约低11.0%／3.8%，clean接近、video约高0.9%；不能据此确认OOD收益。五个raw验证点保留，新闭环仍0；继续固定5,000，不选择中间点或续接其他方法。

## 基础设施恢复（不改变方法）

原GPU6933988因个人300GiB硬配额在约2,958步失败，未开始闭环。2,750完整状态经CPU与真实H100精确恢复，新GPU6935672重放旧前缀并逐项比较；恢复全336参数／optimizer／RNG／coverage已通过。输出／日志／动态metadata转共享盘，原逻辑路径保留，原T/E/案例/教师/动作头/LR/权重不变。旧结果字节与哈希保留，失败和重算成本计入实际GPU费用。详见recovery1/README.md；不能把恢复当新方法收益。

## 第3,500步恢复后验证

同一C0轨迹的前3,500输入／增强／video可用性与两控制逐项一致，208条旧日志冷重算精确通过。共同背景／光学FM较均匀对照约低12.7%／4.6%，clean／video约高0.5%／0.8%；不作为闭环收益证据。阶段3500 checkpoint已不可变保留，最终5000终审和40例原评测仍未完成，所有方法／案例／协议保持。

## 第5,000步实际训练终审

GPU6935672与CPU6935673均已实际完成。全部5000输入／增强／video可用性与两个匹配控制一致，全部336参数／optimizer／RNG下一更新及native动作恢复通过。背景／光学共同验证FM较Uniform Memory低约12.35%／4.19%，clean几乎持平、video约高0.83%；不能据此宣称OOD控制收益。最终checkpoint按预先5000锁定，未按中间loss选择。当前闭环成绩待实际评测，完整证据见recovery1/evidence/milestone5000_learning_progress.md。

## 完整闭环与证据结论

40新增＋80参考实际终审，new clean10/10、OOD21/30（Light8／Background6／Sensor7），低于匹配Uniform10/10、23/30与增强9/10、24/30。相对Uniform 1增3失，两项扩seed门槛均未通过。全部起点守卫通过，基础设施0、9失败均真实保留。全部40固定三模型抽帧和控制图已AI查看；不把离线FM改善归因成闭环鲁棒性。下一项仅核查native实际采样路径的一致性，尚未运行新策略训练。详见completed_findings.md。

## 已有命令的CPU诊断边界

90个跨clean/OOD起点配对均通过严格物理／proprio／instruction／RNG条件；首8执行命令差异较Uniform平均低13.55%，但闭环净少2成功。仅说明起点命令更稳定，不证明动作更正确或后续阶段稳定。raw预测哈希不能由夹爪阈值化后的actions.npy复原；初版诊断假设失败及独立修订保留，原策略未改。下一项只读核对不同阶段的native动作质量。

## Native不同任务阶段的只读补测

下一项固定3模型／20验证窗口／4当前图像域，观察原四步采样输出；未来动作标签分文件，仅在预测完成后的CPU评分使用。25%／75%表示示范中当前状态所在阶段，不是更改video latent的future时间对应。无新优化器、教师、动作头或闭环rollout。原v24负结果不改写；证据入口native_stage_quality1/README.md。

## 两阶段native实际采样补测已完成

240预测、三模型输出/RNG等价及336加载参数不变均实际通过；新增408 GPU秒。背景前期/后期normalized6D误差较Uniform约低19.58%/14.15%，光学约低9.93%/5.10%，但闭环仍净少2成功。改善已到达所测示范状态的native采样，不能直接称训练/执行输入差异为主因。下一项仅核实保存动作重放及同状态clean观察可行性，不将旧开发轨迹加入训练并冒称未见收益。

## 访问状态重放：单案例运行资格

固定task0/plus001已保存304步命令，两个隔离模拟进程分别不加探针／加同状态canonical渲染；捕获0/64/128并比较全部305物理状态。CPU接触复制及无别名已实测通过，机器人与clean渲染尚待实际结果；不载入策略、不重采样动作，不将重放计为新的成功案例。入口replay_clean_qualification1/README.md。

## 同状态渲染资格的启动失败与独立重试

首次GPU6937917在导入模拟器前因新增启动脚本遗漏已有MAGICK环境配置而失败，163秒、执行动作0；不是策略失败。CPU6937918未执行即取消。独立目录replay_clean_qualification2复用同一接触CPU证明、同一task0/plus001和全部原判据，只修正运行环境及版本化路径；GPU6938065／CPU6938066已提交，机器人资格仍未完成。旧v24负结果和所有原策略字节未改。

## 同状态观察资格完成与闭环干预边界

独立版本6实际GPU／CPU终审通过，完整三轨迹305状态和3×2相机严格相同。新增探针修正native采样时刻、传感器modality与GL上下文；旧策略／训练未改。原LIBERO与Plus外部相机舍入存在跨包精度差，旧clean外部hash不匹配如实保留，以独立原生Plus-base验证全部三时刻，未放宽像素容差。六次尝试396 GPU秒完整计费。

下一项是privileged当前图像干预，两个旧锁定checkpoint从各自旧OOD轨迹128步起，native或同相机canonical当前RGB输入，不改变物理环境／proprio／动作模块。task0各两条件共4条smoke已提交，两GPU可并行；仅基础设施与native旧动作逐chunk精确一致决定是否扩展，不能按canonical成败筛选。全部十任务清单已锁定，其他九尚未运行。这不是训练方法、完整起点策略评测或正式OOD成功率；不把开发状态加入训练。

## 访问状态闭环首任务实际通过

两个native分支完整复现历史raw suffix chunk与全部执行命令；每模型两条件全部129前缀状态与RNG相同，336参数及version不变，四张固定抽帧已实际AI查看。首任务四分支均成功，Uniform原327／canonical267步，v24原304／canonical257步；没有成功数提升，不外推。实际GPU909秒，前置渲染396秒另记。按独立于canonical成败的门槛扩展余36条，六GPU作业已提交、全量终审待完成；特权当前图像诊断不是新训练方法，不能混入旧正式表。

2026-11-10: canonical-current semantic visibility correction completed with4 pixel-affected reruns and36 qualified reuses. This privileged conditional diagnostic is not part of training or the formal comparison. See semantic_visibility_fix3/completed_findings.md; v25 CPU prototype is a separate prospective method.
