# v18 教师目标：已实际完成，学生训练尚未开始

CPU前置6900918通过297份来源（12秒）；GPU6900919已COMPLETED/0:0，225分配GPU秒；CPU终审6900920通过（17秒）。30个固定窗口来自10训练EP和10验证EP，全部真实Theia编码，严格加载原已下载权重且完全冻结。输出当前两相机392×768，图像与actor的INTER_AREA224入口相同；排列、重复输出、RNG、无proprio/instruction输入和current_features入口拒绝整window字典均实际检查通过。缓存18075017字节；BF16缓存相对原输出的最大绝对舍入误差0.0156074，未把它解释成故障或控制效应。

全覆盖CPU前置6901199通过305份来源；GPU6901200已COMPLETED/0:0，178分配GPU秒；CPU终审6901201通过。共2007目标：1987训练窗口／308训练episode、20验证窗口／10验证episode，无episode交叉；原71验证episode仍不进训练。已有30目标只读复用，新增1977次编码，不按质量筛选。第一窗口跨两个GPU作业的BF16缓存比较精确相同（max abs0）。

全缓存1209150208字节（约1.126GiB），索引4285737字节；只缓存冻结教师的当前patch特征，没有缓存全数据多层DiT hidden states。教师输入当前RGB，不含真实future教师帧，也不提供policy输入。全目标使用同一pinned教师身份、图像方向和原生渲染身份，逐窗口RGB/来源哈希保留共享索引。所有模型／目标资产写团队共享目录，代码／日志保留personal。

两次GPU作业共403秒（0.11194GPU小时），独立于已结算v17的38550秒。第一次仅编码检查函数体38.27秒，分配225秒；较长启动阶段未逐项计时，不能都称GPU计算。第二次完整进程计时169.74秒：来源检查1.46秒、runtime导入68.96秒、模型准备到74.57秒，另包括数据读取、编码和缓存写入。单次双视角warm编码中位0.01428秒，首次16.82秒；首次含冷启动，不隐藏于延迟统计。

曾尝试对原GPU进程做只读观察，但srun返回allocation已过期；随后sacct确认原作业已正常完成，没有重启或取消。此观察未执行新的GPU step，不计作编码／策略失败。

下一步只按semantic_calibration_spec.json，对预定10训练窗口测量新projector→实际H17→video LoRA的梯度，将初始语义梯度中位数设为clean动作梯度的10%，两种新设置共用一个权重；不使用validation或OOD选择权重。该10%是预先选择的尺度规则，不是已验证最优值。还需检查zero-teacher与旧两个设置的功能一致性、340张量保存恢复和新loss输入，再提交两个独立C0的5000步。学生projector／loss／梯度／恢复／新策略训练目前尚未实现或运行，控制收益保持unknown。没有因为教师目标生成完成就宣称对齐学会或goal完成。

原v17三seed开发结果：clean同为29/30；OOD增强55/90、memory61/90；描述性差值区间[-2.22,+16.67]包含0，距clean28.89pp。下一因素是当前Theia语义监督，在现有两种设置上做2×2，保留Cosmos／主动作头／LR／数据／增强／预算，不继承旧训练结果。这是方法改编，不称原AGRA完整复现；原future噪声接口和视频目标保留，但不宣称未来表示数值固定。旧v3 final不重跑、140预留未提交，目标未达到。

证据：teacher_contract_summary.json、teacher_CPU_admission.json、full_teacher_summary.json、full_teacher_CPU_admission.json；缓存路径和哈希在full_teacher_summary.json，窗口索引通过full_teacher_index.json只读链接访问。原v17完整结果见../v17/completed_findings.md。
